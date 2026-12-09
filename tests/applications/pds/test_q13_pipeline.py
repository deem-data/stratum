"""PDS Q13 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q13.py`` in polars-benchmark. :func:`q13_reference`
is that query without the benchmark's IO wrapper. :func:`build_q13` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query is the distribution of customers by order count. Orders whose comment
matches a regex built from two words are dropped, a left join keeps customers
without orders, and two aggregations stack: orders counted per customer, then
customers counted per order count. ``set_axis`` names the result, a plain call
between the second aggregation and the final sort.
"""
import operator
from datetime import date

import pytest
import pandas as pd
import polars as pl

import stratum as st
from stratum.frontend import _api
from stratum.optimizer._optimize import OptConfig, optimize as optimize_
from stratum.optimizer.logical._aggregation_ops import AggregateOp
from stratum.optimizer.logical._column_expr import (
    AggExpr, AllCols, Col, StrExpr, UnaryOpExpr)
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._conversion import ConversionOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._selection_execs import PandasIndexSelectionOp
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data

# The comment pattern: f"{var1}.*{var2}" in the upstream query.
PATTERN = "special.*requests"


def make_q13_tables():
    """Arrow-backed customer and orders.

    Customer 1 has two orders, customers 2 to 4 one each and customers 5 and 6
    none, so the counts 2, 1 and 0 occur for 1, 3 and 2 customers and the
    final sort reorders them. Orders 904 and 907 match the pattern and drop
    out, leaving customer 6 with none. Order 906 has no comment, which
    ``na=False`` treats as no match, so it is kept. A comment with only
    "special" and one with the words reversed stay, so both words and their
    order matter.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    customer_ds = table(
        ["c_custkey", "c_name", "c_address", "c_nationkey", "c_phone",
         "c_acctbal", "c_mktsegment", "c_comment"],
        [
            [1, "Customer A", "Address A", 3, "13-111-111", 100.0, "BUILDING", "Two orders"],
            [2, "Customer B", "Address B", 7, "17-222-222", 200.0, "MACHINERY", "One order left"],
            [3, "Customer C", "Address C", 19, "29-333-333", 300.0, "AUTOMOBILE", "One order"],
            [4, "Customer D", "Address D", 3, "13-444-444", 400.0, "BUILDING", "Uncommented order"],
            [5, "Customer E", "Address E", 7, "17-555-555", 500.0, "HOUSEHOLD", "No orders"],
            [6, "Customer F", "Address F", 19, "29-666-666", 600.0, "FURNITURE", "No order left"],
        ],
    )
    orders_ds = table(
        ["o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice", "o_orderdate",
         "o_orderpriority", "o_clerk", "o_shippriority", "o_comment"],
        [
            [901, 1, "O", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "special deposits"],
            [902, 1, "O", 100.0, date(1995, 2, 1), "2-HIGH", "Clerk A", 0, "furious packages"],
            [903, 2, "F", 100.0, date(1995, 3, 1), "3-MEDIUM", "Clerk B", 0, "quick requests"],
            [904, 2, "F", 100.0, date(1995, 4, 1), "1-URGENT", "Clerk B", 0, "special requests sleep"],
            [905, 3, "O", 100.0, date(1995, 5, 1), "2-HIGH", "Clerk C", 0, "requests precede special"],
            [906, 4, "O", 100.0, date(1995, 6, 1), "3-MEDIUM", "Clerk A", 0, None],
            [907, 6, "F", 100.0, date(1995, 7, 1), "5-LOW", "Clerk B", 0, "special deposits wake requests"],
        ],
    )
    for frame, column in [(customer_ds, "c_acctbal"), (orders_ds, "o_totalprice")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    orders_ds["o_orderdate"] = pd.array(orders_ds["o_orderdate"],
                                        dtype="date32[day][pyarrow]")

    return dict(customer_ds=customer_ds, orders_ds=orders_ds)


def q13_reference(customer_ds, orders_ds):
    """The upstream pandas query, with the two tables supplied by the fixture."""
    var1 = "special"
    var2 = "requests"

    filtered_orders = orders_ds[
        ~orders_ds["o_comment"].str.contains(
            f"{var1}.*{var2}", regex=True, na=False
        )
    ]

    jn = customer_ds.merge(
        filtered_orders,
        left_on="c_custkey",
        right_on="o_custkey",
        how="left",
    )

    gb1 = jn.groupby("c_custkey", as_index=False)
    agg1 = gb1.agg(c_count=pd.NamedAgg(column="o_orderkey", aggfunc="count"))

    gb2 = agg1.groupby("c_count", as_index=False)
    agg2 = gb2.size()
    agg2.columns = ["c_count", "custdist"]

    return agg2.sort_values(
        by=["custdist", "c_count"], ascending=[False, False]
    )


def build_q13_prefix(customer_ds, orders_ds):
    """Q13 up to the first aggregation: the comment filter and the left join.

    The upstream words are fixed, so their regex is assembled in ``PATTERN``
    before recording it as a named input. An f-string over DataOps would
    format the nodes themselves, and recording scalar string arithmetic is
    unnecessary for this constant pattern. Keep ``na=False`` so orders with
    missing comments survive the negated match.
    """
    pattern = st.var("pattern", PATTERN)
    customer_ds = st.var("customer_ds", customer_ds)
    orders_ds = st.var("orders_ds", orders_ds)

    filtered_orders = orders_ds[
        ~orders_ds["o_comment"].str.contains(
            pattern, regex=True, na=False
        )
    ]

    return customer_ds.merge(
        filtered_orders,
        left_on="c_custkey",
        right_on="o_custkey",
        how="left",
    )


def build_q13(customer_ds, orders_ds):
    """Complete Q13. DataOps are immutable, so ``agg2.columns = [...]`` becomes
    ``set_axis``."""
    jn = build_q13_prefix(customer_ds, orders_ds)

    gb1 = jn.groupby("c_custkey", as_index=False)
    agg1 = gb1.agg(c_count=pd.NamedAgg(column="o_orderkey", aggfunc="count"))

    gb2 = agg1.groupby("c_count", as_index=False)
    agg2 = gb2.size()
    agg2 = agg2.set_axis(["c_count", "custdist"], axis=1)

    return agg2.sort_values(
        by=["custdist", "c_count"], ascending=[False, False]
    )


def _plan(dag):
    """The plan ``evaluate`` would run. Without ``env`` the vars stay ``VariableOp``s,
    the frame is never recognised as a source, and nothing folds."""
    return optimize_(dag, OptConfig(dataframe_ops=True), env=get_data(dag))[0]


def _one(ops, cls):
    matches = [o for o in ops if isinstance(o, cls)]
    assert len(matches) == 1, f"expected exactly one {cls.__name__}, got {len(matches)}"
    return matches[0]


@pytest.fixture(params=[False, True], ids=["pandas", "polars"])
def polars(request):
    with st.config(implementation_selector="greedy" if request.param else "default"):
        yield request.param


# --- parity ----------------------------------------------------------------

def test_q13_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q13_tables()
    expected = q13_reference(**tables)
    result = _api.evaluate(build_q13(**tables))
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q13_prefix_runs_on_polars():
    tables = make_q13_tables()
    orders = tables["orders_ds"]
    filtered = orders[~orders["o_comment"].str.contains(PATTERN, regex=True, na=False)]
    expected = tables["customer_ds"].merge(filtered, left_on="c_custkey",
                                           right_on="o_custkey", how="left")
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q13_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Keep Arrow nulls for unmatched orders, and normalize only the join's row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["c_custkey", "o_orderkey"]).reset_index(drop=True),
        result.to_pandas(use_pyarrow_extension_array=True)
        .sort_values(["c_custkey", "o_orderkey"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q13_filter_folds_the_negated_pattern(polars):
    """The negated regex match becomes one string expression predicate.

    The single-use pattern is inlined, leaving the orders frame as the
    selection's only input.
    """
    sel = _one(_plan(build_q13_prefix(**make_q13_tables())), MaskSelectionOp)

    assert UnaryOpExpr(operator.invert,
                       StrExpr(Col("o_comment"), "contains",
                               {"pat": PATTERN, "regex": True, "na": False})) \
        == sel.predicate
    assert len(sel.inputs) == 1, "the pattern should not be a graph input"


def test_q13_plan_folds_the_left_join(polars):
    """The merge collapses to one left join, fed by the filtered orders."""
    ops = _plan(build_q13_prefix(**make_q13_tables()))
    join = _one(ops, JoinOp)

    assert ("left", "c_custkey", "o_custkey") \
        == (join.how, join.left_on, join.right_on)
    filtered_orders = _one(ops, MaskSelectionOp)
    right_input = join.inputs[1]
    if isinstance(right_input, ConversionOp):
        right_input = right_input.inputs[0]
    assert right_input is filtered_orders
    if polars:
        assert isinstance(join, PolarsJoinOp)


def test_q13_folds_both_aggregations(polars):
    """The order count per customer and the customer count per order count
    each fold into one aggregate, the second reading the first, and the query
    runs end to end."""
    tables = make_q13_tables()
    ops = _plan(build_q13(**tables))
    per_customer, per_count = [o for o in ops if isinstance(o, AggregateOp)]

    assert (Col("c_custkey"),) == per_customer.grouping
    assert (("c_count", AggExpr("count", Col("o_orderkey"))),) \
        == per_customer.aggregations
    assert (Col("c_count"),) == per_count.grouping
    assert ((None, AggExpr("size", AllCols())),) == per_count.aggregations
    assert per_count.inputs[0] is per_customer
    if polars:
        assert isinstance(per_customer, PolarsAggregateOp)
        assert isinstance(per_count, PolarsAggregateOp)

    result = _api.evaluate(build_q13(**tables))
    result = result.to_pandas() if isinstance(result, pl.DataFrame) else result
    pd.testing.assert_frame_equal(q13_reference(**tables).reset_index(drop=True),
                                  result.reset_index(drop=True), check_dtype=False)


def test_q13_folds_the_sort(polars):
    """The descending sort on both columns folds and closes the plan, after
    the ``set_axis`` call."""
    ops = _plan(build_q13(**make_q13_tables()))
    sort = _one(ops, SortOp)

    assert (("custdist", "c_count"), (False, False)) == (sort.by, sort.ascending)
    assert ops[-1] is sort
    if polars:
        assert isinstance(sort, PolarsSortOp)


def test_q13_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    A string method has no query spelling, so the comment filter stays a mask
    selection under either flag. Pandas-only, so no fixture.
    """
    tables = make_q13_tables()
    orders = tables["orders_ds"]
    expected = orders[~orders["o_comment"].str.contains(PATTERN, regex=True, na=False)
                      ].reset_index(drop=True)

    for flag in (False, True):
        dag = build_q13(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        sel = _one(ops, MaskSelectionOp)
        assert isinstance(sel, PandasIndexSelectionOp)
        result = sel.process([orders])
        pd.testing.assert_frame_equal(
            expected, pd.DataFrame(result).reset_index(drop=True), check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
