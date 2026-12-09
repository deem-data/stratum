"""PDS Q18 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q18.py`` in polars-benchmark. :func:`q18_reference`
is that query without the benchmark's IO wrapper. :func:`build_q18` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query lists the largest orders. Line quantities are summed per order, and the
orders above a limit are joined back as a semi join. Line items and customers
follow, so ``l_orderkey`` meets itself and pandas suffixes it. A second sum over
five keys is then projected, renamed, sorted in mixed directions and limited to
100.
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
from stratum.optimizer.logical._column_expr import AggExpr, BinOpExpr, Col, Const
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._metadata_ops import RenameOp
from stratum.optimizer.logical._ops import ValueOp
from stratum.optimizer.logical._projection_ops import ColumnProjectionOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp, SliceSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._metadata_execs import PolarsRenameOp
from stratum.optimizer.physical._projection_execs import PolarsColumnProjectionOp
from stratum.optimizer.physical._selection_execs import (
    PolarsMaskSelectionOp, PolarsSliceSelectionOp)
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data

# `var1` in the upstream query.
LIMIT = 300

GROUP_KEYS = ["c_name", "o_custkey", "o_orderkey", "o_orderdate", "o_totalprice"]
SELECTED = GROUP_KEYS + ["col6"]


def make_q18_tables():
    """Arrow-backed customer, lineitem and orders.

    Orders 1301, 1302 and 1303 sum above 300, over two lines each so the second
    aggregation sums them again. 1301 and 1303 tie on total price, so the earlier
    date decides, and the query's order differs from the key order. Order 1304
    sums exactly 300 and order 1305 less, so neither qualifies.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    customer_ds = table(
        ["c_custkey", "c_name", "c_address", "c_nationkey", "c_phone",
         "c_acctbal", "c_mktsegment", "c_comment"],
        [
            [1, "Customer A", "Address A", 3, "13-111-111", 100.0, "BUILDING", "Two large orders"],
            [2, "Customer B", "Address B", 7, "17-222-222", 200.0, "MACHINERY", "One large order"],
            [3, "Customer C", "Address C", 19, "29-333-333", 300.0, "AUTOMOBILE", "No large order"],
        ],
    )
    lineitem_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipdate"],
        [
            [1301, 1552, 93, 1, 250.0, 100.0, 0.04, 0.02, "N", "O", date(1995, 1, 5)],
            [1301, 673, 28, 2, 150.0, 100.0, 0.09, 0.06, "N", "O", date(1995, 1, 9)],
            [1302, 1062, 75, 1, 200.0, 100.0, 0.02, 0.00, "R", "F", date(1995, 2, 7)],
            [1302, 429, 41, 2, 150.0, 100.0, 0.06, 0.04, "A", "F", date(1995, 2, 3)],
            [1303, 1901, 12, 1, 300.0, 100.0, 0.00, 0.08, "A", "F", date(1994, 3, 4)],
            [1303, 88, 67, 2, 1.0, 100.0, 0.03, 0.01, "N", "O", date(1994, 3, 6)],
            [1304, 1444, 39, 1, 299.0, 100.0, 0.07, 0.03, "R", "F", date(1995, 4, 8)],
            [1304, 203, 81, 2, 1.0, 100.0, 0.01, 0.05, "R", "F", date(1995, 4, 2)],
            [1305, 1777, 54, 1, 10.0, 100.0, 0.05, 0.07, "A", "F", date(1995, 5, 3)],
        ],
    )
    orders_ds = table(
        ["o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice", "o_orderdate",
         "o_orderpriority", "o_clerk", "o_shippriority", "o_comment"],
        [
            [1301, 1, "F", 500.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Tied price, later"],
            [1302, 2, "F", 900.0, date(1995, 2, 1), "2-HIGH", "Clerk B", 0, "Highest price"],
            [1303, 1, "F", 500.0, date(1994, 3, 1), "3-MEDIUM", "Clerk A", 0, "Tied price, earlier"],
            [1304, 3, "O", 999.0, date(1995, 4, 1), "1-URGENT", "Clerk C", 0, "Exactly on the limit"],
            [1305, 3, "O", 999.0, date(1995, 5, 1), "2-HIGH", "Clerk C", 0, "Below the limit"],
        ],
    )
    for frame, column in [(customer_ds, "c_acctbal"), (lineitem_ds, "l_quantity"),
                          (lineitem_ds, "l_extendedprice"),
                          (lineitem_ds, "l_discount"), (lineitem_ds, "l_tax"),
                          (orders_ds, "o_totalprice")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    for frame, column in [(lineitem_ds, "l_shipdate"), (orders_ds, "o_orderdate")]:
        frame[column] = pd.array(frame[column], dtype="date32[day][pyarrow]")

    return dict(customer_ds=customer_ds, lineitem_ds=lineitem_ds, orders_ds=orders_ds)


def q18_reference(customer_ds, lineitem_ds, orders_ds):
    """The upstream pandas query, with the three tables supplied by the fixture."""
    var1 = LIMIT

    # Find orders with sum quantity > 300
    qty_by_order = lineitem_ds.groupby("l_orderkey", as_index=False).agg(
        sum_quantity=pd.NamedAgg(column="l_quantity", aggfunc="sum")
    )
    large_orders = qty_by_order[qty_by_order["sum_quantity"] > var1][["l_orderkey"]]

    # Semi join: keep only orders that are in large_orders
    jn1 = orders_ds.merge(large_orders, left_on="o_orderkey", right_on="l_orderkey")
    jn2 = jn1.merge(lineitem_ds, left_on="o_orderkey", right_on="l_orderkey")
    jn3 = jn2.merge(customer_ds, left_on="o_custkey", right_on="c_custkey")

    gb = jn3.groupby(
        [
            "c_name",
            "o_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
        ],
        as_index=False,
    )
    agg = gb.agg(col6=pd.NamedAgg(column="l_quantity", aggfunc="sum"))

    result = agg.loc[
        :,
        [
            "c_name",
            "o_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            "col6",
        ],
    ]
    result = result.rename(
        columns={"o_custkey": "c_custkey", "o_orderdate": "o_orderdat"}
    )
    return result.sort_values(
        by=["o_totalprice", "o_orderdat"], ascending=[False, True]
    ).head(100)


def build_q18_prefix(customer_ds, lineitem_ds, orders_ds):
    """Q18 up to the second aggregation: the first sum, the limit filter, the
    projection and the three joins.

    ``var1`` stays a ``skrub.var`` so the limit reaches the fold as a ``ValueOp``
    rather than an inline literal.
    """
    var1 = st.var("var1", LIMIT)
    customer_ds = st.var("customer_ds", customer_ds)
    lineitem_ds = st.var("lineitem_ds", lineitem_ds)
    orders_ds = st.var("orders_ds", orders_ds)

    # Find orders with sum quantity > 300
    qty_by_order = lineitem_ds.groupby("l_orderkey", as_index=False).agg(
        sum_quantity=pd.NamedAgg(column="l_quantity", aggfunc="sum")
    )
    large_orders = qty_by_order[qty_by_order["sum_quantity"] > var1][["l_orderkey"]]

    # Semi join: keep only orders that are in large_orders
    jn1 = orders_ds.merge(large_orders, left_on="o_orderkey", right_on="l_orderkey")
    jn2 = jn1.merge(lineitem_ds, left_on="o_orderkey", right_on="l_orderkey")
    return jn2.merge(customer_ds, left_on="o_custkey", right_on="c_custkey")


def build_q18(customer_ds, lineitem_ds, orders_ds):
    """Complete Q18, column selection uses ``[]`` indexing instead of pandas ``loc``."""
    jn3 = build_q18_prefix(customer_ds, lineitem_ds, orders_ds)

    gb = jn3.groupby(
        [
            "c_name",
            "o_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
        ],
        as_index=False,
    )
    agg = gb.agg(col6=pd.NamedAgg(column="l_quantity", aggfunc="sum"))

    result = agg[
        [
            "c_name",
            "o_custkey",
            "o_orderkey",
            "o_orderdate",
            "o_totalprice",
            "col6",
        ]
    ]
    result = result.rename(
        columns={"o_custkey": "c_custkey", "o_orderdate": "o_orderdat"}
    )
    return result.sort_values(
        by=["o_totalprice", "o_orderdat"], ascending=[False, True]
    ).head(100)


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

def test_q18_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q18_tables()
    expected = q18_reference(**tables)
    result = _api.evaluate(build_q18(**tables))
    expected["o_orderdat"] = pd.to_datetime(expected["o_orderdat"])
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()
    result["o_orderdat"] = pd.to_datetime(result["o_orderdat"])

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


# --- the folded plan ------------------------------------------------------

def test_q18_plan_folds_joins(polars):
    """Each merge in the prefix collapses to one join operator."""
    ops = _plan(build_q18_prefix(**make_q18_tables()))
    joins = [o for o in ops if isinstance(o, JoinOp)]

    assert [("o_orderkey", "l_orderkey"), ("o_orderkey", "l_orderkey"),
            ("o_custkey", "c_custkey")] == [(o.left_on, o.right_on) for o in joins]
    if polars:
        assert all(isinstance(o, PolarsJoinOp) for o in joins)


def test_q18_folds_the_large_order_selection(polars):
    """The first sum folds, the limit becomes a ``Const`` in the filter on it, and
    the fixed-column projection reads that filter."""
    ops = _plan(build_q18_prefix(**make_q18_tables()))
    agg = _one(ops, AggregateOp)
    sel = _one(ops, MaskSelectionOp)
    projection = _one(ops, ColumnProjectionOp)

    assert (Col("l_orderkey"),) == agg.grouping
    assert (("sum_quantity", AggExpr("sum", Col("l_quantity"))),) == agg.aggregations
    assert BinOpExpr(operator.gt, Col("sum_quantity"), Const(LIMIT)) == sel.predicate
    assert sel.inputs == [agg], "the limit should not be a graph input"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    assert ["l_orderkey"] == projection.key and projection.inputs == [sel]
    if polars:
        assert isinstance(agg, PolarsAggregateOp)
        assert isinstance(sel, PolarsMaskSelectionOp)
        assert isinstance(projection, PolarsColumnProjectionOp)


def test_q18_folds_the_second_aggregation(polars):
    """The ``NamedAgg`` sum over five keys folds into a second aggregate and runs
    end to end."""
    tables = make_q18_tables()
    ops = _plan(build_q18(**tables))
    agg = [o for o in ops if isinstance(o, AggregateOp)][-1]

    assert tuple(Col(key) for key in GROUP_KEYS) == agg.grouping
    assert (("col6", AggExpr("sum", Col("l_quantity"))),) == agg.aggregations
    if polars:
        assert isinstance(agg, PolarsAggregateOp)


def test_q18_folds_the_projection_rename_sort_and_limit(polars):
    """Projection, rename, sort and ``head`` fold in query order and close the
    plan, and the limit drops rows.

    More than 100 qualifying orders makes the limit observable after sorting.
    """
    tables = make_q18_tables()
    # Repeat the first order and its first line 102 times with distinct keys and
    # prices: every order clears the limit, and ``head(100)`` drops the two
    # cheapest.
    orders = tables["orders_ds"].iloc[[0] * 102].reset_index(drop=True)
    orders["o_orderkey"] = pd.array(range(2000, 2102), dtype="int64[pyarrow]")
    orders["o_totalprice"] = pd.array([100.0 + 10.0 * i for i in range(102)],
                                      dtype="double[pyarrow]")
    lineitem = tables["lineitem_ds"].iloc[[0] * 102].reset_index(drop=True)
    lineitem["l_orderkey"] = orders["o_orderkey"]
    lineitem["l_quantity"] = pd.array([301.0] * 102, dtype="double[pyarrow]")
    tables.update(orders_ds=orders, lineitem_ds=lineitem)

    assert (lineitem.groupby("l_orderkey")["l_quantity"].sum() > LIMIT).sum() == 102
    ops = _plan(build_q18(**tables))
    projection = [o for o in ops if isinstance(o, ColumnProjectionOp)][-1]
    rename = _one(ops, RenameOp)
    sort = _one(ops, SortOp)
    head = _one(ops, SliceSelectionOp)

    assert SELECTED == projection.key
    assert {"o_custkey": "c_custkey", "o_orderdate": "o_orderdat"} == rename.columns
    assert (("o_totalprice", "o_orderdat"), (False, True), 100) \
        == (sort.by, sort.ascending, head.n)
    assert rename.inputs[0] is projection and sort.inputs[0] is rename
    assert head.inputs[0] is sort and ops[-1] is head
    if polars:
        assert isinstance(projection, PolarsColumnProjectionOp)
        assert isinstance(rename, PolarsRenameOp)
        assert isinstance(sort, PolarsSortOp)
        assert isinstance(head, PolarsSliceSelectionOp)

    expected = q18_reference(**tables)
    result = _api.evaluate(build_q18(**tables))
    result = result.to_pandas() if isinstance(result, pl.DataFrame) else result
    expected["o_orderdat"] = pd.to_datetime(expected["o_orderdat"])
    result["o_orderdat"] = pd.to_datetime(result["o_orderdat"])
    assert len(expected) == 100
    assert expected["o_orderkey"].tolist() == list(range(2101, 2001, -1))
    pd.testing.assert_frame_equal(expected.reset_index(drop=True),
                                  result.reset_index(drop=True), check_dtype=False)


def test_q18_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    The limit is inlined, so the filter can use the query fast path. Pandas-only,
    so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q18_tables()
    df = tables["lineitem_ds"].groupby("l_orderkey", as_index=False).agg(
        sum_quantity=pd.NamedAgg(column="l_quantity", aggfunc="sum"))
    expected = df[df["sum_quantity"] > LIMIT].reset_index(drop=True)

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q18(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        sel = _one(ops, MaskSelectionOp)
        assert isinstance(sel, impl)
        result = sel.process([df])
        pd.testing.assert_frame_equal(
            expected, pd.DataFrame(result).reset_index(drop=True), check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
