"""PDS Q7 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q7.py`` in polars-benchmark. :func:`q7_reference`
is that query without the benchmark's IO wrapper. :func:`build_q7` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query measures trade between two nations in both directions. Each direction
is its own five-join chain, which joins the nation table twice and renames the
two ``n_name`` columns apart. The two halves are stacked, filtered to a two-year
ship window, and revenue is summed per supplier nation, customer nation and year.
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
    AggExpr, BinOpExpr, Col, Const, DtExpr)
from stratum.optimizer.logical._dataframe_ops import ConcatOp
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._combine_ops import AssignOp
from stratum.optimizer.logical._map_ops import DatetimeFieldOp, ExpressionMapOp
from stratum.optimizer.logical._metadata_ops import RenameOp
from stratum.optimizer.logical._ops import ValueOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._concat_execs import PolarsConcatOp
from stratum.optimizer.physical._fused_map_execs import PolarsFusedAssignOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._metadata_execs import PolarsRenameOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data

# The Q7 window: `var3` and `var4` in the upstream query.
START = date(1995, 1, 1)
END = date(1996, 12, 31)


def make_q7_tables():
    """Arrow-backed nation, customer, lineitem, orders and supplier.

    FRANCE and GERMANY ship to each other in both years, so all four groups
    exist and two of them sum several lines. Lines on the window start and
    on its end qualify. Every other line fails exactly one check: supplier and
    customer in the same nation, a third nation on either side, or a ship date
    before the window or after its end.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    nation_ds = table(
        ["n_nationkey", "n_name", "n_regionkey", "n_comment"],
        [
            [6, "FRANCE", 3, "France"],
            [7, "GERMANY", 3, "Germany"],
            [24, "UNITED STATES", 1, "United States"],
        ],
    )
    customer_ds = table(
        ["c_custkey", "c_name", "c_address", "c_nationkey", "c_phone",
         "c_acctbal", "c_mktsegment", "c_comment"],
        [
            [1, "Customer A", "Paris", 6, "16-111-111", 100.0, "BUILDING", "French customer"],
            [2, "Customer B", "Berlin", 7, "17-222-222", 200.0, "MACHINERY", "German customer"],
            [3, "Customer C", "Boston", 24, "34-333-333", 300.0, "AUTOMOBILE", "American customer"],
        ],
    )
    line_item_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipdate"],
        [
            [401, 1552, 102, 1, 17.0, 1000.0, 0.10, 0.02, "N", "O", date(1995, 1, 1)],
            [401, 673, 102, 2, 36.0, 2000.0, 0.05, 0.06, "N", "O", date(1995, 3, 9)],
            [401, 1062, 102, 3, 8.0, 3000.0, 0.00, 0.00, "R", "F", date(1996, 12, 31)],
            [401, 429, 101, 4, 28.0, 9000.0, 0.00, 0.04, "A", "F", date(1995, 5, 3)],
            [401, 1901, 102, 5, 11.0, 9000.0, 0.00, 0.08, "A", "F", date(1994, 12, 31)],
            [402, 88, 101, 1, 4.0, 4000.0, 0.10, 0.01, "N", "O", date(1995, 7, 1)],
            [402, 1444, 101, 2, 31.0, 5000.0, 0.20, 0.03, "R", "F", date(1996, 2, 2)],
            [402, 203, 101, 3, 6.0, 6000.0, 0.00, 0.05, "R", "F", date(1996, 4, 4)],
            [402, 1777, 101, 4, 19.0, 9000.0, 0.00, 0.07, "A", "F", date(1997, 1, 1)],
            [402, 956, 103, 5, 42.0, 9000.0, 0.00, 0.02, "N", "O", date(1995, 9, 9)],
            [403, 1205, 102, 1, 13.0, 9000.0, 0.00, 0.06, "R", "F", date(1995, 10, 10)],
        ],
    )
    orders_ds = table(
        ["o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice", "o_orderdate",
         "o_orderpriority", "o_clerk", "o_shippriority", "o_comment"],
        [
            [401, 1, "F", 100.0, date(1994, 12, 1), "1-URGENT", "Clerk A", 0, "French customer"],
            [402, 2, "F", 100.0, date(1995, 6, 1), "2-HIGH", "Clerk B", 0, "German customer"],
            [403, 3, "O", 100.0, date(1995, 8, 1), "3-MEDIUM", "Clerk C", 0, "American customer"],
        ],
    )
    supplier_ds = table(
        ["s_suppkey", "s_name", "s_address", "s_nationkey",
         "s_phone", "s_acctbal", "s_comment"],
        [
            [101, "Supplier A", "Lyon", 6, "16-101-101", 500.0, "French supplier"],
            [102, "Supplier B", "Munich", 7, "17-102-102", 600.0, "German supplier"],
            [103, "Supplier C", "Denver", 24, "34-103-103", 700.0, "American supplier"],
        ],
    )
    for frame, column in [(customer_ds, "c_acctbal"), (line_item_ds, "l_quantity"),
                          (line_item_ds, "l_extendedprice"),
                          (line_item_ds, "l_discount"), (line_item_ds, "l_tax"),
                          (orders_ds, "o_totalprice"), (supplier_ds, "s_acctbal")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    for frame, column in [(line_item_ds, "l_shipdate"), (orders_ds, "o_orderdate")]:
        frame[column] = pd.array(frame[column], dtype="date32[day][pyarrow]")

    return dict(nation_ds=nation_ds, customer_ds=customer_ds,
                line_item_ds=line_item_ds, orders_ds=orders_ds,
                supplier_ds=supplier_ds)


def q7_reference(nation_ds, customer_ds, line_item_ds, orders_ds, supplier_ds):
    """The upstream pandas query, with the five tables supplied by the fixture."""
    var1 = "FRANCE"
    var2 = "GERMANY"
    var3 = START
    var4 = END

    n1 = nation_ds[(nation_ds["n_name"] == var1)]
    n2 = nation_ds[(nation_ds["n_name"] == var2)]

    # Part 1
    jn1 = customer_ds.merge(n1, left_on="c_nationkey", right_on="n_nationkey")
    jn2 = jn1.merge(orders_ds, left_on="c_custkey", right_on="o_custkey")
    jn2 = jn2.rename(columns={"n_name": "cust_nation"})
    jn3 = jn2.merge(line_item_ds, left_on="o_orderkey", right_on="l_orderkey")
    jn4 = jn3.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn5 = jn4.merge(n2, left_on="s_nationkey", right_on="n_nationkey")
    df1 = jn5.rename(columns={"n_name": "supp_nation"})

    # Part 2
    jn1 = customer_ds.merge(n2, left_on="c_nationkey", right_on="n_nationkey")
    jn2 = jn1.merge(orders_ds, left_on="c_custkey", right_on="o_custkey")
    jn2 = jn2.rename(columns={"n_name": "cust_nation"})
    jn3 = jn2.merge(line_item_ds, left_on="o_orderkey", right_on="l_orderkey")
    jn4 = jn3.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn5 = jn4.merge(n1, left_on="s_nationkey", right_on="n_nationkey")
    df2 = jn5.rename(columns={"n_name": "supp_nation"})

    # Combine
    total = pd.concat([df1, df2])

    total = total[(total["l_shipdate"] >= var3) & (total["l_shipdate"] <= var4)]
    total["volume"] = total["l_extendedprice"] * (1.0 - total["l_discount"])
    total["l_year"] = total["l_shipdate"].dt.year

    gb = total.groupby(["supp_nation", "cust_nation", "l_year"], as_index=False)
    agg = gb.agg(revenue=pd.NamedAgg(column="volume", aggfunc="sum"))

    return agg.sort_values(by=["supp_nation", "cust_nation", "l_year"])


def build_q7_prefix(nation_ds, customer_ds, line_item_ds, orders_ds, supplier_ds):
    """Q7 up to the aggregation: both directions, stacked, filtered, with the
    volume and year columns.

    ``var1`` to ``var4`` stay as ``skrub.var``s so the values reach the fold as
    ``ValueOp``s rather than inline literals. They are only needed inside this
    stage, so they are not returned. ``pd.concat`` cannot take DataOps, so the
    halves are stacked with ``.skb.concat``, and DataOps are immutable, so the
    two ``total[...] = ...`` assignments become one ``.assign(...)``.
    """
    var1 = st.var("var1", "FRANCE")
    var2 = st.var("var2", "GERMANY")
    var3 = st.var("var3", START)
    var4 = st.var("var4", END)
    nation_ds = st.var("nation_ds", nation_ds)
    customer_ds = st.var("customer_ds", customer_ds)
    line_item_ds = st.var("line_item_ds", line_item_ds)
    orders_ds = st.var("orders_ds", orders_ds)
    supplier_ds = st.var("supplier_ds", supplier_ds)

    n1 = nation_ds[(nation_ds["n_name"] == var1)]
    n2 = nation_ds[(nation_ds["n_name"] == var2)]

    # Part 1
    jn1 = customer_ds.merge(n1, left_on="c_nationkey", right_on="n_nationkey")
    jn2 = jn1.merge(orders_ds, left_on="c_custkey", right_on="o_custkey")
    jn2 = jn2.rename(columns={"n_name": "cust_nation"})
    jn3 = jn2.merge(line_item_ds, left_on="o_orderkey", right_on="l_orderkey")
    jn4 = jn3.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn5 = jn4.merge(n2, left_on="s_nationkey", right_on="n_nationkey")
    df1 = jn5.rename(columns={"n_name": "supp_nation"})

    # Part 2
    jn1 = customer_ds.merge(n2, left_on="c_nationkey", right_on="n_nationkey")
    jn2 = jn1.merge(orders_ds, left_on="c_custkey", right_on="o_custkey")
    jn2 = jn2.rename(columns={"n_name": "cust_nation"})
    jn3 = jn2.merge(line_item_ds, left_on="o_orderkey", right_on="l_orderkey")
    jn4 = jn3.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn5 = jn4.merge(n1, left_on="s_nationkey", right_on="n_nationkey")
    df2 = jn5.rename(columns={"n_name": "supp_nation"})

    # Combine
    total = df1.skb.concat([df2])

    total = total[(total["l_shipdate"] >= var3) & (total["l_shipdate"] <= var4)]
    return total.assign(
        volume=total["l_extendedprice"] * (1.0 - total["l_discount"]),
        l_year=total["l_shipdate"].dt.year,
    )


def build_q7(nation_ds, customer_ds, line_item_ds, orders_ds, supplier_ds):
    """Complete Q7."""
    total = build_q7_prefix(nation_ds, customer_ds, line_item_ds, orders_ds,
                            supplier_ds)

    gb = total.groupby(["supp_nation", "cust_nation", "l_year"], as_index=False)
    agg = gb.agg(revenue=pd.NamedAgg(column="volume", aggfunc="sum"))

    return agg.sort_values(by=["supp_nation", "cust_nation", "l_year"])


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

def test_q7_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q7_tables()
    expected = q7_reference(**tables)
    result = _api.evaluate(build_q7(**tables))
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


# FIXME(#315): PolarsJoinOp does not suffix non-shared overlapping key `n_nationkey`.
# Remove this temporary xfail once #316 merges.
@pytest.mark.xfail(
    strict=False,
    raises=AssertionError,
    reason="PolarsJoinOp fails to suffix non-shared overlapping key n_nationkey (#315, fixed in #316)",
)
def test_q7_prefix_runs_on_polars():
    tables = make_q7_tables()
    nation = tables["nation_ds"]
    n1 = nation[nation["n_name"] == "FRANCE"]
    n2 = nation[nation["n_name"] == "GERMANY"]

    def direction(customer_nation, supplier_nation):
        return (
            tables["customer_ds"].merge(customer_nation,
                                        left_on="c_nationkey", right_on="n_nationkey")
            .merge(tables["orders_ds"], left_on="c_custkey", right_on="o_custkey")
            .rename(columns={"n_name": "cust_nation"})
            .merge(tables["line_item_ds"], left_on="o_orderkey", right_on="l_orderkey")
            .merge(tables["supplier_ds"], left_on="l_suppkey", right_on="s_suppkey")
            .merge(supplier_nation, left_on="s_nationkey", right_on="n_nationkey")
            .rename(columns={"n_name": "supp_nation"})
        )

    expected = pd.concat([direction(n1, n2), direction(n2, n1)])
    expected = expected[(expected["l_shipdate"] >= START)
                        & (expected["l_shipdate"] <= END)]
    expected = expected.assign(
        volume=expected["l_extendedprice"] * (1.0 - expected["l_discount"]),
        l_year=expected["l_shipdate"].dt.year)
    for column in ["o_orderdate", "l_shipdate"]:
        expected[column] = pd.to_datetime(expected[column])
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q7_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        result.to_pandas().sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        check_dtype=False)


# FIXME(#319): skrub's `.skb.concat(axis=0)` resets row labels via `ignore_index=True`,
# whereas `PandasConcatOp` preserves repeated labels.
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="PandasConcatOp(axis=0) preserves repeated row labels unlike skrub (#319)",
)
def test_q7_concat_labels_rows_like_skrub():
    """Stratum's stacked frame carries the row labels skrub's evaluation gives it.
    Pandas-only, since polars has no row labels, so no fixture."""
    dag = build_q7_prefix(**make_q7_tables())
    with st.config(implementation_selector="default"):
        pd.testing.assert_index_equal(dag.skb.eval().index, _api.evaluate(dag).index)


# --- the folded plan ------------------------------------------------------

def test_q7_plan_folds_joins(polars):
    """Each merge of both directions collapses to one join operator."""
    ops = _plan(build_q7_prefix(**make_q7_tables()))
    joins = [o for o in ops if isinstance(o, JoinOp)]

    # Both directions run the same chain, so each key pair appears twice. The
    # plan may interleave them, so compare as sorted lists.
    assert sorted(2 * [("c_nationkey", "n_nationkey"), ("c_custkey", "o_custkey"),
                       ("o_orderkey", "l_orderkey"), ("l_suppkey", "s_suppkey"),
                       ("s_nationkey", "n_nationkey")]) \
        == sorted((o.left_on, o.right_on) for o in joins)
    for op in joins:
        assert len(op.inputs) == 2, "each join should need only its two frames"
    if polars:
        assert all(isinstance(o, PolarsJoinOp) for o in joins)


def test_q7_filters_inline_the_constants(polars):
    """Both nation names and the window bounds are absorbed as ``Const``s."""
    ops = _plan(build_q7(**make_q7_tables()))
    filters = [o for o in ops if isinstance(o, MaskSelectionOp)]

    assert sorted([BinOpExpr(operator.eq, Col("n_name"), Const("FRANCE")),
                   BinOpExpr(operator.eq, Col("n_name"), Const("GERMANY")),
                   BinOpExpr(operator.and_,
                             BinOpExpr(operator.ge, Col("l_shipdate"), Const(START)),
                             BinOpExpr(operator.le, Col("l_shipdate"), Const(END)))],
                  key=repr) \
        == sorted((o.predicate for o in filters), key=repr)
    for sel in filters:
        assert len(sel.inputs) == 1, "the filter constants should not be graph inputs"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert all(isinstance(o, PolarsMaskSelectionOp) for o in filters)


def test_q7_folds_the_renames_and_the_concat(polars):
    """The four renames fold, and the two renamed halves stack in one concat
    that feeds the window filter."""
    ops = _plan(build_q7_prefix(**make_q7_tables()))
    renames = [o for o in ops if isinstance(o, RenameOp)]
    concat = _one(ops, ConcatOp)
    window = [o for o in ops if isinstance(o, MaskSelectionOp) and o.predicate
              == BinOpExpr(operator.and_,
                           BinOpExpr(operator.ge, Col("l_shipdate"), Const(START)),
                           BinOpExpr(operator.le, Col("l_shipdate"), Const(END)))]

    assert sorted(2 * ["cust_nation", "supp_nation"]) \
        == sorted(o.columns["n_name"] for o in renames)
    stacked = [concat.inputs[ref.k] for ref in concat.operands]
    assert ["supp_nation", "supp_nation"] == [o.columns["n_name"] for o in stacked]
    assert len(window) == 1 and window[0].inputs[0] is concat
    if polars:
        assert all(isinstance(o, PolarsRenameOp) for o in renames)
        assert isinstance(concat, PolarsConcatOp)


def test_q7_folds_volume_and_year(polars):
    """Both derived columns collapse to one assign over the stacked frame."""
    assign = _one(_plan(build_q7_prefix(**make_q7_tables())),
                  PolarsFusedAssignOp if polars else AssignOp)

    if polars:
        assert assign.entries == {
            "volume": BinOpExpr(operator.mul, Col("l_extendedprice"),
                                BinOpExpr(operator.sub, Const(1.0), Col("l_discount"))),
            "l_year": DtExpr(Col("l_shipdate"), "year"),
        }
        assert len(assign.inputs) == 1
    else:
        assert list(assign.kwargs) == ["volume", "l_year"]
        volume = assign.inputs[assign.kwargs["volume"].k]
        year = assign.inputs[assign.kwargs["l_year"].k]
        assert isinstance(volume, ExpressionMapOp) and volume.expr.op is operator.mul
        assert isinstance(year, DatetimeFieldOp) and year.field == "year"
        assert year.inputs[0].key == "l_shipdate"
        assert len(assign.inputs) == 3


def test_q7_folds_the_named_aggregation(polars):
    """The ``NamedAgg`` revenue sum folds into one aggregate and runs end to end."""
    tables = make_q7_tables()
    agg = _one(_plan(build_q7(**tables)), AggregateOp)

    assert (Col("supp_nation"), Col("cust_nation"), Col("l_year")) == agg.grouping
    assert (("revenue", AggExpr("sum", Col("volume"))),) == agg.aggregations
    if polars:
        assert isinstance(agg, PolarsAggregateOp)

    result = _api.evaluate(build_q7(**tables))
    result = result.to_pandas() if isinstance(result, pl.DataFrame) else result
    pd.testing.assert_frame_equal(q7_reference(**tables).reset_index(drop=True),
                                  result.reset_index(drop=True), check_dtype=False)


def test_q7_folds_the_sort(polars):
    """The final sort on the three group keys folds and closes the plan."""
    ops = _plan(build_q7(**make_q7_tables()))
    sort = _one(ops, SortOp)

    assert (("supp_nation", "cust_nation", "l_year"), True) \
        == (sort.by, sort.ascending)
    assert sort.inputs[0] is _one(ops, AggregateOp) and ops[-1] is sort
    if polars:
        assert isinstance(sort, PolarsSortOp)


def test_q7_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    The nation names and the window bounds are inlined, so all three masks can
    use the query fast path. Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q7_tables()
    nation = tables["nation_ds"]
    expected_nations = [nation[nation["n_name"] == name].reset_index(drop=True)
                        for name in ("FRANCE", "GERMANY")]
    line_item = tables["line_item_ds"]
    expected_window = line_item[(line_item["l_shipdate"] >= START)
                                & (line_item["l_shipdate"] <= END)
                                ].reset_index(drop=True)

    def by_predicate(ops, predicate):
        matches = [o for o in ops
                   if isinstance(o, MaskSelectionOp) and o.predicate == predicate]
        assert len(matches) == 1, \
            f"expected exactly one selection for {predicate}, got {len(matches)}"
        return matches[0]

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q7(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        # Look each filter up by predicate, not by position in the plan, so
        # this test does not care what order the optimizer emits them in.
        france = by_predicate(ops, BinOpExpr(operator.eq, Col("n_name"),
                                             Const("FRANCE")))
        germany = by_predicate(ops, BinOpExpr(operator.eq, Col("n_name"),
                                              Const("GERMANY")))
        window = by_predicate(
            ops, BinOpExpr(operator.and_,
                           BinOpExpr(operator.ge, Col("l_shipdate"), Const(START)),
                           BinOpExpr(operator.le, Col("l_shipdate"), Const(END))))
        for sel, expected in zip((france, germany), expected_nations):
            assert isinstance(sel, impl)
            pd.testing.assert_frame_equal(
                expected, pd.DataFrame(sel.process([nation])
                                       ).reset_index(drop=True), check_dtype=False)
        # The window runs on the stacked frame in the query. The ship date is a
        # line item column, so it filters the line items alone the same way.
        assert isinstance(window, impl)
        pd.testing.assert_frame_equal(
            expected_window,
            pd.DataFrame(window.process([line_item])
                         ).reset_index(drop=True), check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
