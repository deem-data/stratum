"""PDS Q21 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q21.py`` in polars-benchmark. :func:`q21_reference`
is that query without the benchmark's IO wrapper. :func:`build_q21` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query counts, per supplier in one nation, the failed multi-supplier orders
where only that supplier was late. Two counts per order reuse one column name, so
the join between them suffixes it. Three more joins and two filters feed a
``size``, renamed with ``set_axis``, sorted and limited to 100.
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
from stratum.optimizer.logical._column_expr import AggExpr, AllCols, BinOpExpr, Col, Const
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._metadata_ops import RenameOp
from stratum.optimizer.logical._ops import ValueOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp, SliceSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._conversion import ConversionOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._representation import FrameLib, frame_lib
from stratum.optimizer.physical._selection_execs import (
    PolarsMaskSelectionOp, PolarsSliceSelectionOp)
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data


def make_q21_tables():
    """Arrow-backed lineitem, nation, orders and supplier.

    Supplier A was the only late supplier on two failed orders, suppliers B and C
    on one each, so the sort needs both keys. Every other order fails exactly one
    check: two late suppliers, a single line, an open status, or a late supplier
    outside SAUDI ARABIA. Receipts on the commit date do not count as late.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    def line(orderkey, suppkey, number, late):
        commit = date(1995, 1, 10)
        receipt = date(1995, 1, 11) if late else commit
        return [orderkey, 1552, suppkey, number, 10.0, 100.0, 0.05, 0.02, "N", "O",
                date(1995, 1, 5), commit, receipt]

    lineitem_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipdate", "l_commitdate", "l_receiptdate"],
        [
            line(1401, 101, 1, True), line(1401, 102, 2, False),
            line(1402, 101, 1, True), line(1402, 102, 2, True),
            line(1403, 101, 1, True),
            line(1404, 101, 1, True), line(1404, 102, 2, False),
            line(1405, 103, 1, True), line(1405, 102, 2, False),
            line(1406, 102, 1, True), line(1406, 101, 2, False),
            line(1407, 101, 1, True), line(1407, 102, 2, False),
            line(1408, 104, 1, True), line(1408, 102, 2, False),
        ],
    )
    nation_ds = table(
        ["n_nationkey", "n_name", "n_regionkey", "n_comment"],
        [
            [20, "SAUDI ARABIA", 4, "Saudi Arabia"],
            [6, "FRANCE", 3, "France"],
        ],
    )
    orders_ds = table(
        ["o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice", "o_orderdate",
         "o_orderpriority", "o_clerk", "o_shippriority", "o_comment"],
        [
            [1401, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Supplier A late"],
            [1402, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Two late suppliers"],
            [1403, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "One line"],
            [1404, 1, "O", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Open order"],
            [1405, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "French supplier late"],
            [1406, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Supplier B late"],
            [1407, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Supplier A late"],
            [1408, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "Supplier C late"],
        ],
    )
    supplier_ds = table(
        ["s_suppkey", "s_name", "s_address", "s_nationkey",
         "s_phone", "s_acctbal", "s_comment"],
        [
            [101, "Supplier A", "Riyadh", 20, "30-101-101", 500.0, "Saudi supplier"],
            [102, "Supplier B", "Jeddah", 20, "30-102-102", 600.0, "Saudi supplier"],
            [103, "Supplier D", "Lyon", 6, "16-103-103", 700.0, "French supplier"],
            [104, "Supplier C", "Mecca", 20, "30-104-104", 800.0, "Saudi supplier"],
        ],
    )
    for frame, column in [(lineitem_ds, "l_quantity"), (lineitem_ds, "l_extendedprice"),
                          (lineitem_ds, "l_discount"), (lineitem_ds, "l_tax"),
                          (orders_ds, "o_totalprice"), (supplier_ds, "s_acctbal")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    for frame, column in [(lineitem_ds, "l_shipdate"), (lineitem_ds, "l_commitdate"),
                          (lineitem_ds, "l_receiptdate"), (orders_ds, "o_orderdate")]:
        frame[column] = pd.array(frame[column], dtype="date32[day][pyarrow]")

    return dict(lineitem_ds=lineitem_ds, nation_ds=nation_ds, orders_ds=orders_ds,
                supplier_ds=supplier_ds)


def q21_reference(lineitem_ds, nation_ds, orders_ds, supplier_ds):
    """The upstream pandas query, with the four tables supplied by the fixture."""
    var1 = "SAUDI ARABIA"

    # Find orders with multiple suppliers
    supp_per_order = lineitem_ds.groupby("l_orderkey", as_index=False).agg(
        n_supp_by_order=pd.NamedAgg(column="l_suppkey", aggfunc="count")
    )
    multi_supp_orders = supp_per_order[supp_per_order["n_supp_by_order"] > 1]

    # Join with lineitem where receiptdate > commitdate
    late_lineitem = lineitem_ds[
        lineitem_ds["l_receiptdate"] > lineitem_ds["l_commitdate"]
    ]
    jn1 = multi_supp_orders.merge(late_lineitem, on="l_orderkey", how="inner")

    # Re-calculate suppliers per order for the late items
    supp_per_order2 = jn1.groupby("l_orderkey", as_index=False).agg(
        n_supp_by_order=pd.NamedAgg(column="l_suppkey", aggfunc="count")
    )

    # Join back with lineitem data
    jn2 = supp_per_order2.merge(jn1, on="l_orderkey")

    # Filter to orders where only one supplier was late
    jn2 = jn2[jn2["n_supp_by_order_x"] == 1]

    # Join with supplier, nation, and orders
    jn3 = jn2.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn4 = jn3.merge(nation_ds, left_on="s_nationkey", right_on="n_nationkey")
    jn5 = jn4.merge(orders_ds, left_on="l_orderkey", right_on="o_orderkey")

    # Filter by nation and order status
    jn5 = jn5[jn5["n_name"] == var1]
    jn5 = jn5[jn5["o_orderstatus"] == "F"]

    # Group by supplier name and count
    gb = jn5.groupby("s_name", as_index=False)
    agg = gb.size()
    agg.columns = ["s_name", "numwait"]

    return agg.sort_values(
        by=["numwait", "s_name"], ascending=[False, True]
    ).head(100)


def build_q21_prefix(lineitem_ds, nation_ds, orders_ds, supplier_ds):
    """Q21 up to the last aggregation: both counts per order, the five joins and
    all four filters.

    ``var1`` stays a ``skrub.var`` so the nation reaches the fold as a ``ValueOp``
    rather than an inline literal.
    """
    var1 = st.var("var1", "SAUDI ARABIA")
    lineitem_ds = st.var("lineitem_ds", lineitem_ds)
    nation_ds = st.var("nation_ds", nation_ds)
    orders_ds = st.var("orders_ds", orders_ds)
    supplier_ds = st.var("supplier_ds", supplier_ds)

    # Find orders with multiple suppliers
    supp_per_order = lineitem_ds.groupby("l_orderkey", as_index=False).agg(
        n_supp_by_order=pd.NamedAgg(column="l_suppkey", aggfunc="count")
    )
    multi_supp_orders = supp_per_order[supp_per_order["n_supp_by_order"] > 1]

    # Join with lineitem where receiptdate > commitdate
    late_lineitem = lineitem_ds[
        lineitem_ds["l_receiptdate"] > lineitem_ds["l_commitdate"]
    ]
    jn1 = multi_supp_orders.merge(late_lineitem, on="l_orderkey", how="inner")

    # Re-calculate suppliers per order for the late items
    supp_per_order2 = jn1.groupby("l_orderkey", as_index=False).agg(
        n_supp_by_order=pd.NamedAgg(column="l_suppkey", aggfunc="count")
    )

    # Join back with lineitem data
    jn2 = supp_per_order2.merge(jn1, on="l_orderkey")

    # Filter to orders where only one supplier was late
    jn2 = jn2[jn2["n_supp_by_order_x"] == 1]

    # Join with supplier, nation, and orders
    jn3 = jn2.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn4 = jn3.merge(nation_ds, left_on="s_nationkey", right_on="n_nationkey")
    jn5 = jn4.merge(orders_ds, left_on="l_orderkey", right_on="o_orderkey")

    # Filter by nation and order status
    jn5 = jn5[jn5["n_name"] == var1]
    return jn5[jn5["o_orderstatus"] == "F"]


def build_q21(lineitem_ds, nation_ds, orders_ds, supplier_ds):
    """Complete Q21. DataOps are immutable, so ``agg.columns = [...]`` becomes
    ``set_axis``."""
    jn5 = build_q21_prefix(lineitem_ds, nation_ds, orders_ds, supplier_ds)

    # Group by supplier name and count
    gb = jn5.groupby("s_name", as_index=False)
    agg = gb.size()
    agg = agg.set_axis(["s_name", "numwait"], axis=1)

    return agg.sort_values(
        by=["numwait", "s_name"], ascending=[False, True]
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

def test_q21_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q21_tables()
    expected = q21_reference(**tables)
    result = _api.evaluate(build_q21(**tables))
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q21_prefix_runs_on_polars():
    tables = make_q21_tables()
    line_item = tables["lineitem_ds"]
    counts = line_item.groupby("l_orderkey", as_index=False).agg(
        n_supp_by_order=pd.NamedAgg(column="l_suppkey", aggfunc="count"))
    jn1 = counts[counts["n_supp_by_order"] > 1].merge(
        line_item[line_item["l_receiptdate"] > line_item["l_commitdate"]],
        on="l_orderkey", how="inner")
    late_counts = jn1.groupby("l_orderkey", as_index=False).agg(
        n_supp_by_order=pd.NamedAgg(column="l_suppkey", aggfunc="count"))
    jn2 = late_counts.merge(jn1, on="l_orderkey")
    expected = (
        jn2[jn2["n_supp_by_order_x"] == 1]
        .merge(tables["supplier_ds"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(tables["nation_ds"], left_on="s_nationkey", right_on="n_nationkey")
        .merge(tables["orders_ds"], left_on="l_orderkey", right_on="o_orderkey")
    )
    expected = expected[expected["n_name"] == "SAUDI ARABIA"]
    expected = expected[expected["o_orderstatus"] == "F"]
    for column in ["l_shipdate", "l_commitdate", "l_receiptdate", "o_orderdate"]:
        expected[column] = pd.to_datetime(expected[column])
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q21_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        result.to_pandas().sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q21_plan_folds_joins(polars):
    """Each merge in the prefix collapses to one join operator, and ``on=``
    resolves to the shared key on both sides."""
    ops = _plan(build_q21_prefix(**make_q21_tables()))
    joins = [o for o in ops if isinstance(o, JoinOp)]

    assert [("l_orderkey", "l_orderkey"), ("l_orderkey", "l_orderkey"),
            ("l_suppkey", "s_suppkey"), ("s_nationkey", "n_nationkey"),
            ("l_orderkey", "o_orderkey")] == [(o.left_on, o.right_on) for o in joins]
    if polars:
        assert all(isinstance(o, PolarsJoinOp) for o in joins)


def test_q21_filters_inline_the_constants(polars):
    """The nation becomes a ``Const``, the late-line filter compares columns, and
    the filter on the suffixed count reads the name the join produced."""
    ops = _plan(build_q21_prefix(**make_q21_tables()))
    filters = [o for o in ops if isinstance(o, MaskSelectionOp)]

    assert sorted([BinOpExpr(operator.gt, Col("n_supp_by_order"), Const(1)),
                   BinOpExpr(operator.gt, Col("l_receiptdate"), Col("l_commitdate")),
                   BinOpExpr(operator.eq, Col("n_supp_by_order_x"), Const(1)),
                   BinOpExpr(operator.eq, Col("n_name"), Const("SAUDI ARABIA")),
                   BinOpExpr(operator.eq, Col("o_orderstatus"), Const("F"))],
                  key=repr) \
        == sorted((o.predicate for o in filters), key=repr)
    for sel in filters:
        assert len(sel.inputs) == 1, "the filter constants should not be graph inputs"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert all(isinstance(o, PolarsMaskSelectionOp) for o in filters)


def test_q21_folds_the_aggregations(polars):
    """Both per-order counts and the final ``size`` each fold into one aggregate,
    and the query runs end to end."""
    tables = make_q21_tables()
    per_order, late_per_order, per_supplier = [
        o for o in _plan(build_q21(**tables)) if isinstance(o, AggregateOp)]

    count = (("n_supp_by_order", AggExpr("count", Col("l_suppkey"))),)
    assert ((Col("l_orderkey"),), count) == (per_order.grouping, per_order.aggregations)
    assert ((Col("l_orderkey"),), count) == (late_per_order.grouping,
                                             late_per_order.aggregations)
    assert (Col("s_name"),) == per_supplier.grouping
    assert ((None, AggExpr("size", AllCols())),) == per_supplier.aggregations
    if polars:
        assert isinstance(per_order, PolarsAggregateOp)
        assert isinstance(late_per_order, PolarsAggregateOp)
        assert isinstance(per_supplier, PolarsAggregateOp)

    result = _api.evaluate(build_q21(**tables))
    result = result.to_pandas() if isinstance(result, pl.DataFrame) else result
    pd.testing.assert_frame_equal(q21_reference(**tables).reset_index(drop=True),
                                  result.reset_index(drop=True), check_dtype=False)


def test_q21_folds_the_sort_and_limit(polars):
    """The mixed-direction sort and ``head`` fold and close the plan, after the
    ``set_axis`` call."""
    ops = _plan(build_q21(**make_q21_tables()))
    sort = _one(ops, SortOp)
    head = _one(ops, SliceSelectionOp)

    assert (("numwait", "s_name"), (False, True), 100) == (sort.by, sort.ascending, head.n)
    assert head.inputs[0] is sort and ops[-1] is head
    if polars:
        assert isinstance(sort, PolarsSortOp)
        assert isinstance(head, PolarsSliceSelectionOp)


def test_q21_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    All five masks compare columns or inlined values, so all can use the query
    fast path. Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q21_tables()
    line_item = tables["lineitem_ds"]
    expected = line_item[line_item["l_receiptdate"] > line_item["l_commitdate"]
                         ].reset_index(drop=True)
    late = BinOpExpr(operator.gt, Col("l_receiptdate"), Col("l_commitdate"))

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q21(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        filters = [o for o in ops if isinstance(o, MaskSelectionOp)]
        assert len(filters) == 5
        for sel in filters:
            assert isinstance(sel, impl)
        sel = next(o for o in filters if o.predicate == late)
        pd.testing.assert_frame_equal(
            expected,
            pd.DataFrame(sel.process([line_item])).reset_index(drop=True),
            check_dtype=False)


def test_q21_plan_needs_no_conversion():
    """Every step of the query has a polars form, so none should cross libraries."""
    with st.config(implementation_selector="greedy"):
        ops = _plan(build_q21(**make_q21_tables()))

    rename = _one(ops, RenameOp)
    assert rename.positional and rename.columns == ("s_name", "numwait")
    assert isinstance(rename.inputs[0], PolarsAggregateOp)
    assert frame_lib(rename) is frame_lib(rename.inputs[0]) is FrameLib.POLARS
    assert _one(ops, PolarsSortOp).inputs[0] is rename
    assert [] == [o for o in ops if isinstance(o, ConversionOp)]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
