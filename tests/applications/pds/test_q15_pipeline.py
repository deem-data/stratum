"""PDS Q15 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q15.py`` in polars-benchmark. :func:`q15_reference`
is that query without the benchmark's IO wrapper. :func:`build_q15` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query finds the suppliers with the highest revenue in one quarter. A
``pd.Timestamp`` window and a revenue column feed a per-supplier sum. Its maximum
is a scalar step outside the frame operators: it reaches the filter after the
supplier join as a graph input.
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
    AggExpr, AllCols, BinOpExpr, Col, Const, OperandLeaf)
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._combine_ops import AssignOp
from stratum.optimizer.logical._map_ops import ExpressionMapOp
from stratum.optimizer.logical._metadata_ops import RenameOp
from stratum.optimizer.logical._ops import OperandRef, ValueOp
from stratum.optimizer.logical._projection_ops import ColumnProjectionOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._conversion import ConversionOp
from stratum.optimizer.physical._fused_map_execs import PolarsFusedAssignOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._metadata_execs import PolarsRenameOp
from stratum.optimizer.physical._projection_execs import PolarsColumnProjectionOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data

# The Q15 window: `var1` and `var2` in the upstream query.
START = pd.Timestamp("1996-01-01")
END = pd.Timestamp("1996-04-01")

SELECTED = ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]


def make_q15_tables():
    """Arrow-backed lineitem and supplier.

    Suppliers 102 and 103 tie on the maximum revenue of 1500, 102 across two
    lines, and the supplier table lists them out of key order, so both must
    survive the filter and the sort must reorder them. Supplier 101 earns less
    and supplier 104 has no lines. The lines before the window and on its end
    would make supplier 101 the maximum if they were counted.

    Dates are Arrow timestamps rather than date32: the upstream query compares
    them with ``pd.Timestamp``, which pandas 3 refuses against a date32 column
    (pandas GH#62157), while the benchmark's pinned pandas 2.3 accepted it.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    lineitem_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipdate"],
        [
            [1101, 1552, 102, 1, 17.0, 1000.0, 0.00, 0.02, "N", "O", date(1996, 1, 1)],
            [1102, 673, 102, 1, 36.0, 1000.0, 0.50, 0.06, "N", "O", date(1996, 2, 1)],
            [1103, 1062, 103, 1, 8.0, 1500.0, 0.00, 0.00, "R", "F", date(1996, 3, 31)],
            [1104, 429, 101, 1, 28.0, 1000.0, 0.00, 0.04, "A", "F", date(1996, 2, 2)],
            [1105, 1901, 101, 1, 11.0, 9000.0, 0.00, 0.08, "A", "F", date(1995, 12, 31)],
            [1106, 88, 101, 1, 4.0, 9000.0, 0.00, 0.01, "N", "O", date(1996, 4, 1)],
        ],
    )
    supplier_ds = table(
        ["s_suppkey", "s_name", "s_address", "s_nationkey",
         "s_phone", "s_acctbal", "s_comment"],
        [
            [103, "Supplier C", "Lyon", 6, "16-103-103", 700.0, "Tied maximum"],
            [102, "Supplier B", "Munich", 7, "17-102-102", 600.0, "Tied maximum"],
            [101, "Supplier A", "Recife", 2, "12-101-101", 500.0, "Lower revenue"],
            [104, "Supplier D", "Denver", 24, "34-104-104", 800.0, "No lines"],
        ],
    )
    for frame, column in [(lineitem_ds, "l_quantity"), (lineitem_ds, "l_extendedprice"),
                          (lineitem_ds, "l_discount"), (lineitem_ds, "l_tax"),
                          (supplier_ds, "s_acctbal")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    lineitem_ds["l_shipdate"] = lineitem_ds["l_shipdate"].astype("timestamp[us][pyarrow]")

    return dict(lineitem_ds=lineitem_ds, supplier_ds=supplier_ds)


def q15_reference(lineitem_ds, supplier_ds):
    """The upstream pandas query, with the two tables supplied by the fixture."""
    var1 = START
    var2 = END

    filtered_lineitem = lineitem_ds[
        (lineitem_ds["l_shipdate"] >= var1) & (lineitem_ds["l_shipdate"] < var2)
    ]
    filtered_lineitem["revenue"] = filtered_lineitem["l_extendedprice"] * (
        1 - filtered_lineitem["l_discount"]
    )
    revenue = filtered_lineitem.groupby("l_suppkey", as_index=False).agg(
        total_revenue=pd.NamedAgg(column="revenue", aggfunc="sum")
    )
    revenue = revenue.rename(columns={"l_suppkey": "supplier_no"})

    max_revenue = revenue["total_revenue"].max()

    jn = supplier_ds.merge(revenue, left_on="s_suppkey", right_on="supplier_no")
    jn = jn[jn["total_revenue"] == max_revenue]

    result = jn.loc[
        :, ["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]
    ]
    return result.sort_values("s_suppkey")


def build_q15_prefix(lineitem_ds):
    """Q15 up to the maximum: the window, revenue, the sum per supplier and the
    rename.

    ``var1`` and ``var2`` stay as ``skrub.var``s so the values reach the fold
    as ``ValueOp``s rather than inline literals. They are only needed inside
    this stage, so they are not returned. DataOps are immutable, so the
    ``filtered_lineitem[...] = ...`` assignment becomes one ``.assign(...)``.
    """
    var1 = st.var("var1", START)
    var2 = st.var("var2", END)
    lineitem_ds = st.var("lineitem_ds", lineitem_ds)

    filtered_lineitem = lineitem_ds[
        (lineitem_ds["l_shipdate"] >= var1) & (lineitem_ds["l_shipdate"] < var2)
    ]
    filtered_lineitem = filtered_lineitem.assign(
        revenue=filtered_lineitem["l_extendedprice"] * (
            1 - filtered_lineitem["l_discount"]
        )
    )
    revenue = filtered_lineitem.groupby("l_suppkey", as_index=False).agg(
        total_revenue=pd.NamedAgg(column="revenue", aggfunc="sum")
    )
    return revenue.rename(columns={"l_suppkey": "supplier_no"})


def build_q15(lineitem_ds, supplier_ds):
    """Complete Q15, column selection uses ``[]`` indexing instead of pandas ``loc``."""
    revenue = build_q15_prefix(lineitem_ds)
    supplier_ds = st.var("supplier_ds", supplier_ds)

    max_revenue = revenue["total_revenue"].max()

    jn = supplier_ds.merge(revenue, left_on="s_suppkey", right_on="supplier_no")
    jn = jn[jn["total_revenue"] == max_revenue]

    result = jn[["s_suppkey", "s_name", "s_address", "s_phone", "total_revenue"]]
    return result.sort_values("s_suppkey")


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

def test_q15_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q15_tables()
    expected = q15_reference(**tables)
    result = _api.evaluate(build_q15(**tables))
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q15_prefix_runs_on_polars():
    tables = make_q15_tables()
    expected = tables["lineitem_ds"]
    expected = expected[(expected["l_shipdate"] >= START)
                        & (expected["l_shipdate"] < END)]
    expected = expected.assign(
        revenue=expected["l_extendedprice"] * (1 - expected["l_discount"]))
    expected = expected.groupby("l_suppkey", as_index=False).agg(
        total_revenue=pd.NamedAgg(column="revenue", aggfunc="sum"))
    expected = expected.rename(columns={"l_suppkey": "supplier_no"})
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q15_prefix(tables["lineitem_ds"]))
    assert isinstance(result, pl.DataFrame)
    pd.testing.assert_frame_equal(expected.reset_index(drop=True),
                                  result.to_pandas().reset_index(drop=True),
                                  check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q15_folds_the_window_revenue_and_aggregation(polars):
    """The window becomes one mask with ``Const`` bounds, revenue one assign,
    and the ``NamedAgg`` sum one aggregate followed by the rename."""
    ops = _plan(build_q15_prefix(make_q15_tables()["lineitem_ds"]))
    sel = _one(ops, MaskSelectionOp)
    assign = _one(ops, PolarsFusedAssignOp if polars else AssignOp)
    agg = _one(ops, AggregateOp)
    rename = _one(ops, RenameOp)

    assert BinOpExpr(operator.and_,
                     BinOpExpr(operator.ge, Col("l_shipdate"), Const(START)),
                     BinOpExpr(operator.lt, Col("l_shipdate"), Const(END))) == sel.predicate
    assert len(sel.inputs) == 1, "the bounds should not be graph inputs"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert assign.entries == {
            "revenue": BinOpExpr(operator.mul, Col("l_extendedprice"),
                                 BinOpExpr(operator.sub, Const(1), Col("l_discount"))),
        }
        assert len(assign.inputs) == 1
        assert isinstance(sel, PolarsMaskSelectionOp)
        assert isinstance(agg, PolarsAggregateOp)
        assert isinstance(rename, PolarsRenameOp)
    else:
        assert list(assign.kwargs) == ["revenue"]
        revenue = assign.inputs[assign.kwargs["revenue"].k]
        assert isinstance(revenue, ExpressionMapOp) and revenue.expr.op is operator.mul
        assert len(assign.inputs) == 2
    assert (Col("l_suppkey"),) == agg.grouping
    assert (("total_revenue", AggExpr("sum", Col("revenue"))),) == agg.aggregations
    assert {"l_suppkey": "supplier_no"} == rename.columns and rename.inputs[0] is agg


def test_q15_plan_folds_the_join(polars):
    """The merge collapses to one join of the suppliers with the renamed sums."""
    ops = _plan(build_q15(**make_q15_tables()))
    join = _one(ops, JoinOp)

    assert ("s_suppkey", "supplier_no") == (join.left_on, join.right_on)
    source = join.inputs[1]
    if isinstance(source, ConversionOp):
        assert len(source.inputs) == 1
        source = source.inputs[0]
    assert source is _one(ops, RenameOp)
    if polars:
        assert isinstance(join, PolarsJoinOp)


def test_q15_maximum_filter_reads_the_scalar(polars):
    """The filter after the join compares with the maximum as its one extra
    input. Projection and sort follow it and close the plan."""
    ops = _plan(build_q15(**make_q15_tables()))
    join = _one(ops, JoinOp)
    maximum_agg = _one(
        [o for o in ops if isinstance(o, AggregateOp) and not o.grouped],
        AggregateOp,
    )
    maximum = [o for o in ops if isinstance(o, MaskSelectionOp) and o.inputs[0] is join]
    sort = _one(ops, SortOp)

    assert len(maximum) == 1
    sel = maximum[0]
    # The other projection is the ``total_revenue`` series the maximum reads.
    projection = sort.inputs[0]
    assert isinstance(projection, ColumnProjectionOp)
    assert BinOpExpr(operator.eq, Col("total_revenue"),
                     OperandLeaf(OperandRef(1))) == sel.predicate
    assert len(sel.inputs) == 2, "the filter should read the join and the maximum"
    assert ((None, AggExpr("max", AllCols())),) == maximum_agg.aggregations
    assert sel.inputs[1] is maximum_agg, "the scalar operand should come from the maximum"
    assert SELECTED == projection.key and projection.inputs[0] is sel
    assert (("s_suppkey",), True) == (sort.by, sort.ascending)
    assert sort.inputs[0] is projection and ops[-1] is sort
    if polars:
        assert isinstance(sel, PolarsMaskSelectionOp)
        assert isinstance(projection, PolarsColumnProjectionOp)
        assert isinstance(sort, PolarsSortOp)


def test_q15_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    Only the window can use the query fast path: its bounds are inlined, while
    the maximum stays an ``OperandLeaf``, which makes ``to_pandas_query`` return
    ``None``. Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q15_tables()
    df = tables["lineitem_ds"]
    expected = df[(df["l_shipdate"] >= START) & (df["l_shipdate"] < END)
                  ].reset_index(drop=True)

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q15(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        window = [o for o in ops if isinstance(o, MaskSelectionOp)
                  and o.predicate == BinOpExpr(
                      operator.and_,
                      BinOpExpr(operator.ge, Col("l_shipdate"), Const(START)),
                      BinOpExpr(operator.lt, Col("l_shipdate"), Const(END)))]
        maximum = [o for o in ops if isinstance(o, MaskSelectionOp)
                   and o.predicate == BinOpExpr(operator.eq, Col("total_revenue"),
                                                OperandLeaf(OperandRef(1)))]
        assert len(window) == 1 and len(maximum) == 1
        assert isinstance(window[0], impl)
        assert isinstance(maximum[0], PandasIndexSelectionOp)
        pd.testing.assert_frame_equal(
            expected,
            pd.DataFrame(window[0].process([df])).reset_index(drop=True),
            check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
