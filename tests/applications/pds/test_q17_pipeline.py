"""PDS Q17 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q17.py`` in polars-benchmark. :func:`q17_reference`
is that query without the benchmark's IO wrapper. :func:`build_q17` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query estimates the yearly revenue lost to small orders. One filtered part
join feeds a per-part average that is scaled and joined back on the same frame,
so the join is shared. Lines below the scaled average are summed, and the total
and its rounded division are scalar steps that end in a one-row frame.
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
from stratum.optimizer.logical._combine_ops import AssignOp
from stratum.optimizer.logical._map_ops import ExpressionMapOp
from stratum.optimizer.logical._ops import ValueOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._fused_map_execs import PolarsFusedAssignOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.frontend._skrub_graph import get_data


def make_q17_tables():
    """Arrow-backed lineitem and part.

    Parts 1 and 2 qualify. Part 1 averages 10, so the scaled average is 2 and
    its quantity 1 line counts while the line exactly on 2 does not. Part 2
    averages 50, so its quantity 1 line counts too, against a different scaled
    average. The two counted lines total 2100, a yearly 300.0. Parts 3 and 4
    fail one of the two part checks, and part 5 matches them but has no lines.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    lineitem_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipdate"],
        [
            [1201, 1, 93, 1, 1.0, 700.0, 0.04, 0.02, "N", "O", date(1995, 1, 5)],
            [1201, 1, 28, 2, 2.0, 9000.0, 0.09, 0.06, "N", "O", date(1995, 1, 9)],
            [1202, 1, 75, 1, 27.0, 9000.0, 0.02, 0.00, "R", "F", date(1995, 2, 7)],
            [1203, 2, 41, 1, 1.0, 1400.0, 0.06, 0.04, "A", "F", date(1995, 3, 3)],
            [1203, 2, 12, 2, 99.0, 9000.0, 0.00, 0.08, "A", "F", date(1995, 3, 4)],
            [1204, 3, 67, 1, 1.0, 9000.0, 0.03, 0.01, "N", "O", date(1995, 4, 6)],
            [1204, 3, 39, 2, 99.0, 9000.0, 0.07, 0.03, "R", "F", date(1995, 4, 8)],
            [1205, 4, 81, 1, 1.0, 9000.0, 0.01, 0.05, "R", "F", date(1995, 5, 2)],
            [1205, 4, 54, 2, 99.0, 9000.0, 0.05, 0.07, "A", "F", date(1995, 5, 3)],
        ],
    )
    part_ds = table(
        ["p_partkey", "p_name", "p_mfgr", "p_brand", "p_type",
         "p_size", "p_container", "p_retailprice", "p_comment"],
        [
            [1, "Part A", "MFGR1", "Brand#23", "STANDARD TIN", 15, "MED BOX", 100.0, "Qualifying"],
            [2, "Part B", "MFGR1", "Brand#23", "SMALL TIN", 15, "MED BOX", 100.0, "Qualifying"],
            [3, "Part C", "MFGR1", "Brand#23", "LARGE TIN", 15, "SM CASE", 100.0, "Wrong container"],
            [4, "Part D", "MFGR2", "Brand#12", "ECONOMY TIN", 15, "MED BOX", 100.0, "Wrong brand"],
            [5, "Part E", "MFGR1", "Brand#23", "PROMO TIN", 15, "MED BOX", 100.0, "No lines"],
        ],
    )
    for frame, column in [(lineitem_ds, "l_quantity"), (lineitem_ds, "l_extendedprice"),
                          (lineitem_ds, "l_discount"), (lineitem_ds, "l_tax"),
                          (part_ds, "p_retailprice")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    lineitem_ds["l_shipdate"] = pd.array(lineitem_ds["l_shipdate"],
                                         dtype="date32[day][pyarrow]")

    return dict(lineitem_ds=lineitem_ds, part_ds=part_ds)


def q17_reference(lineitem_ds, part_ds):
    """The upstream pandas query, with the two tables supplied by the fixture."""
    var1 = "Brand#23"
    var2 = "MED BOX"

    filtered_part = part_ds[
        (part_ds["p_brand"] == var1) & (part_ds["p_container"] == var2)
    ]

    jn = filtered_part.merge(lineitem_ds, left_on="p_partkey", right_on="l_partkey")

    # Calculate average quantity per partkey
    avg_qty = jn.groupby("p_partkey", as_index=False).agg(
        avg_quantity=pd.NamedAgg(column="l_quantity", aggfunc="mean")
    )
    avg_qty["avg_quantity"] = 0.2 * avg_qty["avg_quantity"]

    jn2 = jn.merge(avg_qty, on="p_partkey")
    jn2 = jn2[jn2["l_quantity"] < jn2["avg_quantity"]]

    avg_yearly = round(jn2["l_extendedprice"].sum() / 7.0, 2)
    return pd.DataFrame({"avg_yearly": [avg_yearly]})


def build_q17_prefix(lineitem_ds, part_ds):
    """Q17 up to the total: the part filter, the shared join, the scaled average
    joined back, and the quantity filter.

    ``var1`` and ``var2`` stay as ``skrub.var``s so the values reach the fold
    as ``ValueOp``s rather than inline literals. They are only needed inside
    this stage, so they are not returned. DataOps are immutable, so the
    ``avg_qty[...] = ...`` assignment becomes one ``.assign(...)``.
    """
    var1 = st.var("var1", "Brand#23")
    var2 = st.var("var2", "MED BOX")
    lineitem_ds = st.var("lineitem_ds", lineitem_ds)
    part_ds = st.var("part_ds", part_ds)

    filtered_part = part_ds[
        (part_ds["p_brand"] == var1) & (part_ds["p_container"] == var2)
    ]

    jn = filtered_part.merge(lineitem_ds, left_on="p_partkey", right_on="l_partkey")

    # Calculate average quantity per partkey
    avg_qty = jn.groupby("p_partkey", as_index=False).agg(
        avg_quantity=pd.NamedAgg(column="l_quantity", aggfunc="mean")
    )
    avg_qty = avg_qty.assign(avg_quantity=0.2 * avg_qty["avg_quantity"])

    jn2 = jn.merge(avg_qty, on="p_partkey")
    return jn2[jn2["l_quantity"] < jn2["avg_quantity"]]


def build_q17(lineitem_ds, part_ds):
    """Complete Q17. ``round`` and ``pd.DataFrame`` cannot take a DataOp, so both
    are recorded through ``skrub.deferred``."""
    jn2 = build_q17_prefix(lineitem_ds, part_ds)

    avg_yearly = st.deferred(round)(jn2["l_extendedprice"].sum() / 7.0, 2)
    return st.deferred(pd.DataFrame)({"avg_yearly": [avg_yearly]})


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

def test_q17_matches_reference(polars):
    """The scalar result matches under both selectors. The final deferred
    constructor returns a pandas frame in either case."""
    tables = make_q17_tables()
    expected = q17_reference(**tables)
    result = _api.evaluate(build_q17(**tables))

    assert isinstance(result, pd.DataFrame)
    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q17_prefix_runs_on_polars():
    tables = make_q17_tables()
    part = tables["part_ds"]
    filtered = part[(part["p_brand"] == "Brand#23") & (part["p_container"] == "MED BOX")]
    jn = filtered.merge(tables["lineitem_ds"], left_on="p_partkey", right_on="l_partkey")
    avg_qty = jn.groupby("p_partkey", as_index=False).agg(
        avg_quantity=pd.NamedAgg(column="l_quantity", aggfunc="mean"))
    avg_qty = avg_qty.assign(avg_quantity=0.2 * avg_qty["avg_quantity"])
    expected = jn.merge(avg_qty, on="p_partkey")
    expected = expected[expected["l_quantity"] < expected["avg_quantity"]]
    expected["l_shipdate"] = pd.to_datetime(expected["l_shipdate"])
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q17_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        result.to_pandas().sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q17_plan_folds_the_shared_join(polars):
    """Both merges fold, and the join-back reads the first join directly."""
    ops = _plan(build_q17_prefix(**make_q17_tables()))
    first, back = [o for o in ops if isinstance(o, JoinOp)]

    assert ("p_partkey", "l_partkey") == (first.left_on, first.right_on)
    assert ("p_partkey", "p_partkey") == (back.left_on, back.right_on)
    assert back.inputs[0] is first
    assert back.inputs[1] is _one(ops, PolarsFusedAssignOp if polars else AssignOp)
    if polars:
        assert isinstance(first, PolarsJoinOp)
        assert isinstance(back, PolarsJoinOp)


def test_q17_filters_inline_the_constants(polars):
    """The part filter becomes one mask with ``Const``s, and the quantity filter
    compares two columns."""
    ops = _plan(build_q17_prefix(**make_q17_tables()))
    filters = [o for o in ops if isinstance(o, MaskSelectionOp)]

    assert [BinOpExpr(operator.and_,
                      BinOpExpr(operator.eq, Col("p_brand"), Const("Brand#23")),
                      BinOpExpr(operator.eq, Col("p_container"), Const("MED BOX"))),
            BinOpExpr(operator.lt, Col("l_quantity"), Col("avg_quantity"))] \
        == [o.predicate for o in filters]
    for sel in filters:
        assert len(sel.inputs) == 1, "the filter constants should not be graph inputs"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert all(isinstance(o, PolarsMaskSelectionOp) for o in filters)


def test_q17_folds_the_average_and_its_scaling(polars):
    """The ``NamedAgg`` mean folds into one aggregate, its scaling into one
    assign that overwrites the column."""
    ops = _plan(build_q17_prefix(**make_q17_tables()))
    agg = _one(ops, AggregateOp)
    assign = _one(ops, PolarsFusedAssignOp if polars else AssignOp)

    assert (Col("p_partkey"),) == agg.grouping
    assert (("avg_quantity", AggExpr("mean", Col("l_quantity"))),) == agg.aggregations
    if polars:
        assert assign.entries == {
            "avg_quantity": BinOpExpr(operator.mul, Const(0.2), Col("avg_quantity")),
        }
        assert len(assign.inputs) == 1
        assert isinstance(agg, PolarsAggregateOp)
    else:
        assert list(assign.kwargs) == ["avg_quantity"]
        scaled = assign.inputs[assign.kwargs["avg_quantity"].k]
        assert isinstance(scaled, ExpressionMapOp) and scaled.expr.op is operator.mul
        assert len(assign.inputs) == 2
    assert assign.inputs[0] is agg


def test_q17_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    The inlined part filter and the column comparison can both use the query
    fast path. Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q17_tables()
    part = tables["part_ds"]
    expected = part[(part["p_brand"] == "Brand#23") & (part["p_container"] == "MED BOX")
                    ].reset_index(drop=True)
    part_filter = BinOpExpr(operator.and_,
                            BinOpExpr(operator.eq, Col("p_brand"), Const("Brand#23")),
                            BinOpExpr(operator.eq, Col("p_container"), Const("MED BOX")))
    quantity_filter = BinOpExpr(operator.lt, Col("l_quantity"), Col("avg_quantity"))

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q17(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        filters = {repr(o.predicate): o for o in ops if isinstance(o, MaskSelectionOp)}
        assert sorted([repr(part_filter), repr(quantity_filter)]) == sorted(filters)
        for sel in filters.values():
            assert isinstance(sel, impl)
        result = filters[repr(part_filter)].process([part])
        pd.testing.assert_frame_equal(
            expected, pd.DataFrame(result).reset_index(drop=True), check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
