"""PDS Q14 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q14.py`` in polars-benchmark. :func:`q14_reference`
is that query without the benchmark's IO wrapper. :func:`build_q14` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query computes the share of one month's revenue that comes from promotional
parts. A join feeds a ``pd.Timestamp`` window, a revenue column and a second
column that keeps only the promotional revenue. The two totals and their rounded
ratio are scalar steps that end in a one-row frame.
"""
import operator
from datetime import date

import pytest
import pandas as pd
import polars as pl

import stratum as st
from stratum.frontend import _api
from stratum.optimizer._optimize import OptConfig, optimize as optimize_
from stratum.optimizer.logical._column_expr import (
    BinOpExpr, Col, Const, StrExpr, WhereExpr)
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._combine_ops import AssignOp
from stratum.optimizer.logical._map_ops import ExpressionMapOp
from stratum.optimizer.logical._ops import ValueOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.physical._fused_map_execs import PolarsFusedAssignOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.frontend._skrub_graph import get_data

# The Q14 window: `var1` and `var2` in the upstream query.
START = pd.Timestamp("1995-09-01")
END = pd.Timestamp("1995-10-01")


def make_q14_tables():
    """Arrow-backed lineitem and part.

    Four lines qualify, on the window start, inside it and just before its end.
    Two of them are promotional and carry 1200 of the 4000 revenue, so the share
    is 30.0. The promotional lines on the day before the window and on its end
    would change the share if they were counted.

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
            [1001, 1, 93, 1, 17.0, 1000.0, 0.10, 0.02, "N", "O", date(1995, 9, 1)],
            [1001, 2, 28, 2, 36.0, 2000.0, 0.05, 0.06, "N", "O", date(1995, 9, 9)],
            [1002, 3, 75, 1, 8.0, 300.0, 0.00, 0.00, "R", "F", date(1995, 9, 30)],
            [1002, 2, 41, 2, 28.0, 900.0, 0.00, 0.04, "A", "F", date(1995, 9, 15)],
            [1003, 1, 12, 1, 11.0, 9000.0, 0.00, 0.08, "A", "F", date(1995, 8, 31)],
            [1004, 3, 67, 1, 4.0, 9000.0, 0.00, 0.01, "N", "O", date(1995, 10, 1)],
        ],
    )
    part_ds = table(
        ["p_partkey", "p_name", "p_mfgr", "p_brand", "p_type",
         "p_size", "p_container", "p_retailprice", "p_comment"],
        [
            [1, "Part A", "MFGR1", "BRAND1", "PROMO BURNISHED COPPER", 15, "BOX", 100.0, "Promotional"],
            [2, "Part B", "MFGR2", "BRAND2", "STANDARD POLISHED TIN", 15, "BOX", 200.0, "Not promotional"],
            [3, "Part C", "MFGR3", "BRAND3", "PROMO PLATED BRASS", 15, "BOX", 300.0, "Promotional"],
        ],
    )
    for frame, column in [(lineitem_ds, "l_quantity"), (lineitem_ds, "l_extendedprice"),
                          (lineitem_ds, "l_discount"), (lineitem_ds, "l_tax"),
                          (part_ds, "p_retailprice")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    lineitem_ds["l_shipdate"] = lineitem_ds["l_shipdate"].astype("timestamp[us][pyarrow]")

    return dict(lineitem_ds=lineitem_ds, part_ds=part_ds)


def q14_reference(lineitem_ds, part_ds):
    """The upstream pandas query, with the two tables supplied by the fixture."""
    var1 = START
    var2 = END

    jn = lineitem_ds.merge(part_ds, left_on="l_partkey", right_on="p_partkey")
    jn = jn[(jn["l_shipdate"] >= var1) & (jn["l_shipdate"] < var2)]

    jn["revenue"] = jn["l_extendedprice"] * (1 - jn["l_discount"])
    jn["promo_revenue"] = jn["revenue"].where(
        jn["p_type"].str.startswith("PROMO"), 0
    )

    promo_revenue = round(
        100.0 * jn["promo_revenue"].sum() / jn["revenue"].sum(), 2
    )
    return pd.DataFrame({"promo_revenue": [promo_revenue]})


def build_q14_prefix(lineitem_ds, part_ds):
    """Q14 up to the totals: the join, the window and both revenue columns.

    ``var1`` and ``var2`` stay as ``skrub.var``s so the values reach the fold
    as ``ValueOp``s rather than inline literals. They are only needed inside
    this stage, so they are not returned. DataOps are immutable, so each
    ``jn[...] = ...`` assignment becomes an ``.assign(...)``.
    """
    var1 = st.var("var1", START)
    var2 = st.var("var2", END)
    lineitem_ds = st.var("lineitem_ds", lineitem_ds)
    part_ds = st.var("part_ds", part_ds)

    jn = lineitem_ds.merge(part_ds, left_on="l_partkey", right_on="p_partkey")
    jn = jn[(jn["l_shipdate"] >= var1) & (jn["l_shipdate"] < var2)]

    jn = jn.assign(revenue=jn["l_extendedprice"] * (1 - jn["l_discount"]))
    return jn.assign(promo_revenue=jn["revenue"].where(
        jn["p_type"].str.startswith("PROMO"), 0
    ))


def build_q14(lineitem_ds, part_ds):
    """Complete Q14. ``round`` and ``pd.DataFrame`` cannot take a DataOp, so both
    are recorded through ``skrub.deferred``."""
    jn = build_q14_prefix(lineitem_ds, part_ds)

    promo_revenue = st.deferred(round)(
        100.0 * jn["promo_revenue"].sum() / jn["revenue"].sum(), 2
    )
    return st.deferred(pd.DataFrame)({"promo_revenue": [promo_revenue]})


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

def test_q14_matches_reference(polars):
    """The scalar share matches under both selectors. The final deferred
    constructor returns a pandas frame in either case."""
    tables = make_q14_tables()
    expected = q14_reference(**tables)
    result = _api.evaluate(build_q14(**tables))

    assert isinstance(result, pd.DataFrame)
    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q14_prefix_runs_on_polars():
    tables = make_q14_tables()
    expected = tables["lineitem_ds"].merge(tables["part_ds"],
                                           left_on="l_partkey", right_on="p_partkey")
    expected = expected[(expected["l_shipdate"] >= START)
                        & (expected["l_shipdate"] < END)]
    expected = expected.assign(
        revenue=expected["l_extendedprice"] * (1 - expected["l_discount"]))
    expected = expected.assign(promo_revenue=expected["revenue"].where(
        expected["p_type"].str.startswith("PROMO"), 0))
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q14_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        result.to_pandas().sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q14_plan_folds_the_join(polars):
    """The merge in the prefix collapses to one join operator."""
    join = _one(_plan(build_q14_prefix(**make_q14_tables())), JoinOp)

    assert ("l_partkey", "p_partkey") == (join.left_on, join.right_on)
    if polars:
        assert isinstance(join, PolarsJoinOp)


def test_q14_filter_inlines_the_window(polars):
    """The window becomes one combined mask with its bounds as ``Const``s."""
    ops = _plan(build_q14_prefix(**make_q14_tables()))
    sel = _one(ops, MaskSelectionOp)

    assert BinOpExpr(operator.and_,
                     BinOpExpr(operator.ge, Col("l_shipdate"), Const(START)),
                     BinOpExpr(operator.lt, Col("l_shipdate"), Const(END))) == sel.predicate
    assert len(sel.inputs) == 1, "the bounds should not be graph inputs"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert isinstance(sel, PolarsMaskSelectionOp)


def test_q14_folds_both_revenue_columns(polars):
    """Revenue folds to one assign, and the promotional column to a second one
    that reads it."""
    revenue, promo = [
        o for o in _plan(build_q14_prefix(**make_q14_tables()))
        if isinstance(o, PolarsFusedAssignOp if polars else AssignOp)]

    if polars:
        assert revenue.entries == {
            "revenue": BinOpExpr(operator.mul, Col("l_extendedprice"),
                                 BinOpExpr(operator.sub, Const(1), Col("l_discount"))),
        }
        assert promo.entries == {
            "promo_revenue": WhereExpr(
                Col("revenue"),
                StrExpr(Col("p_type"), "startswith", {"pat": "PROMO"}),
                0,
            ),
        }
        assert len(revenue.inputs) == 1 and len(promo.inputs) == 1
    else:
        assert list(revenue.kwargs) == ["revenue"]
        assert list(promo.kwargs) == ["promo_revenue"]
        rev_expr = revenue.inputs[revenue.kwargs["revenue"].k]
        promo_expr = promo.inputs[promo.kwargs["promo_revenue"].k]
        assert isinstance(rev_expr, ExpressionMapOp) and rev_expr.expr.op is operator.mul
        assert isinstance(promo_expr, ExpressionMapOp)
        assert len(revenue.inputs) == 2 and len(promo.inputs) == 2
    assert promo.inputs[0] is revenue


def test_q14_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    The window bounds are inlined, so the mask can use the query fast path.
    Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q14_tables()
    df = tables["lineitem_ds"].merge(tables["part_ds"],
                                     left_on="l_partkey", right_on="p_partkey")
    expected = df[(df["l_shipdate"] >= START) & (df["l_shipdate"] < END)
                  ].reset_index(drop=True)

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q14(**tables)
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
