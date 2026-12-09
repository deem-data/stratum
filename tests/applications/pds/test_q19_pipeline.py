"""PDS Q19 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q19.py`` in polars-benchmark. :func:`q19_reference`
is that query without the benchmark's IO wrapper. :func:`build_q19` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query totals the discounted revenue of three kinds of part. A join feeds a
ship-mode and a ship-instruction filter, and one filter over a disjunction of
three conjunctions, each mixing an equality, an ``isin`` and two ranges. The total
and its rounding are scalar steps that end in a one-row frame.
"""
import operator

import pytest
import pandas as pd
import polars as pl

import stratum as st
from stratum.frontend import _api
from stratum.optimizer._optimize import OptConfig, optimize as optimize_
from stratum.optimizer.logical._column_expr import BinOpExpr, Col, Const, IsinExpr
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.frontend._skrub_graph import get_data

SHIP_MODES = ["AIR", "AIR REG"]
INSTRUCTION = "DELIVER IN PERSON"

# One of the three conjunctions: brand, containers, quantity and size bounds.
COND1 = ("Brand#12", ["SM CASE", "SM BOX", "SM PACK", "SM PKG"], 1, 11, 5)
COND2 = ("Brand#23", ["MED BAG", "MED BOX", "MED PKG", "MED PACK"], 10, 20, 10)
COND3 = ("Brand#34", ["LG CASE", "LG BOX", "LG PACK", "LG PKG"], 20, 30, 15)


def make_q19_tables():
    """Arrow-backed lineitem and part.

    One line meets each of the three conjunctions, on its upper quantity and size
    bounds, for a revenue of 900, 2000 and 500. Every other line costs 9000 and
    fails exactly one check: another ship mode, another instruction, a quantity
    above its bound, or a part whose size or container misses the conjunction its
    brand selects.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    lineitem_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipinstruct", "l_shipmode"],
        [
            [1, 1, 93, 1, 11.0, 1000.0, 0.10, 0.02, "N", "O", "DELIVER IN PERSON", "AIR"],
            [2, 2, 28, 1, 20.0, 2000.0, 0.00, 0.06, "N", "O", "DELIVER IN PERSON", "AIR REG"],
            [3, 3, 75, 1, 30.0, 1000.0, 0.50, 0.00, "R", "F", "DELIVER IN PERSON", "AIR"],
            [4, 1, 41, 1, 5.0, 9000.0, 0.00, 0.04, "A", "F", "DELIVER IN PERSON", "MAIL"],
            [5, 1, 12, 1, 5.0, 9000.0, 0.00, 0.08, "A", "F", "NONE", "AIR"],
            [6, 1, 67, 1, 12.0, 9000.0, 0.00, 0.01, "N", "O", "DELIVER IN PERSON", "AIR"],
            [7, 4, 39, 1, 5.0, 9000.0, 0.00, 0.03, "R", "F", "DELIVER IN PERSON", "AIR"],
            [8, 5, 81, 1, 15.0, 9000.0, 0.00, 0.05, "R", "F", "DELIVER IN PERSON", "AIR"],
        ],
    )
    part_ds = table(
        ["p_partkey", "p_name", "p_mfgr", "p_brand", "p_type",
         "p_size", "p_container", "p_retailprice", "p_comment"],
        [
            [1, "Part A", "MFGR1", "Brand#12", "STANDARD TIN", 5, "SM BOX", 100.0, "First conjunction"],
            [2, "Part B", "MFGR2", "Brand#23", "SMALL TIN", 10, "MED PACK", 100.0, "Second conjunction"],
            [3, "Part C", "MFGR3", "Brand#34", "LARGE TIN", 15, "LG PKG", 100.0, "Third conjunction"],
            [4, "Part D", "MFGR1", "Brand#12", "ECONOMY TIN", 6, "SM BOX", 100.0, "Size above the bound"],
            [5, "Part E", "MFGR2", "Brand#23", "PROMO TIN", 10, "SM BOX", 100.0, "Container of another brand"],
        ],
    )
    for frame, column in [(lineitem_ds, "l_quantity"), (lineitem_ds, "l_extendedprice"),
                          (lineitem_ds, "l_discount"), (lineitem_ds, "l_tax"),
                          (part_ds, "p_retailprice")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")

    return dict(lineitem_ds=lineitem_ds, part_ds=part_ds)


def q19_reference(lineitem_ds, part_ds):
    """The upstream pandas query, with the two tables supplied by the fixture."""
    jn = part_ds.merge(lineitem_ds, left_on="p_partkey", right_on="l_partkey")

    jn = jn[jn["l_shipmode"].isin(["AIR", "AIR REG"])]
    jn = jn[jn["l_shipinstruct"] == "DELIVER IN PERSON"]

    # Complex filter conditions
    cond1 = (
        (jn["p_brand"] == "Brand#12")
        & jn["p_container"].isin(["SM CASE", "SM BOX", "SM PACK", "SM PKG"])
        & (jn["l_quantity"] >= 1)
        & (jn["l_quantity"] <= 11)
        & (jn["p_size"] >= 1)
        & (jn["p_size"] <= 5)
    )
    cond2 = (
        (jn["p_brand"] == "Brand#23")
        & jn["p_container"].isin(["MED BAG", "MED BOX", "MED PKG", "MED PACK"])
        & (jn["l_quantity"] >= 10)
        & (jn["l_quantity"] <= 20)
        & (jn["p_size"] >= 1)
        & (jn["p_size"] <= 10)
    )
    cond3 = (
        (jn["p_brand"] == "Brand#34")
        & jn["p_container"].isin(["LG CASE", "LG BOX", "LG PACK", "LG PKG"])
        & (jn["l_quantity"] >= 20)
        & (jn["l_quantity"] <= 30)
        & (jn["p_size"] >= 1)
        & (jn["p_size"] <= 15)
    )

    jn = jn[cond1 | cond2 | cond3]

    revenue = round((jn["l_extendedprice"] * (1 - jn["l_discount"])).sum(), 2)
    return pd.DataFrame({"revenue": [revenue]})


def build_q19_prefix(lineitem_ds, part_ds):
    """Q19 up to the total: the join and all three filters. The upstream query
    has no ``var``s, so its literals stay literals."""
    lineitem_ds = st.var("lineitem_ds", lineitem_ds)
    part_ds = st.var("part_ds", part_ds)

    jn = part_ds.merge(lineitem_ds, left_on="p_partkey", right_on="l_partkey")

    jn = jn[jn["l_shipmode"].isin(["AIR", "AIR REG"])]
    jn = jn[jn["l_shipinstruct"] == "DELIVER IN PERSON"]

    # Complex filter conditions
    cond1 = (
        (jn["p_brand"] == "Brand#12")
        & jn["p_container"].isin(["SM CASE", "SM BOX", "SM PACK", "SM PKG"])
        & (jn["l_quantity"] >= 1)
        & (jn["l_quantity"] <= 11)
        & (jn["p_size"] >= 1)
        & (jn["p_size"] <= 5)
    )
    cond2 = (
        (jn["p_brand"] == "Brand#23")
        & jn["p_container"].isin(["MED BAG", "MED BOX", "MED PKG", "MED PACK"])
        & (jn["l_quantity"] >= 10)
        & (jn["l_quantity"] <= 20)
        & (jn["p_size"] >= 1)
        & (jn["p_size"] <= 10)
    )
    cond3 = (
        (jn["p_brand"] == "Brand#34")
        & jn["p_container"].isin(["LG CASE", "LG BOX", "LG PACK", "LG PKG"])
        & (jn["l_quantity"] >= 20)
        & (jn["l_quantity"] <= 30)
        & (jn["p_size"] >= 1)
        & (jn["p_size"] <= 15)
    )

    return jn[cond1 | cond2 | cond3]


def build_q19(lineitem_ds, part_ds):
    """Complete Q19. ``round`` and ``pd.DataFrame`` cannot take a DataOp, so both
    are recorded through ``skrub.deferred``."""
    jn = build_q19_prefix(lineitem_ds, part_ds)

    revenue = st.deferred(round)((jn["l_extendedprice"] * (1 - jn["l_discount"])).sum(), 2)
    return st.deferred(pd.DataFrame)({"revenue": [revenue]})


def _conjunction(brand, containers, min_quantity, max_quantity, max_size):
    """The predicate one conjunction folds to, left-associated like ``&``."""
    predicate = BinOpExpr(operator.and_,
                          BinOpExpr(operator.eq, Col("p_brand"), Const(brand)),
                          IsinExpr(Col("p_container"), containers))
    for term in (BinOpExpr(operator.ge, Col("l_quantity"), Const(min_quantity)),
                 BinOpExpr(operator.le, Col("l_quantity"), Const(max_quantity)),
                 BinOpExpr(operator.ge, Col("p_size"), Const(1)),
                 BinOpExpr(operator.le, Col("p_size"), Const(max_size))):
        predicate = BinOpExpr(operator.and_, predicate, term)
    return predicate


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

def test_q19_matches_reference(polars):
    """The scalar revenue matches under both selectors. The final deferred
    constructor returns a pandas frame in either case."""
    tables = make_q19_tables()
    expected = q19_reference(**tables)
    result = _api.evaluate(build_q19(**tables))

    assert isinstance(result, pd.DataFrame)
    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q19_prefix_runs_on_polars():
    tables = make_q19_tables()
    df = tables["part_ds"].merge(tables["lineitem_ds"],
                                 left_on="p_partkey", right_on="l_partkey")
    df = df[df["l_shipmode"].isin(SHIP_MODES)]
    df = df[df["l_shipinstruct"] == INSTRUCTION]

    def conjunction(brand, containers, min_quantity, max_quantity, max_size):
        return ((df["p_brand"] == brand) & df["p_container"].isin(containers)
                & (df["l_quantity"] >= min_quantity) & (df["l_quantity"] <= max_quantity)
                & (df["p_size"] >= 1) & (df["p_size"] <= max_size))

    expected = df[conjunction(*COND1) | conjunction(*COND2) | conjunction(*COND3)]
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q19_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        result.to_pandas().sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q19_plan_folds_the_join(polars):
    """The merge in the prefix collapses to one join operator."""
    join = _one(_plan(build_q19_prefix(**make_q19_tables())), JoinOp)

    assert ("p_partkey", "l_partkey") == (join.left_on, join.right_on)
    if polars:
        assert isinstance(join, PolarsJoinOp)


def test_q19_filters_fold_the_disjunction(polars):
    """The ship mode and instruction fold to one mask each, and the three
    conjunctions to one predicate over the single frame they all read."""
    ops = _plan(build_q19_prefix(**make_q19_tables()))
    filters = [o for o in ops if isinstance(o, MaskSelectionOp)]

    assert [IsinExpr(Col("l_shipmode"), SHIP_MODES),
            BinOpExpr(operator.eq, Col("l_shipinstruct"), Const(INSTRUCTION)),
            BinOpExpr(operator.or_,
                      BinOpExpr(operator.or_, _conjunction(*COND1), _conjunction(*COND2)),
                      _conjunction(*COND3))] == [o.predicate for o in filters]
    for sel in filters:
        assert len(sel.inputs) == 1, "the filter constants should not be graph inputs"
    if polars:
        assert all(isinstance(o, PolarsMaskSelectionOp) for o in filters)


def test_q19_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    Only the instruction can use the query fast path: ``isin`` is a column method
    with no query spelling, and the disjunction contains three of them. Pandas-only,
    so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q19_tables()
    df = tables["part_ds"].merge(tables["lineitem_ds"],
                                 left_on="p_partkey", right_on="l_partkey")
    expected = df[df["l_shipinstruct"] == INSTRUCTION].reset_index(drop=True)
    instruction = BinOpExpr(operator.eq, Col("l_shipinstruct"), Const(INSTRUCTION))

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q19(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        filters = [o for o in ops if isinstance(o, MaskSelectionOp)]
        assert len(filters) == 3
        for sel in filters:
            assert isinstance(sel, impl if sel.predicate == instruction
                              else PandasIndexSelectionOp)
        sel = next(o for o in filters if o.predicate == instruction)
        pd.testing.assert_frame_equal(
            expected,
            pd.DataFrame(sel.process([df])).reset_index(drop=True),
            check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
