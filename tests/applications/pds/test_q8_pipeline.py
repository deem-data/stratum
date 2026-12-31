"""PDS Q8 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q8.py`` in polars-benchmark. :func:`q8_reference`
is that query without the benchmark's IO wrapper. :func:`build_q8` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query computes one nation's market share per year. Seven joins attach the
customer's region and the supplier's nation, filters keep one region, a
two-year window and one part type, and a grouped ``apply`` divides the nation's
volume by the total. That UDF and the ``set_axis`` naming its result are plain
calls. Everything before them has plan assertions here.
"""
import operator
from datetime import date

import pytest
import pandas as pd
import polars as pl

import stratum as st
from stratum.frontend import _api
from stratum.optimizer._optimize import OptConfig, optimize as optimize_
from stratum.optimizer.logical._column_expr import BinOpExpr, Col, Const, DtExpr
from stratum.optimizer.logical._combine_ops import AssignOp
from stratum.optimizer.logical._join_ops import JoinOp
from stratum.optimizer.logical._map_ops import DatetimeFieldOp, ExpressionMapOp
from stratum.optimizer.logical._metadata_ops import RenameOp
from stratum.optimizer.logical._ops import ValueOp
from stratum.optimizer.logical._projection_ops import ColumnProjectionOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._fused_map_execs import PolarsFusedAssignOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._metadata_execs import PolarsRenameOp
from stratum.optimizer.physical._projection_execs import PolarsColumnProjectionOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data

# The Q8 window: `var4` and `var5` in the upstream query.
START = date(1995, 1, 1)
END = date(1996, 12, 31)


def make_q8_tables():
    """Arrow-backed customer, lineitem, nation, orders, part, region and supplier.

    BRAZIL and UNITED STATES customers make up AMERICA. BRAZIL supplies a
    quarter of the 1995 volume and three fifths of the 1996 volume, the latter
    across three suppliers' lines. Orders on the window start and on its end
    qualify. Every other line fails exactly one check: a customer outside
    AMERICA, an order date before the window or after its end, or another part
    type.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    customer_ds = table(
        ["c_custkey", "c_name", "c_address", "c_nationkey", "c_phone",
         "c_acctbal", "c_mktsegment", "c_comment"],
        [
            [1, "Customer A", "Recife", 2, "12-111-111", 100.0, "BUILDING", "Brazilian customer"],
            [2, "Customer B", "Boston", 24, "34-222-222", 200.0, "MACHINERY", "American customer"],
            [3, "Customer C", "Paris", 6, "16-333-333", 300.0, "AUTOMOBILE", "French customer"],
        ],
    )
    line_item_ds = table(
        ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity",
         "l_extendedprice", "l_discount", "l_tax", "l_returnflag", "l_linestatus",
         "l_shipdate"],
        [
            [501, 1001, 101, 1, 17.0, 1000.0, 0.00, 0.02, "N", "O", date(1995, 1, 3)],
            [502, 1001, 102, 1, 36.0, 3000.0, 0.00, 0.06, "N", "O", date(1995, 6, 4)],
            [502, 1002, 101, 2, 8.0, 9000.0, 0.00, 0.00, "R", "F", date(1995, 6, 5)],
            [503, 1001, 101, 1, 28.0, 2000.0, 0.00, 0.04, "A", "F", date(1997, 1, 2)],
            [503, 1001, 103, 2, 11.0, 2500.0, 0.20, 0.08, "A", "F", date(1997, 1, 3)],
            [504, 1001, 101, 1, 4.0, 1000.0, 0.00, 0.01, "N", "O", date(1996, 3, 9)],
            [505, 1001, 101, 1, 31.0, 9000.0, 0.00, 0.03, "R", "F", date(1995, 5, 8)],
            [506, 1001, 101, 1, 6.0, 9000.0, 0.00, 0.05, "R", "F", date(1995, 1, 2)],
            [507, 1001, 102, 1, 19.0, 9000.0, 0.00, 0.07, "A", "F", date(1997, 1, 4)],
        ],
    )
    nation_ds = table(
        ["n_nationkey", "n_name", "n_regionkey", "n_comment"],
        [
            [2, "BRAZIL", 1, "Brazil"],
            [24, "UNITED STATES", 1, "United States"],
            [6, "FRANCE", 3, "France"],
        ],
    )
    orders_ds = table(
        ["o_orderkey", "o_custkey", "o_orderstatus", "o_totalprice", "o_orderdate",
         "o_orderpriority", "o_clerk", "o_shippriority", "o_comment"],
        [
            [501, 1, "F", 100.0, date(1995, 1, 1), "1-URGENT", "Clerk A", 0, "On the window start"],
            [502, 2, "F", 100.0, date(1995, 6, 1), "2-HIGH", "Clerk B", 0, "Qualifying"],
            [503, 1, "O", 100.0, date(1996, 12, 31), "3-MEDIUM", "Clerk A", 0, "On the window end"],
            [504, 2, "O", 100.0, date(1996, 3, 3), "1-URGENT", "Clerk B", 0, "Qualifying"],
            [505, 3, "F", 100.0, date(1995, 5, 5), "2-HIGH", "Clerk C", 0, "Customer outside AMERICA"],
            [506, 1, "F", 100.0, date(1994, 12, 31), "3-MEDIUM", "Clerk A", 0, "Before the window"],
            [507, 2, "O", 100.0, date(1997, 1, 1), "4-NOT SPECIFIED", "Clerk B", 0, "After the window"],
        ],
    )
    part_ds = table(
        ["p_partkey", "p_name", "p_mfgr", "p_brand", "p_type",
         "p_size", "p_container", "p_retailprice", "p_comment"],
        [
            [1001, "Part A", "MFGR1", "BRAND1", "ECONOMY ANODIZED STEEL", 15, "BOX", 100.0, "Qualifying type"],
            [1002, "Part B", "MFGR2", "BRAND2", "STANDARD POLISHED TIN", 15, "BOX", 200.0, "Wrong type"],
        ],
    )
    region_ds = table(
        ["r_regionkey", "r_name", "r_comment"],
        [
            [1, "AMERICA", "American region"],
            [3, "EUROPE", "European region"],
        ],
    )
    supplier_ds = table(
        ["s_suppkey", "s_name", "s_address", "s_nationkey",
         "s_phone", "s_acctbal", "s_comment"],
        [
            [101, "Supplier A", "Recife", 2, "12-101-101", 500.0, "Brazilian supplier"],
            [102, "Supplier B", "Denver", 24, "34-102-102", 600.0, "American supplier"],
            [103, "Supplier C", "Lyon", 6, "16-103-103", 700.0, "French supplier"],
        ],
    )
    for frame, column in [(customer_ds, "c_acctbal"), (line_item_ds, "l_quantity"),
                          (line_item_ds, "l_extendedprice"),
                          (line_item_ds, "l_discount"), (line_item_ds, "l_tax"),
                          (orders_ds, "o_totalprice"), (part_ds, "p_retailprice"),
                          (supplier_ds, "s_acctbal")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")
    for frame, column in [(line_item_ds, "l_shipdate"), (orders_ds, "o_orderdate")]:
        frame[column] = pd.array(frame[column], dtype="date32[day][pyarrow]")

    return dict(customer_ds=customer_ds, line_item_ds=line_item_ds,
                nation_ds=nation_ds, orders_ds=orders_ds, part_ds=part_ds,
                region_ds=region_ds, supplier_ds=supplier_ds)


def q8_reference(customer_ds, line_item_ds, nation_ds, orders_ds, part_ds,
                 region_ds, supplier_ds):
    """The upstream pandas query, with the seven tables supplied by the fixture."""
    var1 = "BRAZIL"
    var2 = "AMERICA"
    var3 = "ECONOMY ANODIZED STEEL"
    var4 = START
    var5 = END

    n1 = nation_ds.loc[:, ["n_nationkey", "n_regionkey"]]
    n2 = nation_ds.loc[:, ["n_nationkey", "n_name"]]

    jn1 = part_ds.merge(line_item_ds, left_on="p_partkey", right_on="l_partkey")
    jn2 = jn1.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn3 = jn2.merge(orders_ds, left_on="l_orderkey", right_on="o_orderkey")
    jn4 = jn3.merge(customer_ds, left_on="o_custkey", right_on="c_custkey")
    jn5 = jn4.merge(n1, left_on="c_nationkey", right_on="n_nationkey")
    jn6 = jn5.merge(region_ds, left_on="n_regionkey", right_on="r_regionkey")

    jn6 = jn6[(jn6["r_name"] == var2)]

    jn7 = jn6.merge(n2, left_on="s_nationkey", right_on="n_nationkey")

    jn7 = jn7[(jn7["o_orderdate"] >= var4) & (jn7["o_orderdate"] <= var5)]
    jn7 = jn7[jn7["p_type"] == var3]

    jn7["o_year"] = jn7["o_orderdate"].dt.year
    jn7["volume"] = jn7["l_extendedprice"] * (1.0 - jn7["l_discount"])
    jn7 = jn7.rename(columns={"n_name": "nation"})

    def udf(df: pd.DataFrame) -> float:
        demonimator: float = df["volume"].sum()
        df = df[df["nation"] == var1]
        numerator: float = df["volume"].sum()
        return round(numerator / demonimator, 2)

    gb = jn7.groupby("o_year", as_index=False)
    agg = gb.apply(udf, include_groups=False)
    agg.columns = ["o_year", "mkt_share"]
    return agg.sort_values("o_year")


def build_q8_prefix(customer_ds, line_item_ds, nation_ds, orders_ds, part_ds,
                    region_ds, supplier_ds):
    """Q8 up to the grouping: nation projections, joins, filters, the year and
    volume columns, and the rename.

    ``var2`` to ``var5`` stay as ``skrub.var``s so the values reach the fold as
    ``ValueOp``s rather than inline literals. They are only needed inside this
    stage, so they are not returned. Column selection uses ``[]`` indexing
    instead of pandas ``loc``, and DataOps are immutable, so the two
    ``jn7[...] = ...`` assignments become one ``.assign(...)``.
    """
    var2 = st.var("var2", "AMERICA")
    var3 = st.var("var3", "ECONOMY ANODIZED STEEL")
    var4 = st.var("var4", START)
    var5 = st.var("var5", END)
    customer_ds = st.var("customer_ds", customer_ds)
    line_item_ds = st.var("line_item_ds", line_item_ds)
    nation_ds = st.var("nation_ds", nation_ds)
    orders_ds = st.var("orders_ds", orders_ds)
    part_ds = st.var("part_ds", part_ds)
    region_ds = st.var("region_ds", region_ds)
    supplier_ds = st.var("supplier_ds", supplier_ds)

    n1 = nation_ds[["n_nationkey", "n_regionkey"]]
    n2 = nation_ds[["n_nationkey", "n_name"]]

    jn1 = part_ds.merge(line_item_ds, left_on="p_partkey", right_on="l_partkey")
    jn2 = jn1.merge(supplier_ds, left_on="l_suppkey", right_on="s_suppkey")
    jn3 = jn2.merge(orders_ds, left_on="l_orderkey", right_on="o_orderkey")
    jn4 = jn3.merge(customer_ds, left_on="o_custkey", right_on="c_custkey")
    jn5 = jn4.merge(n1, left_on="c_nationkey", right_on="n_nationkey")
    jn6 = jn5.merge(region_ds, left_on="n_regionkey", right_on="r_regionkey")

    jn6 = jn6[(jn6["r_name"] == var2)]

    jn7 = jn6.merge(n2, left_on="s_nationkey", right_on="n_nationkey")

    jn7 = jn7[(jn7["o_orderdate"] >= var4) & (jn7["o_orderdate"] <= var5)]
    jn7 = jn7[jn7["p_type"] == var3]

    jn7 = jn7.assign(
        o_year=jn7["o_orderdate"].dt.year,
        volume=jn7["l_extendedprice"] * (1.0 - jn7["l_discount"]),
    )
    return jn7.rename(columns={"n_name": "nation"})


def build_q8(customer_ds, line_item_ds, nation_ds, orders_ds, part_ds, region_ds,
             supplier_ds):
    """Complete Q8, with the upstream UDF.

    ``var1`` is only read inside the UDF, which runs on concrete frames, so it
    stays a plain value: a captured ``skrub.var`` would be compared as a DataOp.
    DataOps are immutable, so ``agg.columns = [...]`` becomes ``set_axis``.
    """
    var1 = "BRAZIL"
    jn7 = build_q8_prefix(customer_ds, line_item_ds, nation_ds, orders_ds, part_ds,
                          region_ds, supplier_ds)

    def udf(df: pd.DataFrame) -> float:
        demonimator: float = df["volume"].sum()
        df = df[df["nation"] == var1]
        numerator: float = df["volume"].sum()
        return round(numerator / demonimator, 2)

    gb = jn7.groupby("o_year", as_index=False)
    agg = gb.apply(udf, include_groups=False)
    agg = agg.set_axis(["o_year", "mkt_share"], axis=1)
    return agg.sort_values("o_year")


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

def test_q8_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q8_tables()
    expected = q8_reference(**tables)
    result = _api.evaluate(build_q8(**tables))
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q8_prefix_runs_on_polars():
    tables = make_q8_tables()
    nation = tables["nation_ds"]
    expected = (
        tables["part_ds"].merge(tables["line_item_ds"],
                                left_on="p_partkey", right_on="l_partkey")
        .merge(tables["supplier_ds"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(tables["orders_ds"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(tables["customer_ds"], left_on="o_custkey", right_on="c_custkey")
        .merge(nation[["n_nationkey", "n_regionkey"]],
               left_on="c_nationkey", right_on="n_nationkey")
        .merge(tables["region_ds"], left_on="n_regionkey", right_on="r_regionkey")
    )
    expected = expected[expected["r_name"] == "AMERICA"]
    expected = expected.merge(nation[["n_nationkey", "n_name"]],
                              left_on="s_nationkey", right_on="n_nationkey")
    expected = expected[(expected["o_orderdate"] >= START)
                        & (expected["o_orderdate"] <= END)]
    expected = expected[expected["p_type"] == "ECONOMY ANODIZED STEEL"]
    expected = expected.assign(
        o_year=expected["o_orderdate"].dt.year,
        volume=expected["l_extendedprice"] * (1.0 - expected["l_discount"]))
    expected = expected.rename(columns={"n_name": "nation"})
    for column in ["o_orderdate", "l_shipdate"]:
        expected[column] = pd.to_datetime(expected[column])
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q8_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # The last join pairs s_nationkey with n_nationkey. Both n_nationkey
    # columns survive with suffixes, including the customer key on the left.
    assert result.columns == list(expected.columns)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        result.to_pandas().sort_values(["l_orderkey", "l_linenumber"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q8_plan_folds_joins(polars):
    """Each merge in the prefix collapses to one join operator."""
    ops = _plan(build_q8_prefix(**make_q8_tables()))
    joins = [o for o in ops if isinstance(o, JoinOp)]

    assert [("p_partkey", "l_partkey"), ("l_suppkey", "s_suppkey"),
            ("l_orderkey", "o_orderkey"), ("o_custkey", "c_custkey"),
            ("c_nationkey", "n_nationkey"), ("n_regionkey", "r_regionkey"),
            ("s_nationkey", "n_nationkey")] \
        == [(o.left_on, o.right_on) for o in joins]
    if polars:
        assert all(isinstance(o, PolarsJoinOp) for o in joins)


def test_q8_folds_the_nation_projections(polars):
    """The two fixed-column projections of the nation table fold, one per
    nation join."""
    ops = _plan(build_q8_prefix(**make_q8_tables()))
    projections = [o for o in ops
                   if isinstance(o, ColumnProjectionOp) and isinstance(o.key, list)]

    assert sorted([["n_nationkey", "n_regionkey"], ["n_nationkey", "n_name"]]) \
        == sorted(o.key for o in projections)
    for op in projections:
        assert [o for o in op.outputs if isinstance(o, JoinOp)] == op.outputs
    if polars:
        assert all(isinstance(o, PolarsColumnProjectionOp) for o in projections)


def test_q8_filters_inline_the_constants(polars):
    """Region, window and part type are absorbed into the prefix predicates.

    Inspect the prefix independently of the pandas-only grouped UDF.
    """
    ops = _plan(build_q8_prefix(**make_q8_tables()))
    filters = [o for o in ops if isinstance(o, MaskSelectionOp)]

    assert [BinOpExpr(operator.eq, Col("r_name"), Const("AMERICA")),
            BinOpExpr(operator.and_,
                      BinOpExpr(operator.ge, Col("o_orderdate"), Const(START)),
                      BinOpExpr(operator.le, Col("o_orderdate"), Const(END))),
            BinOpExpr(operator.eq, Col("p_type"), Const("ECONOMY ANODIZED STEEL"))] \
        == [o.predicate for o in filters]
    for sel in filters:
        assert len(sel.inputs) == 1, "the filter constants should not be graph inputs"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert all(isinstance(o, PolarsMaskSelectionOp) for o in filters)


def test_q8_folds_year_volume_and_rename(polars):
    """Assignment reads the computed columns and precedes the nation rename."""
    ops = _plan(build_q8_prefix(**make_q8_tables()))
    assign = _one(ops, PolarsFusedAssignOp if polars else AssignOp)
    rename = _one(ops, RenameOp)

    if polars:
        assert assign.entries == {
            "o_year": DtExpr(Col("o_orderdate"), "year"),
            "volume": BinOpExpr(operator.mul, Col("l_extendedprice"),
                                BinOpExpr(operator.sub, Const(1.0), Col("l_discount"))),
        }
        assert len(assign.inputs) == 1
        assert isinstance(rename, PolarsRenameOp)
    else:
        assert list(assign.kwargs) == ["o_year", "volume"]
        year = assign.inputs[assign.kwargs["o_year"].k]
        volume = assign.inputs[assign.kwargs["volume"].k]
        assert isinstance(year, DatetimeFieldOp) and year.field == "year"
        assert year.inputs[0].key == "o_orderdate"
        assert isinstance(volume, ExpressionMapOp) and volume.expr.op is operator.mul
        assert len(assign.inputs) == 3

    assert rename.columns == {"n_name": "nation"}
    assert rename.inputs == [assign] and ops[-1] is rename


def test_q8_market_share_runs_end_to_end(polars):
    """The grouped UDF and ``set_axis`` stay plain calls. The sort after them
    still folds. Dates retain ``.dt.year`` support across the pandas fallback."""
    tables = make_q8_tables()
    ops = _plan(build_q8(**tables))
    sort = _one(ops, SortOp)

    assert (("o_year",), True) == (sort.by, sort.ascending)
    assert ops[-1] is sort
    if polars:
        assert isinstance(sort, PolarsSortOp)

    result = _api.evaluate(build_q8(**tables))
    result = result.to_pandas() if isinstance(result, pl.DataFrame) else result
    pd.testing.assert_frame_equal(q8_reference(**tables).reset_index(drop=True),
                                  result.reset_index(drop=True), check_dtype=False)


def test_q8_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    All three masks compare a column with an inlined value, so all can use the
    query fast path. Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q8_tables()
    nation = tables["nation_ds"]
    # The fully joined frame in pandas: input frame for running the selections
    # by hand. Every filtered column survives the joins, so the region filter,
    # which runs before the last join in the query, also applies here.
    df = (
        tables["part_ds"].merge(tables["line_item_ds"],
                                left_on="p_partkey", right_on="l_partkey")
        .merge(tables["supplier_ds"], left_on="l_suppkey", right_on="s_suppkey")
        .merge(tables["orders_ds"], left_on="l_orderkey", right_on="o_orderkey")
        .merge(tables["customer_ds"], left_on="o_custkey", right_on="c_custkey")
        .merge(nation[["n_nationkey", "n_regionkey"]],
               left_on="c_nationkey", right_on="n_nationkey")
        .merge(tables["region_ds"], left_on="n_regionkey", right_on="r_regionkey")
        .merge(nation[["n_nationkey", "n_name"]],
               left_on="s_nationkey", right_on="n_nationkey")
    )
    expected = df[(df["r_name"] == "AMERICA")
                  & ((df["o_orderdate"] >= START) & (df["o_orderdate"] <= END))
                  & (df["p_type"] == "ECONOMY ANODIZED STEEL")].reset_index(drop=True)

    def by_predicate(ops, predicate):
        matches = [o for o in ops
                   if isinstance(o, MaskSelectionOp) and o.predicate == predicate]
        assert len(matches) == 1, \
            f"expected exactly one selection for {predicate}, got {len(matches)}"
        return matches[0]

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q8(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        # Look each filter up by predicate, not by position in the plan, so
        # this test does not care what order the optimizer emits them in.
        # They are still applied in query order below.
        region = by_predicate(
            ops, BinOpExpr(operator.eq, Col("r_name"), Const("AMERICA")))
        window = by_predicate(
            ops, BinOpExpr(operator.and_,
                           BinOpExpr(operator.ge, Col("o_orderdate"), Const(START)),
                           BinOpExpr(operator.le, Col("o_orderdate"), Const(END))))
        part_type = by_predicate(
            ops, BinOpExpr(operator.eq, Col("p_type"),
                           Const("ECONOMY ANODIZED STEEL")))
        result = df
        for sel in (region, window, part_type):
            assert isinstance(sel, impl)
            result = sel.process([result])
        pd.testing.assert_frame_equal(
            expected, pd.DataFrame(result).reset_index(drop=True), check_dtype=False)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
