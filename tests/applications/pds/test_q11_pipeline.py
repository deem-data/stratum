"""PDS Q11 run through Stratum, checked against the query it was ported from.

The source is ``queries/pandas/q11.py`` in polars-benchmark. :func:`q11_reference`
is that query without the benchmark's IO wrapper. :func:`build_q11` is the same
thing as a skrub DAG. Both run on the same fixtures and must agree.

The query finds the parts that make up a significant share of one nation's
stock value. Two joins and a nation filter feed a value column. Its total,
scaled by a fraction, becomes a scalar threshold that filters the per-part
sums before the final sort. The total is a scalar step outside the frame
operators: it reaches the post-aggregation filter as a graph input, and the
scaling folds into that filter's predicate.
"""
import operator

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
from stratum.optimizer.logical._ops import OperandRef, ValueOp
from stratum.optimizer.logical._selection_ops import MaskSelectionOp
from stratum.optimizer.logical._sort_ops import SortOp
from stratum.optimizer.physical._aggregation_execs import PolarsAggregateOp
from stratum.optimizer.physical._conversion import ConversionOp
from stratum.optimizer.physical._fused_map_execs import PolarsFusedAssignOp
from stratum.optimizer.physical._join_execs import PolarsJoinOp
from stratum.optimizer.physical._selection_execs import PolarsMaskSelectionOp
from stratum.optimizer.physical._sort_execs import PolarsSortOp
from stratum.frontend._skrub_graph import get_data

# `settings.scale_factor` in the upstream query, at the benchmark's default.
SCALE_FACTOR = 1.0


def make_q11_tables():
    """Arrow-backed nation, partsupp and supplier.

    The German stock is worth exactly 1,000,000, so the threshold is 100. Part
    1001 sums two suppliers' stock. Part 1003 clears the threshold, part 1004
    sits on it, and part 1006 falls below it. Part 1005 is stocked only
    outside GERMANY, so the nation filter drops it and its value stays out of
    the total.
    """
    def table(columns, rows):
        return pd.DataFrame(rows, columns=columns).convert_dtypes(dtype_backend="pyarrow")

    nation_ds = table(
        ["n_nationkey", "n_name", "n_regionkey", "n_comment"],
        [
            [7, "GERMANY", 3, "Germany"],
            [6, "FRANCE", 3, "France"],
        ],
    )
    part_supp_ds = table(
        ["ps_partkey", "ps_suppkey", "ps_availqty", "ps_supplycost", "ps_comment"],
        [
            [1001, 101, 50000, 10.0, "German stock"],
            [1001, 102, 100000, 2.0, "German stock"],
            [1002, 101, 9990, 30.0, "German stock"],
            [1003, 102, 15, 10.0, "Just above the threshold"],
            [1004, 101, 10, 10.0, "On the threshold"],
            [1006, 101, 5, 10.0, "Below the threshold"],
            [1005, 103, 90000, 50.0, "French stock"],
        ],
    )
    supplier_ds = table(
        ["s_suppkey", "s_name", "s_address", "s_nationkey",
         "s_phone", "s_acctbal", "s_comment"],
        [
            [101, "Supplier A", "Berlin", 7, "17-101-101", 500.0, "German supplier"],
            [102, "Supplier B", "Munich", 7, "17-102-102", 600.0, "German supplier"],
            [103, "Supplier C", "Lyon", 6, "16-103-103", 700.0, "French supplier"],
        ],
    )
    for frame, column in [(part_supp_ds, "ps_supplycost"), (supplier_ds, "s_acctbal")]:
        frame[column] = pd.array(frame[column], dtype="double[pyarrow]")

    return dict(nation_ds=nation_ds, part_supp_ds=part_supp_ds,
                supplier_ds=supplier_ds)


def q11_reference(nation_ds, part_supp_ds, supplier_ds):
    """The upstream pandas query, with the three tables supplied by the fixture."""
    var1 = "GERMANY"
    var2 = 0.0001 / SCALE_FACTOR

    jn1 = part_supp_ds.merge(
        supplier_ds, left_on="ps_suppkey", right_on="s_suppkey"
    )
    jn2 = jn1.merge(nation_ds, left_on="s_nationkey", right_on="n_nationkey")
    jn2 = jn2[jn2["n_name"] == var1]

    jn2["value"] = jn2["ps_supplycost"] * jn2["ps_availqty"]

    threshold = jn2["value"].sum() * var2

    gb = jn2.groupby("ps_partkey", as_index=False)
    agg = gb.agg(value=pd.NamedAgg(column="value", aggfunc="sum"))

    result = agg[agg["value"] > threshold]
    return result.sort_values("value", ascending=False)


def build_q11_prefix(nation_ds, part_supp_ds, supplier_ds):
    """Q11 up to the aggregation: joins, the nation filter and the value column.

    ``var1`` stays a ``skrub.var`` so the nation reaches the fold as a
    ``ValueOp`` rather than an inline literal. DataOps are immutable, so the
    ``jn2[...] = ...`` assignment becomes one ``.assign(...)``.
    """
    var1 = st.var("var1", "GERMANY")
    nation_ds = st.var("nation_ds", nation_ds)
    part_supp_ds = st.var("part_supp_ds", part_supp_ds)
    supplier_ds = st.var("supplier_ds", supplier_ds)

    jn1 = part_supp_ds.merge(
        supplier_ds, left_on="ps_suppkey", right_on="s_suppkey"
    )
    jn2 = jn1.merge(nation_ds, left_on="s_nationkey", right_on="n_nationkey")
    jn2 = jn2[jn2["n_name"] == var1]

    return jn2.assign(value=jn2["ps_supplycost"] * jn2["ps_availqty"])


def build_q11(nation_ds, part_supp_ds, supplier_ds):
    """Complete Q11. ``var2`` stays a ``skrub.var`` too, scaling the total."""
    var2 = st.var("var2", 0.0001 / SCALE_FACTOR)
    jn2 = build_q11_prefix(nation_ds, part_supp_ds, supplier_ds)

    threshold = jn2["value"].sum() * var2

    gb = jn2.groupby("ps_partkey", as_index=False)
    agg = gb.agg(value=pd.NamedAgg(column="value", aggfunc="sum"))

    result = agg[agg["value"] > threshold]
    return result.sort_values("value", ascending=False)


def _plan(dag):
    """The plan ``evaluate`` would run. Without ``env`` the vars stay ``VariableOp``s,
    the frame is never recognised as a source, and nothing folds."""
    return optimize_(dag, OptConfig(dataframe_ops=True), env=get_data(dag))[0]


def _one(ops, cls):
    matches = [o for o in ops if isinstance(o, cls)]
    names = ", ".join(candidate.__name__ for candidate in cls) \
        if isinstance(cls, tuple) else cls.__name__
    assert len(matches) == 1, f"expected exactly one {names}, got {len(matches)}"
    return matches[0]


@pytest.fixture(params=[False, True], ids=["pandas", "polars"])
def polars(request):
    with st.config(implementation_selector="greedy" if request.param else "default"):
        yield request.param


# --- parity ----------------------------------------------------------------

def test_q11_matches_reference(polars):
    """The skrubified query returns what the upstream query returns."""
    tables = make_q11_tables()
    expected = q11_reference(**tables)
    result = _api.evaluate(build_q11(**tables))
    if polars:
        assert isinstance(result, pl.DataFrame)
        result = result.to_pandas()

    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True),
        result.reset_index(drop=True),
        check_dtype=False,  # compare values across Arrow-backed input and runtime output
    )


def test_q11_prefix_runs_on_polars():
    tables = make_q11_tables()
    expected = (
        tables["part_supp_ds"].merge(tables["supplier_ds"],
                                     left_on="ps_suppkey", right_on="s_suppkey")
        .merge(tables["nation_ds"], left_on="s_nationkey", right_on="n_nationkey")
    )
    expected = expected[expected["n_name"] == "GERMANY"]
    expected = expected.assign(
        value=expected["ps_supplycost"] * expected["ps_availqty"])
    with st.config(implementation_selector="greedy"):
        result = _api.evaluate(build_q11_prefix(**tables))
    assert isinstance(result, pl.DataFrame)
    # Polars joins may reorder rows. This comparison checks contents, not pandas row order.
    pd.testing.assert_frame_equal(
        expected.sort_values(["ps_partkey", "ps_suppkey"]).reset_index(drop=True),
        result.to_pandas().sort_values(["ps_partkey", "ps_suppkey"]).reset_index(drop=True),
        check_dtype=False)


# --- the folded plan ------------------------------------------------------

def test_q11_plan_folds_joins(polars):
    """Each merge in the prefix collapses to one join operator."""
    ops = _plan(build_q11_prefix(**make_q11_tables()))
    joins = [o for o in ops if isinstance(o, JoinOp)]

    assert [("ps_suppkey", "s_suppkey"), ("s_nationkey", "n_nationkey")] \
        == [(o.left_on, o.right_on) for o in joins]
    if polars:
        assert all(isinstance(o, PolarsJoinOp) for o in joins)


def test_q11_folds_the_nation_filter_and_value(polars):
    """The nation becomes a ``Const``, and the value column collapses to one
    assign over plain columns."""
    ops = _plan(build_q11_prefix(**make_q11_tables()))
    sel = _one(ops, MaskSelectionOp)
    assign = _one(ops, PolarsFusedAssignOp if polars else AssignOp)

    assert BinOpExpr(operator.eq, Col("n_name"), Const("GERMANY")) == sel.predicate
    assert len(sel.inputs) == 1, "the nation should not be a graph input"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    if polars:
        assert assign.entries == {
            "value": BinOpExpr(operator.mul, Col("ps_supplycost"), Col("ps_availqty")),
        }
        assert len(assign.inputs) == 1
        assert isinstance(sel, PolarsMaskSelectionOp)
    else:
        assert list(assign.kwargs) == ["value"]
        value = assign.inputs[assign.kwargs["value"].k]
        assert isinstance(value, ExpressionMapOp) and value.expr.op is operator.mul
        assert len(assign.inputs) == 2
    assert assign.inputs[0] is sel


def test_q11_folds_the_named_aggregation(polars):
    """The ``NamedAgg`` value sum and scalar total each fold into one
    ``AggregateOp`` over the same value frame, and the query runs end to end."""
    tables = make_q11_tables()
    ops = _plan(build_q11(**tables))
    aggs = [o for o in ops if isinstance(o, AggregateOp)]
    agg = _one([o for o in aggs if o.grouped], AggregateOp)
    total = _one([o for o in aggs if not o.grouped], AggregateOp)

    assert (Col("ps_partkey"),) == agg.grouping
    assert (("value", AggExpr("sum", Col("value"))),) == agg.aggregations
    assert () == total.grouping
    assert ((None, AggExpr("sum", AllCols())),) == total.aggregations
    # On the Polars plan a conversion may sit between the assign and the
    # aggregate. Either way the aggregate reads the assigned value frame.
    producer = agg.inputs[0]
    if isinstance(producer, ConversionOp):
        producer = producer.inputs[0]
    assert producer is _one(ops, (AssignOp, PolarsFusedAssignOp))
    if polars:
        assert isinstance(agg, PolarsAggregateOp)

    result = _api.evaluate(build_q11(**tables))
    result = result.to_pandas() if isinstance(result, pl.DataFrame) else result
    pd.testing.assert_frame_equal(q11_reference(**tables).reset_index(drop=True),
                                  result.reset_index(drop=True), check_dtype=False)


def test_q11_threshold_filter_reads_the_total(polars):
    """The post-aggregation filter folds the scaling by ``var2`` into its
    predicate, with the scalar total as its one extra input. The descending
    sort after it closes the plan."""
    ops = _plan(build_q11(**make_q11_tables()))
    agg = _one([o for o in ops if isinstance(o, AggregateOp) and o.grouped],
               AggregateOp)
    total = _one([o for o in ops if isinstance(o, AggregateOp) and not o.grouped],
                 AggregateOp)
    threshold = [o for o in ops if isinstance(o, MaskSelectionOp)
                 and o.inputs[0] is agg]
    sort = _one(ops, SortOp)

    assert len(threshold) == 1
    sel = threshold[0]
    assert BinOpExpr(operator.gt, Col("value"),
                     BinOpExpr(operator.mul, OperandLeaf(OperandRef(1)),
                               Const(0.0001 / SCALE_FACTOR))) == sel.predicate
    assert len(sel.inputs) == 2, "the filter should read the aggregate and the total"
    assert sel.inputs[1] is total, "the threshold scalar should come from the ungrouped sum"
    assert [] == [o for o in ops if isinstance(o, ValueOp)]
    assert (("value",), False) == (sort.by, sort.ascending)
    assert sort.inputs[0] is sel and ops[-1] is sort
    if polars:
        assert isinstance(sel, PolarsMaskSelectionOp)
        assert isinstance(sort, PolarsSortOp)


def test_q11_filter_binds_query_impl_under_flag():
    """``pandas_query`` picks the impl at plan time. Both filter correctly.

    Only the nation can use the query fast path: its value is inlined, while
    the total under the threshold stays an ``OperandLeaf``, which makes
    ``to_pandas_query`` return ``None``. Pandas-only, so no fixture.
    """
    from stratum.optimizer.physical._selection_execs import (
        PandasIndexSelectionOp, PandasQuerySelectionOp)

    tables = make_q11_tables()
    df = (
        tables["part_supp_ds"].merge(tables["supplier_ds"],
                                     left_on="ps_suppkey", right_on="s_suppkey")
        .merge(tables["nation_ds"], left_on="s_nationkey", right_on="n_nationkey")
    )
    expected_nation = df[df["n_name"] == "GERMANY"].reset_index(drop=True)
    per_part = pd.DataFrame({"ps_partkey": [1001, 1002, 1003, 1004, 1006],
                             "value": [700000.0, 299700.0, 150.0, 100.0, 50.0]})
    expected_threshold = per_part[per_part["value"] > 100.0].reset_index(drop=True)

    for flag, impl in [(False, PandasIndexSelectionOp), (True, PandasQuerySelectionOp)]:
        dag = build_q11(**tables)
        ops = optimize_(dag, OptConfig(dataframe_ops=True, pandas_query=flag),
                        env=get_data(dag))[0]
        nation = [o for o in ops if isinstance(o, MaskSelectionOp)
                  and o.predicate == BinOpExpr(operator.eq, Col("n_name"),
                                               Const("GERMANY"))]
        threshold = [o for o in ops if isinstance(o, MaskSelectionOp)
                     and o.predicate == BinOpExpr(
                         operator.gt, Col("value"),
                         BinOpExpr(operator.mul, OperandLeaf(OperandRef(1)),
                                   Const(0.0001 / SCALE_FACTOR)))]
        assert len(nation) == 1 and len(threshold) == 1
        assert isinstance(nation[0], impl)
        assert isinstance(threshold[0], PandasIndexSelectionOp)
        pd.testing.assert_frame_equal(
            expected_nation,
            pd.DataFrame(nation[0].process([df])).reset_index(drop=True),
            check_dtype=False)
        # The threshold takes the total as a second input, which the runtime
        # resolves from the scalar ops. Pass it directly here.
        pd.testing.assert_frame_equal(
            expected_threshold,
            pd.DataFrame(threshold[0].process([per_part, 1_000_000.0])
                         ).reset_index(drop=True), check_dtype=False)


def test_q11_total_reaches_the_filter_unconverted():
    """The threshold has no direct ConversionOp on its scalar input edge."""
    with st.config(implementation_selector="greedy"):
        ops = _plan(build_q11(**make_q11_tables()))
    agg = _one([o for o in ops if isinstance(o, AggregateOp) and o.grouped],
               AggregateOp)
    threshold = [o for o in ops if isinstance(o, MaskSelectionOp) and o.inputs[0] is agg]

    assert len(threshold) == 1
    assert not isinstance(threshold[0].inputs[1], ConversionOp)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
