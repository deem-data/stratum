import unittest

import pandas as pd
import polars as pl
import pytest
import stratum as st
from stratum.optimizer._optimize import OptConfig
from stratum.optimizer.logical._join_ops import JoinOp, make_join_op
from stratum.optimizer.logical._ops import MethodCallOp, OperandRef
from stratum.optimizer.physical._impl_selection import get_implementation_selector
from stratum.optimizer.physical._join_execs import PandasJoinOp, PolarsJoinOp
from stratum.runtime._buffer_pool import BufferPool
from .test_dataframe_ops import (
    _inp, force_polars, optimize, plan_context, run_op)


def _evaluate(ops):
    """Execute a linearized DAG and return the last op's output."""
    pool = BufferPool()
    for op in ops:
        inputs = [pool.pin(key) for key in op.inputs]
        pool.put(op, op.process(inputs))
    return pool.pin(ops[-1])


def to_list(obj):
    if isinstance(obj, (pd.Series, pd.DataFrame)):
        return obj.tolist()
    if isinstance(obj, (pl.Series, pl.DataFrame)):
        return obj.to_list()
    return obj


def make_frame(data, polars):
    return pl.DataFrame(data) if polars else pd.DataFrame(data)


@pytest.mark.parametrize("polars", [False, True])
def test_join_op_merge_on_key(polars):
    left = make_frame({"k": [1, 2, 3], "a": [10, 20, 30]}, polars)
    right = make_frame({"k": [2, 3, 4], "b": [200, 300, 400]}, polars)
    op = JoinOp(how="inner", left_on="k", right_on="k")
    with force_polars(polars):
        result = run_op(op, left, right)

    assert [2, 3] == to_list(result["k"])
    assert [20, 30] == to_list(result["a"])
    assert [200, 300] == to_list(result["b"])


@pytest.mark.parametrize("polars", [False, True])
def test_join_op_merge_left_on_right_on_distinct(polars):
    left = make_frame({"lk": [1, 2], "a": [10, 20]}, polars)
    right = make_frame({"rk": [2, 3], "b": [200, 300]}, polars)
    op = JoinOp(how="inner", left_on="lk", right_on="rk")
    with force_polars(polars):
        result = run_op(op, left, right)

    assert [2] == to_list(result["lk"]) == to_list(result["rk"])
    assert [200] == to_list(result["b"])


@pytest.mark.parametrize("polars", [False, True])
def test_join_op_merge_on_key_with_suffixes(polars):
    left = make_frame({"k": [1, 2, 3], "a": [10, 20, 30]}, polars)
    right = make_frame({"k": [2, 3, 4], "a": [200, 300, 400]}, polars)
    op = JoinOp(how="inner", left_on="k", right_on="k",
                suffixes=("_L", "_R"))
    with force_polars(polars):
        result = run_op(op, left, right)

    assert [2, 3] == to_list(result["k"])
    assert [20, 30] == to_list(result["a_L"])
    assert [200, 300] == to_list(result["a_R"])


@pytest.mark.parametrize("polars", [False, True])
def test_outer_join(polars):
    left = make_frame({"k": [1, 2, 3], "a": [10, 20, 30]}, polars)
    right = make_frame({"k": [2, 3, 4], "a": [200, 300, 400]}, polars)

    op = JoinOp(how="outer", left_on="k", right_on="k")
    with force_polars(polars):
        result = run_op(op, left, right)

    if polars:                  # this is needed since row order after an outer-join is non deterministic
        result = result.sort("k")
    else:
        result = result.sort_values("k").reset_index(drop=True)

    assert [1, 2, 3, 4] == to_list(result["k"])

    a_x = to_list(result["a_x"])
    a_y = to_list(result["a_y"])

    assert a_x[:3] == [10, 20, 30]
    assert a_y[1:] == [200, 300, 400]

    if polars:     # polars uses None to represent missing values compared to nan in pandas case
        assert a_x[3] is None
        assert a_y[0] is None
    else:
        assert pd.isna(a_x[3])
        assert pd.isna(a_y[0])
    
@pytest.mark.parametrize("polars", [False, True])
def test_multi_column_join_key(polars):
    left = make_frame({
        "k1": [1, 1, 2],
        "k2": ["a", "b", "a"],
        "a": [10, 11, 20],
        "b": ["L1", "L2", "L3"],
    }, polars)
    right = make_frame({
        "k1": [1, 2],
        "k2": ["a", "a"],
        "a": [100, 200],
        "c": ["R1", "R2"],
    }, polars)

    op = JoinOp(how="inner", left_on=["k1", "k2"], right_on=["k1", "k2"])
    with force_polars(polars):
        result = run_op(op, left, right)

    assert ["k1", "k2", "a_x", "b", "a_y", "c"] == list(result.columns)
    assert [1, 2] == to_list(result["k1"])
    assert ["a", "a"] == to_list(result["k2"])
    assert [10, 20] == to_list(result["a_x"])
    assert [100, 200] == to_list(result["a_y"])
    assert ["L1", "L3"] == to_list(result["b"])
    assert ["R1", "R2"] == to_list(result["c"])


@pytest.mark.parametrize("polars", [False, True])
def test_wo_key_join(polars):
    left = make_frame({
        "k": [1, 2, 3],
        "a": [10, 20, 30],
    }, polars)
    right = make_frame({
        "k": [2, 3, 4],
        "b": [200, 300, 400],
    }, polars)

    op = JoinOp(how="inner")
    with force_polars(polars):
        result = run_op(op, left, right)

    assert ["k", "a", "b"] == list(result.columns)
    assert [2, 3] == to_list(result["k"])
    assert [20, 30] == to_list(result["a"])
    assert [200, 300] == to_list(result["b"])


def _sorted(frame):
    """Row order after a join is not significant. Sort every column as text."""
    frame = frame.reset_index(drop=True)
    return frame.sort_values(by=list(frame.columns), key=lambda s: s.astype(str),
                             kind="mergesort").reset_index(drop=True)


def assert_polars_merge_matches(left, right, **merge_kwargs):
    """A Polars join produces the columns and rows pandas' merge produces."""
    expected = left.merge(right, **merge_kwargs)
    op_kwargs = {name: merge_kwargs[name]
                 for name in ("how", "left_on", "right_on", "suffixes")
                 if name in merge_kwargs}
    with force_polars():
        result = run_op(JoinOp(**op_kwargs),
                        pl.from_pandas(left), pl.from_pandas(right))
    assert list(expected.columns) == list(result.columns)
    pd.testing.assert_frame_equal(_sorted(expected),
                                  _sorted(result.to_pandas()), check_dtype=False)


def test_polars_merge_key_name_as_payload_matches_pandas():
    # When a column is a join key on one side and a payload column on the other,
    # it does not collapse, both sides get suffixed (`n_key_x`, `n_key_y`).
    left = pd.DataFrame({"s_key": [1, 2], "n_key": [7, 8], "v": [10, 20]})
    right = pd.DataFrame({"n_key": [1, 2], "w": [100, 200]})
    assert_polars_merge_matches(left, right, left_on="s_key", right_on="n_key")
    assert_polars_merge_matches(right, left, left_on="n_key", right_on="s_key")


def test_polars_merge_swapped_keys_match_pandas():
    # Swapped key pairs (`a`/`b` vs `b`/`a`) do not collapse, so both sides
    # keep suffixed key columns (`a_x`, `b_x`, `a_y`, `b_y`).
    left = pd.DataFrame({"a": [1, 2], "b": [10, 20], "v": [1, 2]})
    right = pd.DataFrame({"a": [20, 30], "b": [2, 3], "w": [3, 4]})
    assert_polars_merge_matches(left, right, left_on=["a", "b"], right_on=["b", "a"])


@pytest.mark.parametrize("how", ["inner", "left", "outer"])
def test_polars_merge_mixed_keys_match_pandas(how):
    # When joining on both same-named (`id`) and differently named (`a_key`/`b_key`)
    # keys, `id` collapses to one column while `a_key` and `b_key` stay separate.
    left = pd.DataFrame({"id": [1, 1, 2, 3], "a_key": ["x", "y", "x", "x"],
                         "v": [10, 20, 30, 40]})
    right = pd.DataFrame({"id": [1, 2, 2, 4], "b_key": ["x", "x", "y", "x"],
                          "w": [100, 200, 300, 400]})
    assert_polars_merge_matches(left, right, how=how,
                                left_on=["id", "a_key"], right_on=["id", "b_key"])


def test_polars_outer_merge_fully_matched_shared_keys():
    # Outer mixed-key join where all shared keys match on both sides (no
    # right-only rows to backfill).
    left = pd.DataFrame({"id": [1, 2], "a_key": ["x", "x"], "v": [10, 20]})
    right = pd.DataFrame({"id": [1, 2], "b_key": ["x", "x"], "w": [1, 2]})
    assert_polars_merge_matches(left, right, how="outer",
                                left_on=["id", "a_key"], right_on=["id", "b_key"])


def test_polars_outer_merge_multiple_shared_keys_matches_pandas():
    # Outer join on multiple same-named keys collapses all keys and fills
    # unmatched left and right rows.
    left = pd.DataFrame({"k1": [1, 2], "k2": ["a", "b"], "v": [10, 20]})
    right = pd.DataFrame({"k1": [2, 3], "k2": ["b", "c"], "w": [200, 300]})
    assert_polars_merge_matches(left, right, how="outer",
                                left_on=["k1", "k2"], right_on=["k1", "k2"])


def test_polars_outer_merge_fills_multiple_shared_keys():
    # Outer mixed-key join fills every shared key (`k1`, `k2`) from the right on
    # right-only rows while preserving genuine nulls on left-only rows.
    left = pd.DataFrame({"k1": [None, "a", "b"], "k2": ["x", "x", "y"],
                         "a": [1, 1, 2], "v": [10, 20, 30]})
    right = pd.DataFrame({"k1": ["a", "b", "c"], "k2": ["x", "y", "z"],
                          "b": [1, 2, 3], "w": [100, 200, 300]})
    assert_polars_merge_matches(left, right, how="outer",
                                left_on=["k1", "k2", "a"], right_on=["k1", "k2", "b"])


@pytest.mark.parametrize("how", ["inner", "outer"])
def test_polars_merge_null_keys_match_pandas(how):
    # Null join keys match each other like pandas `merge()`.
    left = pd.DataFrame({"id": [1.0, None], "v": ["a", "b"]})
    right = pd.DataFrame({"id": [None, 2.0], "w": ["x", "y"]})
    assert_polars_merge_matches(left, right, how=how, left_on="id", right_on="id")


@pytest.mark.parametrize("polars", [False, True])
def test_join_op_wrong_input_count_raises(polars):
    op = JoinOp(how="inner", left_on="k", right_on="k")
    data = make_frame({"k": [1]}, polars)
    with force_polars(polars):
        with pytest.raises(ValueError, match="expects exactly 2 inputs"):
            run_op(op, data)


class TestJoinOpPandas(unittest.TestCase):
    """Pandas-only `JoinOp.process` index join coverage."""

    def test_join_index_based_with_suffixes(self):
        left = pd.DataFrame({"x": [1, 2, 3]}, index=["a", "b", "c"])
        right = pd.DataFrame({"x": [10, 20, 30]}, index=["b", "c", "d"])
        op = JoinOp(how="left", left_index=True, right_index=True,
                    suffixes=("_L", "_R"))
        result = run_op(op, left, right)
        self.assertEqual(["a", "b", "c"], result.index.tolist())
        self.assertIn("x_L", result.columns)
        self.assertIn("x_R", result.columns)

    def test_outer_join(self):
        left = pd.DataFrame({"a": [1, 2]}, index=["x", "y"])
        right = pd.DataFrame({"b": [10, 20]}, index=["y", "z"])
        op = JoinOp(how="outer", left_index=True, right_index=True)
        result = run_op(op, left, right)
        self.assertEqual({"x", "y", "z"}, set(result.index.tolist()))

    def test_polars_refuses_what_it_cannot_express(self):
        # Only inner/left/outer are known to match the pandas backend; other
        # `how` values (e.g. cross/right) are refused rather than diverging.
        cases = [
            (JoinOp(how="left", left_index=True, right_index=True), "index labels"),
            (JoinOp(how="cross"), "how='cross'"),
            (JoinOp(how="right", left_on="k", right_on="k"), "how='right'"),
            (JoinOp(how="inner", left_on=0, right_on=0), "left_on of type int"),
        ]
        for op, reason in cases:
            with self.subTest(reason=reason):
                self.assertFalse(PolarsJoinOp.supports(op, plan_context()))
                self.assertIn(reason, op._unsupported_reason)
                with force_polars(), self.assertRaises(NotImplementedError):
                    run_op(op, pl.DataFrame({"k": [1]}), pl.DataFrame({"k": [1]}))

    def test_greedy_runs_a_refused_join_on_pandas(self):
        left = pd.DataFrame({"k": [1, 2]})
        right = pd.DataFrame({"j": [3]})
        data = st.as_data_op(left).merge(st.as_data_op(right), how="cross")
        ops = optimize(data, OptConfig(selector=get_implementation_selector("greedy")))
        [join] = [o for o in ops if isinstance(o, JoinOp)]
        self.assertIsInstance(join, PandasJoinOp)
        pd.testing.assert_frame_equal(left.merge(right, how="cross"), _evaluate(ops))


class TestJoinRewrites(unittest.TestCase):
    """End-to-end: skrub DataOp expressions get rewritten to JoinOp(s)."""

    def _run_plan(self, ops):
        return _evaluate(ops)

    def test_merge_on_key_rewrites_and_executes(self):
        df1 = pd.DataFrame({"k": [1, 2, 3], "a": [10, 20, 30]})
        df2 = pd.DataFrame({"k": [2, 3, 4], "b": [200, 300, 400]})
        data = st.as_data_op(df1).merge(st.as_data_op(df2), on="k")
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))
        self.assertEqual("k", join_ops[0].left_on)
        self.assertEqual("k", join_ops[0].right_on)
        self.assertEqual("inner", join_ops[0].how)

        result = self._run_plan(ops)
        expected = df1.merge(df2, on="k")
        pd.testing.assert_frame_equal(
            result.reset_index(drop=True), expected.reset_index(drop=True))

    def test_merge_left_on_right_on_preserved(self):
        df1 = pd.DataFrame({"lk": [1, 2], "a": [10, 20]})
        df2 = pd.DataFrame({"rk": [2, 3], "b": [200, 300]})
        data = st.as_data_op(df1).merge(
            st.as_data_op(df2), left_on="lk", right_on="rk", how="outer")
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))
        self.assertEqual("lk", join_ops[0].left_on)
        self.assertEqual("rk", join_ops[0].right_on)
        self.assertEqual("outer", join_ops[0].how)

    def _assert_opaque(self, data, expected):
        """``data`` stays an opaque call that runs on pandas as recorded."""
        ops = optimize(data, OptConfig(dataframe_ops=True))
        self.assertFalse([o for o in ops if isinstance(o, JoinOp)])
        self.assertTrue([o for o in ops if isinstance(o, MethodCallOp)])
        pd.testing.assert_frame_equal(expected, self._run_plan(ops))

    def test_merge_sort_true_stays_opaque(self):
        df1 = pd.DataFrame({"k": [2, 1]})
        df2 = pd.DataFrame({"k": [1, 2]})
        data = st.as_data_op(df1).merge(
            st.as_data_op(df2), on="k", sort=True)
        self._assert_opaque(data, df1.merge(df2, on="k", sort=True))

    def test_self_merge_stays_opaque(self):
        # The right side is the left one, so the call has a single input edge.
        df = pd.DataFrame({"k": [1, 2], "a": [3, 4]})
        data = st.as_data_op(df)
        self._assert_opaque(data.merge(data, on="k"), df.merge(df, on="k"))

    def test_graph_fed_option_stays_opaque(self):
        df1 = pd.DataFrame({"k": [1, 2], "a": [3, 4]})
        df2 = pd.DataFrame({"k": [1, 2], "b": [5, 6]})
        key = st.as_data_op("K").skb.apply_func(lambda name: name.lower())
        data = st.as_data_op(df1).merge(st.as_data_op(df2), on=key)
        self._assert_opaque(data, df1.merge(df2, on="k"))

    def test_merge_on_next_to_left_on_stays_opaque(self):
        op = MethodCallOp("merge", args=(OperandRef(1),), kwargs={"on": "k", "left_on": "k"})
        op.inputs = [_inp(None), _inp(None)]
        for in_ in op.inputs:
            in_.outputs = [op]
        self.assertIsNone(make_join_op(op))

    def test_merge_sort_false_is_accepted(self):
        df1 = pd.DataFrame({"k": [1, 2], "a": [10, 20]})
        df2 = pd.DataFrame({"k": [1, 2], "b": [100, 200]})
        data = st.as_data_op(df1).merge(
            st.as_data_op(df2), on="k", sort=False)
        ops = optimize(data, OptConfig(dataframe_ops=True))
        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))

    def test_join_no_args_defaults_to_index_based_left(self):
        df1 = pd.DataFrame({"a": [1, 2]}, index=["x", "y"])
        df2 = pd.DataFrame({"b": [10, 20]}, index=["x", "y"])
        data = st.as_data_op(df1).join(st.as_data_op(df2))
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))
        self.assertEqual("left", join_ops[0].how)
        self.assertTrue(join_ops[0].left_index)
        self.assertTrue(join_ops[0].right_index)

    def test_join_with_on_uses_left_on_and_right_index(self):
        df1 = pd.DataFrame({"k": ["x", "y"], "a": [1, 2]})
        df2 = pd.DataFrame({"b": [10, 20]}, index=["x", "y"])
        data = st.as_data_op(df1).join(st.as_data_op(df2), on="k")
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))
        self.assertEqual("k", join_ops[0].left_on)
        self.assertFalse(join_ops[0].left_index)
        self.assertTrue(join_ops[0].right_index)

    def test_join_with_suffixes_rewrites_and_executes(self):
        df1 = pd.DataFrame({"x": [1, 2, 3]}, index=["a", "b", "c"])
        df2 = pd.DataFrame({"x": [10, 20, 30]}, index=["b", "c", "d"])
        data = st.as_data_op(df1).join(
            st.as_data_op(df2), lsuffix="_L", rsuffix="_R")
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))
        self.assertTrue(join_ops[0].left_index)
        self.assertTrue(join_ops[0].right_index)
        self.assertEqual(("_L", "_R"), join_ops[0].suffixes)

        result = self._run_plan(ops)
        expected = df1.join(df2, lsuffix="_L", rsuffix="_R")
        pd.testing.assert_frame_equal(result, expected)

    def test_merge_overlapping_non_key_columns_uses_pandas_default_suffixes(self):
        df1 = pd.DataFrame({"k": [1, 2], "v": [10, 20]})
        df2 = pd.DataFrame({"k": [1, 2], "v": [100, 200]})
        data = st.as_data_op(df1).merge(st.as_data_op(df2), on="k")
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))
        self.assertEqual(("_x", "_y"), join_ops[0].suffixes)

        result = self._run_plan(ops)
        expected = df1.merge(df2, on="k")
        pd.testing.assert_frame_equal(
            result.reset_index(drop=True), expected.reset_index(drop=True))
        self.assertIn("v_x", result.columns)
        self.assertIn("v_y", result.columns)

    def test_join_overlapping_columns_without_suffixes_raises(self):
        # Pandas .join() defaults both lsuffix and rsuffix to "", so overlapping
        # columns raise ValueError. JoinOp must reproduce that — not silently
        # invent suffixes like "_left"/"_right".
        df1 = pd.DataFrame({"x": [1, 2]}, index=["a", "b"])
        df2 = pd.DataFrame({"x": [10, 20]}, index=["a", "b"])
        with self.assertRaisesRegex(Exception, "columns overlap"):
            data = st.as_data_op(df1).join(st.as_data_op(df2))
            optimize(data, OptConfig(dataframe_ops=True))

    def test_join_overlapping_columns_with_suffixes_succeeds(self):
        # Sibling to the above: with suffixes provided, the same join works.
        df1 = pd.DataFrame({"x": [1, 2]}, index=["a", "b"])
        df2 = pd.DataFrame({"x": [10, 20]}, index=["a", "b"])
        data = st.as_data_op(df1).join(
            st.as_data_op(df2), lsuffix="_L", rsuffix="_R")
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(("_L", "_R"), join_ops[0].suffixes)

        result = self._run_plan(ops)
        expected = df1.join(df2, lsuffix="_L", rsuffix="_R")
        pd.testing.assert_frame_equal(result, expected)

    def test_chained_join_decomposes_into_binary_chain(self):
        df1 = pd.DataFrame({"a": [1, 2, 3]}, index=["x", "y", "z"])
        df2 = pd.DataFrame({"b": [10, 20, 30]}, index=["x", "y", "z"])
        df3 = pd.DataFrame({"c": [100, 200, 300]}, index=["x", "y", "z"])
        data = st.as_data_op(df1).join(
            [st.as_data_op(df2), st.as_data_op(df3)])
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(2, len(join_ops))
        # Both chain links are index-based.
        for j in join_ops:
            self.assertTrue(j.left_index)
            self.assertTrue(j.right_index)
        # Second JoinOp's left input is the first JoinOp.
        self.assertIs(join_ops[0], join_ops[1].inputs[0])

        result = self._run_plan(ops)
        expected = df1.join([df2, df3])
        pd.testing.assert_frame_equal(result, expected)

    def test_chained_join_with_duplicate_inputs_stays_opaque(self):
        df1 = pd.DataFrame({"a": [1, 2, 3]}, index=["x", "y", "z"])
        df2 = pd.DataFrame(index=["x", "y", "z"])

        df2_op = st.as_data_op(df2)
        self._assert_opaque(st.as_data_op(df1).join([df2_op, df2_op]), df1.join([df2, df2]))

    def test_join_with_other_kwarg(self):
        df1 = pd.DataFrame({"a": [1, 2]}, index=["x", "y"])
        df2 = pd.DataFrame({"b": [10, 20]}, index=["x", "y"])
        data = st.as_data_op(df1).join(other=st.as_data_op(df2))
        ops = optimize(data, OptConfig(dataframe_ops=True))

        join_ops = [o for o in ops if isinstance(o, JoinOp)]
        self.assertEqual(1, len(join_ops))

        result = self._run_plan(ops)
        expected = df1.join(df2)
        pd.testing.assert_frame_equal(result, expected)

    def test_merge_unsupported_arguments_stay_opaque(self):
        df1 = pd.DataFrame({"k": [1, 2]})
        df2 = pd.DataFrame({"k": [1, 2]})
        data = st.as_data_op(df1).merge(
            st.as_data_op(df2), on="k", indicator=True
        )
        self._assert_opaque(data, df1.merge(df2, on="k", indicator=True))

    def test_join_unsupported_arguments_stay_opaque(self):
        df1 = pd.DataFrame({"a": [1, 2]})
        df2 = pd.DataFrame({"b": [1, 2]})
        data = st.as_data_op(df1).join(
            st.as_data_op(df2), validate="one_to_one"
        )
        self._assert_opaque(data, df1.join(df2, validate="one_to_one"))


if __name__ == "__main__":
    unittest.main()
