"""Physical implementations of joins (pandas merge and Polars join).

Implementations subclass ``JoinOp`` or ``FilteringJoinOp`` and ``PhysicalOp``.
Selection changes the node's class in place, preserving its identity and
``isinstance`` checks against the logical class.
"""
from __future__ import annotations

import pandas as pd
import polars as pl

from stratum.optimizer.logical._join_ops import FilteringJoinOp, JoinOp
from stratum.optimizer.logical._schema import as_column_list
from stratum.optimizer.physical._physical_ops import PhysicalOp
from stratum.optimizer.physical._registry import physical_impl

@physical_impl(of=JoinOp, backend="pandas")
class PandasJoinOp(JoinOp, PhysicalOp):

    def process(self, inputs: list):
        if len(inputs) != 2:
            raise ValueError(f"JoinOp expects exactly 2 inputs (left and right dataframes), got {len(inputs)}.")
        left_df, right_df = inputs
        return left_df.merge(
            right_df,
            left_on=self.left_on,
            right_on=self.right_on,
            how=self.how,
            suffixes=self.suffixes,
            left_index=self.left_index,
            right_index=self.right_index,
        )

@physical_impl(of=JoinOp, backend="polars")
class PolarsJoinOp(JoinOp, PhysicalOp):
    #: The `how` values whose polars join matches pandas' merge.
    _HOW = ("inner", "left", "outer")

    @classmethod
    def supports(cls, op: JoinOp, ctx) -> bool:
        if op.left_index or op.right_index:
            op._unsupported_reason = "joins on index labels"
        elif op.how not in cls._HOW:
            op._unsupported_reason = f"how={op.how!r}"
        elif ((op.left_on is not None or op.right_on is not None)
              and not isinstance(op.left_on, (str, list, tuple))):
            op._unsupported_reason = f"left_on of type {type(op.left_on).__name__}"
        else:
            return True
        return False

    def process(self, inputs: list):
        if len(inputs) != 2:
            raise ValueError(f"JoinOp expects exactly 2 inputs (left and right dataframes), got {len(inputs)}.")
        left_df, right_df = inputs
        left_columns = set(left_df.columns)
        right_columns = set(right_df.columns)
        left_keys, right_keys = self._join_keys(left_columns, right_columns)
        key_pairs = list(zip(left_keys, right_keys, strict=True))
        # Only same-named keys paired at the same position collapse in pandas.
        shared_keys = {left for left, right in key_pairs if left == right}
        # Every overlapping column outside shared_keys gets suffixed.
        mixed_column_names = (left_columns & right_columns) - shared_keys
        if mixed_column_names:
            left_names, right_names = self._correct_schema(mixed_column_names)
            left_df = left_df.rename(left_names)
            right_df = right_df.rename(right_names)
            key_pairs = [(left_names.get(left, left), right_names.get(right, right))
                         for left, right in key_pairs]

        # Polars only coalesces all key pairs or none. When any pair differs in
        # name, disable native coalescing so differently named
        # keys stay separate, and repair shared_keys in _coalesce_like_pandas.
        coalesce = len(shared_keys) == len(key_pairs)
        # Polars needs a temporary suffix for right-side shared keys when native
        # coalesce is off or on multi-key full joins, use "" otherwise so any
        # unexpected clash fails with DuplicateError instead of silent suffixing.
        needs_suffix = bool(shared_keys) and (not coalesce or self.how == "outer")
        suffix = "intermediate_right_suffix" if needs_suffix else ""

        result = left_df.join(
            right_df,
            how="full" if self.how == "outer" else self.how,
            left_on=[left for left, _ in key_pairs],
            right_on=[right for _, right in key_pairs],
            suffix=suffix,
            coalesce=coalesce,
            nulls_equal=True,
        )
        if not coalesce and shared_keys:
            result = self._coalesce_like_pandas(result, shared_keys, suffix)
        return result

    def _join_keys(self, left_columns, right_columns):
        if self.left_on is None and self.right_on is None:
            keys = left_columns & right_columns
            return keys, keys
        return as_column_list(self.left_on), as_column_list(self.right_on)

    def _correct_schema(self, mixed_column_names):
        """Suffix mixed names, including a key name used as payload on the other side."""
        left_suffix, right_suffix = self.suffixes
        return ({name: name + left_suffix for name in mixed_column_names},
                {name: name + right_suffix for name in mixed_column_names})

    def _coalesce_like_pandas(self, result, shared_keys, suffix):
        # In an outer join, shared keys also need their values on right-only
        # rows, which are exactly the rows whose left key is null. Checking
        # each key's null count is a cheap bitmap count, so only coalesce
        # the keys that actually have missing values. A key with none is
        # already correct and its suffixed copy is simply dropped.
        if self.how == "outer":
            fill_keys = [key for key in shared_keys if result[key].null_count()]
            if fill_keys:
                result = result.with_columns(
                    pl.coalesce(key, key + suffix).alias(key) for key in fill_keys)
        return result.drop(key + suffix for key in shared_keys)


# --- FilteringJoinOp (semi / anti) --------------------------------------------
#
# Single-key joins admit both implementations. Composite keys require merge;
# de-duplicating the build keys preserves the multiplicity of each left row.


class FilteringJoinExec(FilteringJoinOp, PhysicalOp):
    """Physical base for the semi and anti joins."""

    @property
    def _keep_matches(self) -> bool:
        return not self.anti

@physical_impl(of=FilteringJoinOp, backend="pandas")
class PandasIsInSemiJoinOp(FilteringJoinExec):
    """Single-key filtering join through ``Series.isin``."""

    @classmethod
    def supports(cls, op: FilteringJoinOp, ctx) -> bool:
        single_left = (isinstance(op.left_on, str)
                       or isinstance(op.left_on, (list, tuple)) and len(op.left_on) == 1)
        single_right = (op.right_on is None or isinstance(op.right_on, str)
                        or isinstance(op.right_on, (list, tuple)) and len(op.right_on) == 1)
        return single_left and single_right

    def process(self, inputs: list):
        left, build = inputs
        if self.right_on is not None:
            key = self.right_on if isinstance(self.right_on, str) else self.right_on[0]
            build = build[key]
        key = self.left_on if isinstance(self.left_on, str) else self.left_on[0]
        mask = left[key].isin(build)
        return left[mask if self._keep_matches else ~mask]

@physical_impl(of=FilteringJoinOp, backend="pandas")
class PandasMergeSemiJoinOp(FilteringJoinExec):
    """Filtering join through a merge on de-duplicated keys, at any arity."""

    @classmethod
    def supports(cls, op: FilteringJoinOp, ctx) -> bool:
        left_keys = [op.left_on] if isinstance(op.left_on, str) else op.left_on
        right_keys = [op.right_on] if isinstance(op.right_on, str) else op.right_on
        return (bool(left_keys)
                and (right_keys is None and len(left_keys) == 1
                     or right_keys is not None and len(left_keys) == len(right_keys)))

    def process(self, inputs: list):
        left, build = inputs
        left_keys = [self.left_on] if isinstance(self.left_on, str) else list(self.left_on)
        right_keys = ([self.right_on] if isinstance(self.right_on, str)
                      else self.right_on)
        # Only keys enter the temporary merge, so user payload names (including
        # _merge) cannot collide with the indicator. Keep the original index.
        probe = left[left_keys].copy()
        keys = (pd.DataFrame({0: build.array if isinstance(build, (pd.Series, pd.Index))
                             else pd.Series(list(build), dtype=object)}) if right_keys is None
                else build[list(right_keys)].copy())
        probe.columns = keys.columns = list(range(len(left_keys)))
        # For a single key, handle missing sentinels with isin separately.
        # Otherwise distinct None/NaN/NA build values can multiply merge rows.
        merge_keys = keys.loc[keys[0].notna()] if len(left_keys) == 1 else keys
        merged = probe.merge(merge_keys.drop_duplicates(), how="left", sort=False,
                             on=list(probe.columns), indicator=True)
        matched = merged["_merge"].to_numpy() == "both"
        if len(left_keys) == 1:
            # pandas merge equates all missing sentinels, whereas isin on an
            # object Series distinguishes None, NaN and pd.NA.
            missing = probe[0].isna().to_numpy()
            matched[missing] = probe.loc[missing, 0].isin(keys[0]).to_numpy()
        return left[matched if self._keep_matches else ~matched]


@physical_impl(of=FilteringJoinOp, backend="polars")
class PolarsFilteringJoinOp(FilteringJoinExec):
    """polars runs semi/anti natively, whatever the key arity."""

    _BUILD_KEY = "_stratum_semi_key"

    @classmethod
    def supports(cls, op: FilteringJoinOp, ctx) -> bool:
        return op.left_on is not None

    def process(self, inputs: list):
        left, build = inputs
        left_on = [self.left_on] if isinstance(self.left_on, str) else list(self.left_on)
        if self.right_on is None:
            # A bare sequence of key values; polars joins relations, so give it
            # a one-column relation to join against.
            build = pl.DataFrame({self._BUILD_KEY: build})
            right_on = [self._BUILD_KEY]
        else:
            right_on = ([self.right_on] if isinstance(self.right_on, str)
                        else list(self.right_on))
        return left.join(build, left_on=left_on, right_on=right_on,
                         how="anti" if self.anti else "semi",
                         nulls_equal=True, maintain_order="left")
