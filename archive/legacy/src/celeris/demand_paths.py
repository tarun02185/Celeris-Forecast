"""Structural joint-path contract, independent of statistical validation/activation.

A common sample ID identifies one complete realization across time and series.
Passing these checks establishes completeness and coherence, not calibration.
There is deliberately no production provider or caller-supplied 'validated' flag.
"""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

KEY = ['month', 'sku_id', 'region']


def _months(values):
    if not pd.api.types.is_datetime64_ns_dtype(values.dtype):
        raise ValueError('Path months must be timezone-naive datetime64[ns]')
    if values.isna().any() or not values.eq(values.dt.to_period('M').dt.to_timestamp()).all():
        raise ValueError('Path months must be month starts without missing dates')


def _quantities(values, name):
    if (not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype)
            or not np.isfinite(values).all() or values.lt(0).any()):
        raise ValueError(f'{name} must contain finite nonnegative quantities')


@dataclass(frozen=True)
class JointDemandPaths:
    """Validated structure with private copied arrays and equal sample weights."""

    _leaves: pd.DataFrame
    _samples: tuple[str, ...]
    _values: np.ndarray

    @classmethod
    def from_frames(cls, leaves, paths):
        required = KEY + ['point', 'fallback_reason']
        if not set(required).issubset(leaves) or not set(KEY + ['sample_id', 'demand']).issubset(paths):
            raise ValueError('Missing joint-path contract columns')
        leaves, paths = leaves[required].copy(), paths[KEY + ['sample_id', 'demand']].copy()
        if leaves.empty or paths.empty:
            raise ValueError('Joint paths and forecast leaves must be nonempty')
        for frame in (leaves, paths):
            _months(frame.month)
            for column in ['sku_id', 'region']:
                if not frame[column].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
                    raise ValueError('Joint-path identities must be nonblank strings')
        if not paths.sample_id.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError('Sample IDs must be nonblank strings shared across all leaves')
        if leaves.duplicated(KEY).any() or paths.duplicated(['sample_id', *KEY]).any():
            raise ValueError('Duplicate forecast or sample leaf keys')
        _quantities(leaves.point, 'Forecast points')
        _quantities(paths.demand, 'Path demand')
        leaves = leaves.sort_values(KEY).reset_index(drop=True)
        samples = tuple(sorted(paths.sample_id.unique()))
        expected = pd.MultiIndex.from_frame(leaves[KEY])
        matrix = []
        for _, group in paths.groupby('sample_id', sort=True):
            indexed = group.set_index(KEY).demand
            if len(indexed) != len(expected) or not expected.isin(indexed.index).all():
                raise ValueError('Every sample must contain the exact complete forecast leaf population')
            matrix.append(indexed.reindex(expected).to_numpy(dtype=float))
        values = np.array(matrix)
        inactive = leaves.fallback_reason.eq('inactive_lifecycle').to_numpy()
        if (values[:, inactive] != 0).any() or leaves.loc[inactive, 'point'].ne(0).any():
            raise ValueError('Inactive lifecycle demand must be zero in every path and point')
        values.flags.writeable = False
        return cls(leaves, samples, values)

    @property
    def sample_count(self):
        return len(self._samples)

    @property
    def leaves(self):
        return self._leaves.copy()

    def totals(self, keys):
        """Sum selected leaves within each realization before any quantile."""
        if not set(KEY).issubset(keys) or keys.empty or keys.duplicated(KEY).any():
            raise ValueError('Path aggregation requires a nonempty set of unique leaf keys')
        wanted = pd.MultiIndex.from_frame(keys[KEY])
        positions = pd.MultiIndex.from_frame(self._leaves[KEY]).get_indexer(wanted)
        if (positions < 0).any():
            raise ValueError('Path aggregation has missing forecast leaves')
        try:
            totals = np.array([math.fsum(row) for row in self._values[:, positions]])
        except OverflowError as error:
            raise ValueError('Path total overflow') from error
        if not np.isfinite(totals).all():
            raise ValueError('Path total overflow')
        return totals

    def quantile(self, keys, probability=0.9):
        if isinstance(probability, bool) or not math.isfinite(probability) or not 0 < probability <= 1:
            raise ValueError('Quantile probability must be in (0, 1]')
        # Equal-weight empirical inverse CDF: the first sample value whose
        # cumulative probability reaches p. No interpolation or resampling.
        values = np.sort(self.totals(keys))
        return float(values[math.ceil(probability * len(values)) - 1])
