"""Descriptive, development-only macro associations. No fitting or lag selection."""
import numpy as np
import pandas as pd

from .backtest import DEVELOPMENT_END

COLUMNS = ["cohort_type", "cohort", "indicator", "lag", "window", "window_start", "window_end",
           "pairs", "minimum_matched_series", "correlation", "supported", "sign_agreement"]
MACRO_POLICY = {
    "lags": [1, 2, 3, 6],
    "minimum_pairs": 12,
    "demand": "Log change of matched-series shipment totals against the same month one year earlier; both observations must be known and nonnegative.",
    "macro": "Exact-calendar year-over-year differences of observed-quality macro values. No interpolation or hold-last. Lag >= 1 assumes a one-month release delay.",
    "windows": "Fixed chronological halves of the selected history, before missing pairs are removed. Each lag and indicator is reported; no best-lag search.",
    "interpretation": "Pearson association and cross-window sign agreement are descriptive, not causal, predictive validation or an EV transition model. Missing publication/revision vintages prevent a production as-of claim.",
}


def macro_associations(series, master, macro):
    """Compare actual macro prefixes with demand; never autocorrelate demand as a proxy."""
    observed = series.loc[series.month.le(DEVELOPMENT_END) & series.observation_state.eq("observed")
                          & series.units.notna() & series.units.ge(0)].copy()
    if observed.empty or macro.empty:
        return pd.DataFrame(columns=COLUMNS)
    observed = observed.merge(master[["sku_id", "application"]], on="sku_id", how="left", validate="many_to_one")
    start, end = series.month.min(), min(series.month.max(), DEVELOPMENT_END)
    calendar = pd.date_range(start, end, freq="MS")
    midpoint = calendar[len(calendar) // 2]
    measured = macro.loc[pd.to_datetime(macro.month).le(DEVELOPMENT_END) & macro.quality_state.eq("observed")].copy()
    measured["month"] = pd.to_datetime(measured.month)
    # Ambiguous duplicate keys are unknown even if a caller labels them observed.
    measured = measured.loc[~measured.duplicated(["indicator", "month"], keep=False)]
    signals = {}
    for indicator, group in measured.groupby("indicator", sort=True):
        values = group.set_index("month").clean_value.astype(float).replace([np.inf, -np.inf], np.nan)
        signal_calendar = pd.date_range(min(start - pd.DateOffset(months=18), values.index.min()), end, freq="MS")
        signals[indicator] = values.reindex(signal_calendar).diff(12)
    rows = []
    for dimension in ("family", "application"):
        for cohort, group in observed.groupby(dimension, sort=True):
            keys = ["sku_id", "region", "month"]
            prior = group[keys + ["units"]].copy()
            prior["month"] += pd.DateOffset(years=1)
            pairs = group.merge(prior, on=keys, suffixes=("", "_prior"), validate="one_to_one")
            totals = pairs.groupby("month").agg(current=("units", "sum"), previous=("units_prior", "sum"), matched=("sku_id", "size"))
            demand = (np.log1p(totals.current) - np.log1p(totals.previous)).reindex(calendar)
            for indicator, signal in signals.items():
                for lag in MACRO_POLICY["lags"]:
                    shifted = signal.shift(lag).reindex(calendar)
                    for window, mask in (("early", calendar < midpoint), ("late", calendar >= midpoint)):
                        dates = calendar[mask]
                        joined = pd.concat([demand.rename("demand"), shifted.rename("macro"), totals.matched], axis=1).reindex(dates).dropna()
                        supported = len(joined) >= MACRO_POLICY["minimum_pairs"] and joined.demand.nunique() > 1 and joined.macro.nunique() > 1
                        correlation = float(joined.demand.corr(joined.macro)) if supported else np.nan
                        rows.append({"cohort_type": dimension, "cohort": cohort, "indicator": indicator, "lag": lag,
                                     "window": window, "window_start": dates.min(), "window_end": dates.max(),
                                     "pairs": len(joined), "minimum_matched_series": int(joined.matched.min()) if len(joined) else 0,
                                     "correlation": correlation, "supported": bool(supported), "sign_agreement": None})
                    before, after = rows[-2:]
                    if before["supported"] and after["supported"]:
                        agreement = bool(np.sign(before["correlation"]) == np.sign(after["correlation"]))
                        before["sign_agreement"] = after["sign_agreement"] = agreement
    return pd.DataFrame(rows, columns=COLUMNS)
