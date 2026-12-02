"""Factor returns from characteristic sorts, Fama-French style.

Each factor is built from 2x3 value-weighted portfolios: small/big by the
median market cap, and low/neutral/high by the 30th and 70th percentiles of the
characteristic, all within our universe (Fama-French use NYSE breakpoints over
all US stocks; an S&P 500 universe has no truly small stocks, so SMB is the
factor expected to track least well).

Returns are labelled by the month they are earned in, matching the Kenneth
French files: a sort formed at the end of January earns February's return.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
# factor -> (characteristic, sign): +1 means long the high bucket.
SORTS = {
    "hml": ("book_to_market", 1),
    "rmw": ("operating_profitability", 1),
    "cma": ("investment", -1),           # conservative (low investment) minus aggressive
    "mom": ("momentum", 1),
}
ANNUAL_SORTS = {"hml", "rmw", "cma"}     # momentum is always re-sorted monthly


def terciles(values: pd.Series, low: float = 0.3, high: float = 0.7) -> pd.Series:
    """'L' at or below the low percentile, 'H' above the high one, else 'N'."""
    out = pd.Series(np.nan, index=values.index, dtype=object)
    valid = values.dropna()
    if len(valid) < 3:
        return out
    lo, hi = valid.quantile([low, high])
    out.loc[valid.index] = np.where(valid <= lo, "L", np.where(valid > hi, "H", "N"))
    return out


def halves(values: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=values.index, dtype=object)
    valid = values.dropna()
    if valid.empty:
        return out
    out.loc[valid.index] = np.where(valid <= valid.median(), "S", "B")
    return out


def _label(dates: pd.Index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(dates) + pd.offsets.MonthEnd(1)


def _weighted_returns(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Weighted mean of next_return per (date, *keys), columns = keys."""
    usable = frame.dropna(subset=["next_return", "weight"] + keys)
    usable = usable[usable["weight"] > 0]
    usable = usable.assign(weighted=usable["weight"] * usable["next_return"])
    sums = usable.groupby(["date"] + keys)[["weighted", "weight"]].sum()
    returns = (sums["weighted"] / sums["weight"]).unstack(keys)
    returns.index = _label(returns.index)
    return returns


def _june_formation_dates(dates: pd.Series) -> pd.Series:
    year = dates.dt.year.where(dates.dt.month >= 6, dates.dt.year - 1)
    return pd.to_datetime(year.astype(str) + "-06-30")


def six_portfolios(panel: pd.DataFrame, characteristic: str, annual: bool = False) -> pd.DataFrame:
    """Value-weighted returns of the 2x3 size by characteristic portfolios.

    Monthly: re-sorted every month. Annual: sorted at each June month end and held
    to the next June, Fama-French style; weights still use the latest market cap.
    Columns are (size, bucket) pairs such as ('S', 'H').
    """
    held = assign_portfolios(panel, characteristic, annual)
    return _weighted_returns(held.rename(columns={"market_cap": "weight"}), ["size", "bucket"])


def spread_weights(panel: pd.DataFrame, characteristic: str, sign: int = 1,
                   annual: bool = False) -> pd.DataFrame:
    """Stock weights of the long and short legs of a 2x3 spread, per date.

    Each leg holds half in its small and half in its big portfolio, value-weighted
    within each, so each leg sums to one. Returns date, ticker, leg ('long' or
    'short') and weight.
    """
    held = assign_portfolios(panel, characteristic, annual).dropna(subset=["market_cap"])
    long_bucket, short_bucket = ("H", "L") if sign > 0 else ("L", "H")
    held = held[held["bucket"].isin([long_bucket, short_bucket])].copy()
    held["leg"] = np.where(held["bucket"] == long_bucket, "long", "short")
    group_cap = held.groupby(["date", "size", "bucket"])["market_cap"].transform("sum")
    held["weight"] = 0.5 * held["market_cap"] / group_cap
    return held[["date", "ticker", "leg", "weight"]].reset_index(drop=True)


def assign_portfolios(panel: pd.DataFrame, characteristic: str, annual: bool = False) -> pd.DataFrame:
    """Each (date, ticker) with its size half and characteristic tercile for that date."""
    base = panel[["date", "ticker", "market_cap", "next_return", characteristic]]
    base = base[base["market_cap"] > 0]
    formation = base[base["date"].dt.month == 6] if annual else base
    by_date = formation.groupby("date", group_keys=False)
    # Size breakpoint over every stock with a market cap; characteristic
    # breakpoints over those with the characteristic.
    assigned = formation[["date", "ticker"]].assign(
        size=by_date["market_cap"].apply(halves),
        bucket=by_date[characteristic].apply(terciles),
    ).dropna(subset=["bucket"])
    held = base[["date", "ticker", "market_cap", "next_return"]].copy()
    if annual:
        held["formed"] = _june_formation_dates(held["date"])
        assigned = assigned.rename(columns={"date": "formed"})
        held = held.merge(assigned, on=["formed", "ticker"], how="inner")
    else:
        held = held.merge(assigned, on=["date", "ticker"], how="inner")
    return held


def _spread(six: pd.DataFrame, sign: int) -> pd.Series:
    high = (six[("S", "H")] + six[("B", "H")]) / 2
    low = (six[("S", "L")] + six[("B", "L")]) / 2
    return sign * (high - low)


def _small_minus_big(six: pd.DataFrame) -> pd.Series:
    small = six[[("S", b) for b in "LNH"]].mean(axis=1, skipna=False)
    big = six[[("B", b) for b in "LNH"]].mean(axis=1, skipna=False)
    return small - big


def _has_all_six(six: pd.DataFrame) -> bool:
    return all((s, b) in six.columns for s in "SB" for b in "LNH")


def with_december_book_to_market(panel: pd.DataFrame) -> pd.DataFrame:
    """Fama-French timing: book equity over the market cap of the previous December."""
    dec = panel.loc[panel["date"].dt.month == 12, ["date", "ticker", "market_cap"]]
    dec = dec.assign(year=dec["date"].dt.year + 1).rename(columns={"market_cap": "dec_cap"})
    out = panel.assign(year=panel["date"].dt.year).merge(
        dec[["year", "ticker", "dec_cap"]], on=["year", "ticker"], how="left")
    book = out["book_to_market"] * out["market_cap"]
    out["book_to_market"] = book / out["dec_cap"].where(out["dec_cap"] > 0)
    return out.drop(columns=["year", "dec_cap"])


@dataclass
class FactorBuild:
    returns: pd.DataFrame                       # columns FACTORS, index = month earned
    methods: dict[str, str] = field(default_factory=dict)


def build_factors(panel: pd.DataFrame, risk_free: pd.Series, annual: bool = True) -> FactorBuild:
    """Six factor return series from the characteristic panel.

    ``risk_free`` is the monthly risk-free rate indexed by month end (the French RF).
    Without market caps, only equal-weighted stand-ins for the market and
    momentum can be built; ``methods`` says which construction each factor used.
    """
    has_caps = panel["market_cap"].notna().any()
    out = pd.DataFrame(index=_label(np.sort(panel["date"].unique())), columns=FACTORS, dtype=float)
    methods = {}

    if not has_caps:
        ew = panel.assign(weight=1.0)
        market = _weighted_returns(ew.assign(all="all"), ["all"]).reindex(columns=["all"])["all"]
        out["mkt_rf"] = market - risk_free.reindex(market.index)
        ranked = ew.dropna(subset=["momentum"]).copy()
        ranked["bucket"] = (ranked.groupby("date", group_keys=False)["momentum"].apply(terciles)
                            if not ranked.empty else pd.Series(dtype=object))
        buckets = _weighted_returns(ranked, ["bucket"]).reindex(columns=["H", "L"])
        out["mom"] = buckets["H"] - buckets["L"]
        methods.update(mkt_rf="equal-weighted stand-in (no market caps yet)",
                       mom="equal-weighted 1x3 stand-in (no market caps yet)")
        for name in ("smb", "hml", "rmw", "cma"):
            methods[name] = "not built (needs market caps and fundamentals)"
        return FactorBuild(out, methods)

    vw = panel.assign(weight=panel["market_cap"], all="all")
    market = _weighted_returns(vw, ["all"]).reindex(columns=["all"])["all"]
    out["mkt_rf"] = market - risk_free.reindex(market.index)
    methods["mkt_rf"] = "value-weighted universe return minus RF"

    sort_panel = with_december_book_to_market(panel) if annual else panel
    smb_parts = []
    for name, (characteristic, sign) in SORTS.items():
        use_annual = annual and name in ANNUAL_SORTS
        six = six_portfolios(sort_panel, characteristic, annual=use_annual)
        if not _has_all_six(six):
            methods[name] = f"not built (no {characteristic} data)"
            continue
        out[name] = _spread(six, sign).reindex(out.index)
        timing = "June-formed" if use_annual else "monthly"
        methods[name] = f"value-weighted 2x3 on {characteristic}, {timing}"
        if name in ANNUAL_SORTS:
            smb_parts.append(_small_minus_big(six).reindex(out.index))
    if smb_parts:
        out["smb"] = pd.concat(smb_parts, axis=1).mean(axis=1, skipna=False)
        methods["smb"] = f"average of {len(smb_parts)} size spreads from the 2x3 sorts"
    else:
        methods["smb"] = "not built (needs fundamentals)"
    return FactorBuild(out, methods)


def quality_factor(panel: pd.DataFrame) -> pd.Series:
    """High-quality minus low-quality, value-weighted 2x3, re-sorted monthly."""
    six = six_portfolios(panel, "quality", annual=False)
    if not _has_all_six(six):
        return pd.Series(dtype=float, name="qual")
    return _spread(six, 1).rename("qual")


def leg_turnover(weights: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Average one-way turnover of the two legs, per rebalance (0 = no trades, 1 = all replaced).

    Each month the previous weights drift with that month's returns; turnover is
    half the absolute change needed to reach the new weights, averaged over legs.
    Labelled, like factor returns, by the month the new weights are held.
    """
    returns = panel.pivot_table(index="date", columns="ticker", values="next_return")
    per_leg = []
    for _, leg in weights.groupby("leg"):
        w = leg.pivot_table(index="date", columns="ticker", values="weight", aggfunc="sum")
        w = w.reindex(columns=w.columns.union(returns.columns)).fillna(0.0)
        r = returns.reindex(index=w.index, columns=w.columns).fillna(0.0)
        grown = w.shift(1) * (1 + r.shift(1))
        drifted = grown.div(grown.sum(axis=1), axis=0)
        per_leg.append(0.5 * (w - drifted).abs().sum(axis=1, min_count=1))
    turnover = pd.concat(per_leg, axis=1).mean(axis=1).iloc[1:]
    turnover.index = _label(turnover.index)
    return turnover


def replication_table(ours: pd.DataFrame, official: pd.DataFrame,
                      methods: dict[str, str]) -> pd.DataFrame:
    """Compare each factor with the official series over the months both have."""
    rows = []
    for name in FACTORS:
        if name not in ours or name not in official:
            rows.append({"factor": name, "months": 0, "method": methods.get(name, "")})
            continue
        pair = pd.concat([ours[name], official[name]], axis=1, keys=["ours", "official"],
                         sort=True).dropna()
        if len(pair) < 12:
            rows.append({"factor": name, "months": len(pair), "method": methods.get(name, "")})
            continue
        diff = pair["ours"] - pair["official"]
        rows.append({
            "factor": name,
            "months": len(pair),
            "start": pair.index.min().strftime("%Y-%m"),
            "end": pair.index.max().strftime("%Y-%m"),
            "correlation": pair["ours"].corr(pair["official"]),
            "ours_mean_annual": pair["ours"].mean() * 12,
            "official_mean_annual": pair["official"].mean() * 12,
            "ours_vol_annual": pair["ours"].std() * np.sqrt(12),
            "official_vol_annual": pair["official"].std() * np.sqrt(12),
            "tracking_error_annual": diff.std() * np.sqrt(12),
            "method": methods.get(name, ""),
        })
    return pd.DataFrame(rows)
