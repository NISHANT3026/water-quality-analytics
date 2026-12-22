"""
Rule-based compliance engine: compares every measurement with BIS/WHO limits.

This is the *authoritative* safety decision in the system. ML models are advisory
(they help prioritise sampling and spot patterns) but a sample is declared unsafe
whenever a regulatory limit is breached - exactly how a lab or utility operates.

Risk levels
-----------
CRITICAL : a health-critical parameter (E. coli, arsenic, lead, nitrate, fluoride, THMs)
           is above its permissible limit
HIGH     : any other safety parameter above permissible limit / pH outside 6.5-8.5
MODERATE : above desirable (acceptable) limit only, or advisory parameter exceeded
LOW      : all tested parameters within desirable limits
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .standards import STANDARDS, Standard

RISK_ORDER = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
RISK_COLORS = {"LOW": "#2e9e5b", "MODERATE": "#e0b000", "HIGH": "#e8711a", "CRITICAL": "#c62828"}


def parameter_status(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    """Return a frame (same index) with status codes per parameter:
    0 = within acceptable, 1 = above acceptable (within permissible),
    2 = beyond permissible / outside allowed range, NaN = not measured."""
    out = pd.DataFrame(index=df.index)
    for p, s in standards.items():
        if p not in df.columns:
            continue
        v = df[p]
        status = pd.Series(0.0, index=df.index)
        if s.acceptable is not None:
            status = status.mask(v > s.acceptable, 1.0)
        if s.permissible is not None:
            status = status.mask(v > s.permissible, 2.0)
        if s.lower is not None:
            status = status.mask(v < s.lower, 2.0)
        out[p] = status.where(v.notna())
    return out


def exceedance_ratio(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    """value / permissible limit (>1 means violation). For lower-bound parameters
    (DO) the ratio is lower/value; for pH it is distance from 7 relative to the band."""
    out = pd.DataFrame(index=df.index)
    for p, s in standards.items():
        if p not in df.columns:
            continue
        v = df[p].astype(float)
        if p == "ph":
            lo = s.lower if s.lower is not None else 6.5      # asymmetric band 6.5 - 8.5
            hi = s.permissible if s.permissible is not None else 8.5
            out[p] = np.where(v < 7.0, (7.0 - v) / (7.0 - lo), (v - 7.0) / (hi - 7.0))
            out[p] = out[p].where(v.notna())
        elif s.permissible not in (None, 0):
            out[p] = v / s.permissible
        elif s.permissible == 0:                       # E. coli: any detection is a breach
            out[p] = np.where(v > 0, 1 + np.log10(v.clip(lower=1)), 0.0)
            out[p] = out[p].where(v.notna())
        elif s.lower is not None:
            out[p] = s.lower / v.replace(0, np.nan)
    return out


def assess_compliance(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    """Per-sample compliance summary."""
    status = parameter_status(df, standards)
    safety_cols = [p for p in status.columns if standards[p].affects_safety]
    advisory_cols = [p for p in status.columns if not standards[p].affects_safety]
    critical_cols = [p for p in safety_cols if standards[p].health_critical]

    perm_breach = status[safety_cols] == 2
    acc_breach = status[safety_cols] == 1
    adv_breach = status[advisory_cols] >= 1 if advisory_cols else pd.DataFrame(index=df.index)
    crit_breach = status[critical_cols] == 2 if critical_cols else pd.DataFrame(index=df.index)

    def _names(mask: pd.DataFrame) -> pd.Series:
        if mask.empty:
            return pd.Series("", index=df.index)
        cols = np.array(mask.columns)
        return pd.Series([", ".join(cols[row]) for row in mask.to_numpy()], index=df.index)

    risk = np.select(
        [crit_breach.any(axis=1) if not crit_breach.empty else np.zeros(len(df), bool),
         perm_breach.any(axis=1),
         acc_breach.any(axis=1) | (adv_breach.any(axis=1) if not adv_breach.empty else False)],
        ["CRITICAL", "HIGH", "MODERATE"], default="LOW")

    res = pd.DataFrame({
        "n_params_tested": status.notna().sum(axis=1),
        "n_above_acceptable": (status == 1).sum(axis=1),
        "n_above_permissible": perm_breach.sum(axis=1),
        "violations": _names(perm_breach),
        "critical_violations": _names(crit_breach),
        "advisory_flags": _names(adv_breach),
        "risk_level": pd.Categorical(risk, categories=RISK_ORDER, ordered=True),
    }, index=df.index)
    res["is_safe"] = res["risk_level"].isin(["LOW", "MODERATE"])
    return res


def violation_log(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS,
                  id_cols=("sample_id", "station_id", "station_name", "city", "sample_date")) -> pd.DataFrame:
    """Long-format alert log: one row per (sample, parameter) breach."""
    status = parameter_status(df, standards)
    ratio = exceedance_ratio(df, standards)
    ids = [c for c in id_cols if c in df.columns]
    records = []
    for p in status.columns:
        hit = status[p] >= 1
        if not hit.any():
            continue
        s = standards[p]
        sub = df.loc[hit, ids].copy()
        sub["parameter"] = p
        sub["label"] = s.label
        sub["value"] = df.loc[hit, p]
        sub["unit"] = s.unit
        sub["limit"] = np.where(df.loc[hit, p] < (s.lower or -np.inf), s.lower,
                                np.where(status.loc[hit, p] == 2, s.permissible, s.acceptable))
        sub["severity"] = np.where(status.loc[hit, p] == 2,
                                   np.where(s.health_critical, "CRITICAL",
                                            np.where(s.affects_safety, "HIGH", "ADVISORY")),
                                   np.where(s.affects_safety, "MODERATE", "ADVISORY"))
        sub["exceedance_ratio"] = ratio.loc[hit, p].round(2)
        records.append(sub)
    if not records:
        return pd.DataFrame(columns=ids + ["parameter", "label", "value", "unit", "limit",
                                           "severity", "exceedance_ratio"])
    log = pd.concat(records, ignore_index=True)
    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "ADVISORY": 3}
    log["_r"] = log["severity"].map(sev_rank)
    sort_cols = ["_r"] + (["sample_date"] if "sample_date" in log.columns else [])
    return log.sort_values(sort_cols, ascending=[True] + [False] * (len(sort_cols) - 1)) \
              .drop(columns="_r").reset_index(drop=True)


def exceedance_rates(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    """Share of tested samples breaching each parameter's acceptable / permissible limit."""
    status = parameter_status(df, standards)
    rows = []
    for p in status.columns:
        tested = status[p].notna().sum()
        if tested == 0:
            continue
        rows.append(dict(parameter=p, label=standards[p].label, tested=int(tested),
                         pct_above_acceptable=100 * (status[p] >= 1).sum() / tested,
                         pct_above_permissible=100 * (status[p] == 2).sum() / tested,
                         health_critical=standards[p].health_critical))
    return pd.DataFrame(rows).sort_values("pct_above_permissible", ascending=False)
