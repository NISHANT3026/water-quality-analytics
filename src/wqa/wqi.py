"""
Water Quality Index (Weighted Arithmetic method - Brown et al. 1972; Tiwari & Mishra 1985),
the method used by CPCB studies and most Indian WQI literature.

    Qi  = 100 * (Vi - Videal) / (Si - Videal)          sub-index (quality rating)
    Wi  = K / Si,  K = 1 / sum(1/Si)                    unit weight (stricter limit -> more weight)
    WQI = sum(Qi * Wi) / sum(Wi)

Si = BIS desirable limit (or the WHO guideline where BIS's desirable limit is a
treatment target rather than a health/aesthetic standard - turbidity 5 NTU, fluoride
1.5 mg/L, TOC 4 mg/L; set via `Standard.wqi_si`); Videal = 0 except pH (7) and DO (14.6).
Missing parameters are skipped and the weights are re-normalised per sample, so the
index is computable from whatever subset of tests a lab actually ran.

Two refinements over the textbook formula (documented so reviewers can follow):
  * pH uses |Vi - 7| so acidic water is penalised as well as alkaline water.
  * Each Qi is capped at 300 so that one extreme value (e.g. TDS 22,000 mg/L in the
    Kaggle file) cannot hide every other parameter; the cap is reported via `wqi_capped`.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .standards import STANDARDS, Standard

WQI_BINS = [-np.inf, 25, 50, 75, 100, np.inf]
WQI_LABELS = ["Excellent", "Good", "Poor", "Very Poor", "Unsuitable"]
WQI_COLORS = {"Excellent": "#1a9850", "Good": "#91cf60", "Poor": "#fee08b",
              "Very Poor": "#fc8d59", "Unsuitable": "#d73027"}
Q_CAP = 300.0


def _wqi_params(df: pd.DataFrame, standards: Dict[str, Standard]):
    params = []
    for p, s in standards.items():
        if p in df.columns and s.in_wqi:
            limit = s.wqi_si or (s.acceptable if s.acceptable not in (None, 0) else s.lower)
            if limit is None or limit == s.ideal:
                continue
            params.append((p, s, float(limit)))
    return params


def sub_indices(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    q = pd.DataFrame(index=df.index)
    for p, s, limit in _wqi_params(df, standards):
        v = df[p].astype(float)
        if p == "ph":
            qi = 100 * (v - 7.0).abs() / (limit - 7.0)
        else:
            qi = 100 * (v - s.ideal) / (limit - s.ideal)
        q[p] = qi.clip(lower=0)
    return q


def compute_wqi(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    params = _wqi_params(df, standards)
    q = sub_indices(df, standards)
    w = pd.Series({p: 1.0 / limit for p, _, limit in params})
    w = w / w.sum()                                    # K normalisation
    capped = (q > Q_CAP).any(axis=1)
    qc = q.clip(upper=Q_CAP)
    present = qc.notna()
    weights = present.mul(w, axis=1)
    wqi = (qc.fillna(0).mul(w, axis=1)).sum(axis=1) / weights.sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({"WQI": wqi.round(1)}, index=df.index)
    out["WQI_category"] = pd.cut(out["WQI"], WQI_BINS, labels=WQI_LABELS)
    out["wqi_capped"] = capped
    # dominant contributor = parameter driving the index (useful for remediation)
    contrib = qc.mul(w, axis=1)
    has_any = contrib.notna().any(axis=1)
    driver = contrib.fillna(-1).idxmax(axis=1) if contrib.shape[1] else pd.Series(np.nan, index=df.index)
    out["wqi_driver"] = driver.where(has_any)
    return out


def wqi_weights(standards: Dict[str, Standard] = STANDARDS, columns=None) -> pd.DataFrame:
    df = pd.DataFrame(columns=columns or list(standards))
    params = _wqi_params(df, standards)
    w = pd.Series({p: 1.0 / lim for p, _, lim in params})
    return pd.DataFrame({"parameter": w.index, "standard_Si": [l for _, _, l in params],
                         "relative_weight": (w / w.sum()).round(4).values})
