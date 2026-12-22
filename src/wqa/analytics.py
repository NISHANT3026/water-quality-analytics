"""
Location, trend and contamination-pattern analytics.

  station_summary          -> one row per monitoring location (KPIs for ranking & map)
  location_parameter_matrix-> station x parameter exceedance ratio (heat-map input)
  trend_analysis           -> Mann-Kendall test + Theil-Sen slope per station/parameter
  detect_anomalies         -> contamination-event detection (robust station baseline +
                              Isolation Forest) with a probable-source classification
  cluster_locations        -> groups stations with similar contamination signatures
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .compliance import assess_compliance, exceedance_ratio
from .data_loader import parameter_columns
from .standards import STANDARDS, Standard
from .wqi import compute_wqi

LOWER_IS_WORSE = {"Dissolved_oxygen"}
TWO_SIDED = {"ph"}

# signature parameters (direction-aware) for probable-source attribution
SIGNATURES = {
    "Sewage / faecal ingress": ["E_coli", "Turbidity", "Organic_carbon", "Nitrate", "Dissolved_oxygen"],
    "Industrial discharge": ["Lead", "Conductivity", "Sulfate", "ph", "Solids"],
    "Disinfection fault (over-chlorination / DBPs)": ["Chloramines", "Trihalomethanes"],
    "Geogenic (fluoride / arsenic)": ["Fluoride", "Arsenic", "Hardness"],
    "Agricultural run-off": ["Nitrate", "Conductivity", "Solids"],
    "Salinity intrusion": ["Solids", "Conductivity", "Sulfate", "Hardness"],
}


def enrich(df: pd.DataFrame, standards: Dict[str, Standard] = STANDARDS) -> pd.DataFrame:
    """Attach compliance + WQI columns to the raw dataframe."""
    comp = assess_compliance(df, standards)
    wqi = compute_wqi(df, standards)
    out = pd.concat([df, comp, wqi], axis=1)
    if "sample_date" in out.columns:
        out["year_month"] = out["sample_date"].dt.to_period("M").dt.to_timestamp()
        out["season"] = out["sample_date"].dt.month.map(
            lambda m: "Monsoon" if m in (6, 7, 8, 9) else ("Summer" if m in (3, 4, 5)
                                                            else ("Post-monsoon" if m in (10, 11) else "Winter")))
    return out


# --------------------------------------------------------------------------- locations
def station_summary(edf: pd.DataFrame) -> pd.DataFrame:
    if "station_id" not in edf.columns:
        return pd.DataFrame()
    meta_cols = [c for c in ["station_name", "city", "state", "latitude", "longitude", "source_type"]
                 if c in edf.columns]
    g = edf.groupby("station_id")
    summ = g[meta_cols].first()
    summ["samples"] = g.size()
    summ["mean_WQI"] = g["WQI"].mean().round(1)
    summ["median_WQI"] = g["WQI"].median().round(1)
    summ["pct_safe"] = (100 * g["is_safe"].mean()).round(1)
    summ["critical_samples"] = g["risk_level"].apply(lambda s: int((s == "CRITICAL").sum()))
    summ["pct_critical"] = (100 * summ["critical_samples"] / summ["samples"]).round(1)

    def _top_violation(s):
        items = [v.strip() for row in s.dropna() for v in row.split(",") if v.strip()]
        if not items:
            return "-"
        vc = pd.Series(items).value_counts()
        return f"{vc.index[0]} ({100 * vc.iloc[0] / len(s):.0f}%)"

    summ["main_issue"] = g["violations"].apply(_top_violation)
    if "sample_date" in edf.columns:
        last = edf.sort_values("sample_date").groupby("station_id").tail(1).set_index("station_id")
        summ["last_sample"] = last["sample_date"].dt.date
        summ["latest_risk"] = last["risk_level"].astype(str)
        summ["latest_WQI"] = last["WQI"]
    summ["WQI_category"] = pd.cut(summ["mean_WQI"], [-np.inf, 25, 50, 75, 100, np.inf],
                                  labels=["Excellent", "Good", "Poor", "Very Poor", "Unsuitable"])
    summ["risk_score"] = (100 - summ["pct_safe"]) * 0.6 + summ["pct_critical"] * 0.4
    return summ.sort_values("risk_score", ascending=False).reset_index()


def location_parameter_matrix(df: pd.DataFrame, by: str = "station_name",
                              standards: Dict[str, Standard] = STANDARDS,
                              stat: str = "median") -> pd.DataFrame:
    """Rows = locations, cols = parameters, value = typical (value / permissible limit)."""
    ratio = exceedance_ratio(df, standards)
    ratio[by] = df[by].values
    mat = ratio.groupby(by).agg(stat)
    return mat.loc[:, mat.notna().any()]


# --------------------------------------------------------------------------- trends
def trend_analysis(edf: pd.DataFrame, params: Optional[List[str]] = None,
                   alpha: float = 0.05, min_points: int = 12) -> pd.DataFrame:
    """Mann-Kendall (via Kendall's tau vs time) + Theil-Sen slope on monthly medians."""
    if "sample_date" not in edf.columns or "station_id" not in edf.columns:
        return pd.DataFrame()
    params = params or parameter_columns(edf) + ["WQI"]
    monthly = (edf.assign(ym=edf["sample_date"].dt.to_period("M").dt.to_timestamp())
                  .groupby(["station_id", "ym"])[params].median().reset_index())
    names = edf.groupby("station_id")["station_name"].first() if "station_name" in edf else None
    rows = []
    for sid, sub in monthly.groupby("station_id"):
        t = (sub["ym"] - sub["ym"].min()).dt.days.to_numpy() / 365.25
        for p in params:
            y = sub[p].to_numpy(dtype=float)
            if p == "ph":
                y = np.abs(y - 7.0)                      # deviation from neutral
            m = ~np.isnan(y)
            if m.sum() < min_points or np.nanstd(y[m]) == 0:
                continue
            tau, pval = stats.kendalltau(t[m], y[m])
            slope, intercept, *_ = stats.theilslopes(y[m], t[m])
            start, end = intercept + slope * t[m].min(), intercept + slope * t[m].max()
            pct = 100 * (end - start) / abs(start) if abs(start) > 1e-9 else np.nan
            worse_if_up = p not in LOWER_IS_WORSE
            if pval < alpha and abs(tau) > 0.15:
                direction = "Deteriorating" if (slope > 0) == worse_if_up else "Improving"
            else:
                direction = "No significant trend"
            rows.append(dict(station_id=sid, station_name=names.get(sid) if names is not None else sid,
                             parameter=p, kendall_tau=round(tau, 3), p_value=round(pval, 4),
                             sen_slope_per_year=slope, pct_change_over_period=round(pct, 1),
                             direction=direction, n_months=int(m.sum())))
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    order = {"Deteriorating": 0, "Improving": 1, "No significant trend": 2}
    return res.sort_values(by=["direction", "kendall_tau"], key=lambda s: s.map(order) if s.name == "direction" else -s.abs()) \
              .reset_index(drop=True)


# --------------------------------------------------------------------------- anomalies
def _robust_z(edf: pd.DataFrame, params: List[str], group: Optional[str]) -> pd.DataFrame:
    X = edf[params].astype(float).copy()
    for p in params:
        if p != "ph":
            X[p] = np.log1p(X[p].clip(lower=0))
    keys = edf[group] if group else pd.Series(0, index=edf.index)
    med = X.groupby(keys).transform("median")
    mad = (X - med).abs().groupby(keys).transform("median")
    # floor the MAD so very stable stations don't produce infinite z-scores
    floor = (X - X.median()).abs().median() * 0.25
    mad = mad.clip(lower=floor.replace(0, 1e-3), axis=1).fillna(floor)
    z = 0.6745 * (X - med) / mad
    for p in params:                                 # direction-aware: only "worse" counts
        if p in LOWER_IS_WORSE:
            z[p] = -z[p]
        elif p in TWO_SIDED:
            z[p] = z[p].abs()
    return z


def detect_anomalies(edf: pd.DataFrame, z_threshold: float = 3.5,
                     contamination: float = 0.03, random_state: int = 42) -> pd.DataFrame:
    """Flag probable contamination events.

    1. Robust z-score of each value against *its own station's* baseline (median/MAD on
       log-scale) -> catches a sudden change at a location, even if still within limits.
    2. Isolation Forest on the multivariate profile -> catches unusual combinations.
    A sample is an event if >= 2 parameters jump (z > threshold), or the Isolation Forest
    flags it AND at least one parameter jumps. The jumped parameters are matched against
    known pollution signatures to suggest a probable source.
    """
    params = [p for p in parameter_columns(edf) if p in STANDARDS]
    group = "station_id" if "station_id" in edf.columns else None
    z = _robust_z(edf, params, group)
    jumped = z > z_threshold
    n_jump = jumped.sum(axis=1)

    X = np.log1p(edf[params].clip(lower=0).astype(float))
    X = X.fillna(X.median())
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=random_state)
    iso_flag = iso.fit_predict(StandardScaler().fit_transform(X)) == -1
    iso_score = -iso.score_samples(StandardScaler().fit_transform(X))

    is_event = (n_jump >= 2) | (iso_flag & (n_jump >= 1))
    cols = np.array(params)

    def _source(row_mask):
        hit = set(cols[row_mask])
        if not hit:
            return "Multivariate outlier"
        best, best_score = None, 0
        for name, sig in SIGNATURES.items():
            score = len(hit & set(sig)) / len(sig) + 0.01 * len(hit & set(sig))
            if score > best_score:
                best, best_score = name, score
        return best or "Unclassified"

    jm = jumped.to_numpy()
    out = pd.DataFrame({
        "anomaly_flag": is_event,
        "n_params_jumped": n_jump,
        "jumped_params": [", ".join(cols[r]) for r in jm],
        "max_robust_z": z.max(axis=1).round(1),
        "isolation_score": np.round(iso_score, 3),
        "probable_source": [_source(r) if e else "" for r, e in zip(jm, is_event)],
    }, index=edf.index)
    return out


def anomaly_detection_metrics(edf: pd.DataFrame, anomalies: pd.DataFrame) -> Optional[dict]:
    """If ground truth (`true_event`) exists, report detector precision/recall."""
    if "true_event" not in edf.columns:
        return None
    y, yhat = edf["true_event"].astype(bool), anomalies["anomaly_flag"].astype(bool)
    tp, fp, fn = int((y & yhat).sum()), int((~y & yhat).sum()), int((y & ~yhat).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(true_events=int(y.sum()), flagged=int(yhat.sum()), true_positives=tp,
                precision=round(prec, 3), recall=round(rec, 3),
                f1=round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0)


# --------------------------------------------------------------------------- clustering
def cluster_locations(edf: pd.DataFrame, k_range=range(3, 8), random_state: int = 42):
    """Cluster stations on their median (log) parameter profile -> contamination archetypes."""
    if "station_id" not in edf.columns:
        return pd.DataFrame(), pd.DataFrame()
    params = [p for p in parameter_columns(edf) if p in STANDARDS]
    prof = edf.groupby("station_id")[params].median()
    prof = prof.loc[:, prof.notna().mean() > 0.5]
    logp = prof.copy()
    for p in logp.columns:
        if p != "ph":
            logp[p] = np.log1p(logp[p])
    logp = logp.fillna(logp.median())
    Z = StandardScaler().fit_transform(logp)
    n = len(logp)
    best_k, best_s, best_lab = None, -1, None
    for k in k_range:
        if k >= n:
            break
        lab = KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(Z)
        s = silhouette_score(Z, lab)
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    if best_lab is None:
        return pd.DataFrame(), pd.DataFrame()
    zdf = pd.DataFrame(Z, index=logp.index, columns=logp.columns)
    zdf["cluster"] = best_lab
    centers = zdf.groupby("cluster").mean()
    names = {}
    for c, row in centers.iterrows():
        bad = row.copy()                                   # "badness": low DO is bad
        for p in bad.index:
            if p in LOWER_IS_WORSE:
                bad[p] = -bad[p]
        top = bad.sort_values(ascending=False)
        worst = [p for p in top.index[:2] if top[p] > 0.6]
        if not worst:
            names[c] = "Low-impact / clean profile"
        else:
            names[c] = " & ".join(("Low " if p in LOWER_IS_WORSE else "High ") +
                                  STANDARDS[p].label.split(" (")[0] for p in worst)
    # disambiguate identical names
    seen = {}
    for c in names:
        seen[names[c]] = seen.get(names[c], 0) + 1
        if seen[names[c]] > 1:
            names[c] = f"{names[c]} ({seen[names[c]]})"
    meta = edf.groupby("station_id")[[c for c in ["station_name", "city", "source_type",
                                                  "latitude", "longitude"] if c in edf]].first()
    assign = meta.join(zdf[["cluster"]])
    assign["cluster_profile"] = assign["cluster"].map(names)
    centers.index = [names[c] for c in centers.index]
    centers.attrs["silhouette"] = round(float(best_s), 3)
    centers.attrs["k"] = best_k
    return assign.reset_index(), centers
