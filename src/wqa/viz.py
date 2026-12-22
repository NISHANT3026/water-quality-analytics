"""
Plotly figure factory shared by the Streamlit dashboard and the static HTML report.

Colour system (validated reference palette):
  * categorical  -> fixed slot order, follows the entity (source type), never the rank
  * status       -> risk levels LOW/MODERATE/HIGH/CRITICAL (always shown with a text label)
  * diverging    -> blue (below limit) <-> grey (at limit) <-> red (above limit)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .compliance import RISK_ORDER
from .standards import STANDARDS, Standard
from .wqi import WQI_LABELS

# ---------------------------------------------------------------- palette
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STATUS = {"LOW": "#0ca30c", "MODERATE": "#fab219", "HIGH": "#ec835a", "CRITICAL": "#d03b3b"}
WQI_COLORS = {"Excellent": "#256abf", "Good": "#86b6ef", "Poor": "#c3c2b7",
              "Very Poor": "#f0a3a2", "Unsuitable": "#d03b3b"}
DIVERGING = [[0.0, "#184f95"], [0.25, "#6da7ec"], [0.5, "#f0efec"], [0.75, "#ec7d7c"], [1.0, "#a32424"]]
SEQUENTIAL = [[0, "#cde2fb"], [0.5, "#3987e5"], [1, "#0d366b"]]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SOURCE_ORDER = ["Treated Supply", "Groundwater", "River", "Lake/Reservoir", "Coastal/Estuary", "Spring"]
SOURCE_COLORS = {s: SERIES[i] for i, s in enumerate(SOURCE_ORDER)}
SOURCE_ICON = {"LOW": "✓", "MODERATE": "!", "HIGH": "▲", "CRITICAL": "✕"}

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _style(fig: go.Figure, title: Optional[str] = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, size=13, color=INK2),
        title=dict(text=title, font=dict(size=16, color=INK), x=0, xanchor="left",
                   y=0.985, yanchor="top", yref="container") if title else None,
        margin=dict(l=10, r=10, t=88 if title else 40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title=None),
        hoverlabel=dict(font_family=FONT),
    )
    fig.update_xaxes(showgrid=False, linecolor="#c3c2b7", tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#c3c2b7", tickfont=dict(color=MUTED))
    return fig


def _label(p: str) -> str:
    s = STANDARDS.get(p)
    if s is None:
        return p
    return f"{s.label} ({s.unit})" if s.unit else s.label


# ---------------------------------------------------------------- overview
def risk_distribution(edf: pd.DataFrame) -> go.Figure:
    counts = edf["risk_level"].astype(str).value_counts().reindex(RISK_ORDER).fillna(0)
    pct = 100 * counts / counts.sum()
    fig = go.Figure(go.Bar(
        x=counts.values, y=[f"{SOURCE_ICON[r]} {r}" for r in counts.index], orientation="h",
        marker=dict(color=[STATUS[r] for r in counts.index], cornerradius=4),
        text=[f"{int(c):,}  ({p:.0f}%)" for c, p in zip(counts.values, pct.values)],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:,} samples<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False, range=[0, counts.max() * 1.3])
    return _style(fig, "Samples by risk level", 300)


def wqi_category_bar(edf: pd.DataFrame, by: str = "source_type") -> go.Figure:
    if by not in edf.columns:
        counts = edf["WQI_category"].value_counts().reindex(WQI_LABELS).fillna(0)
        fig = go.Figure(go.Bar(x=WQI_LABELS, y=counts.values,
                               marker=dict(color=[WQI_COLORS[c] for c in WQI_LABELS], cornerradius=4),
                               hovertemplate="%{x}: %{y:,} samples<extra></extra>"))
        return _style(fig, "Water Quality Index category", 340)
    ct = pd.crosstab(edf[by], edf["WQI_category"], normalize="index").reindex(columns=WQI_LABELS).fillna(0) * 100
    fig = go.Figure()
    for cat in WQI_LABELS:
        fig.add_bar(y=ct.index, x=ct[cat], name=cat, orientation="h",
                    marker=dict(color=WQI_COLORS[cat], line=dict(color="#fcfcfb", width=2)),
                    hovertemplate=f"%{{y}} · {cat}: %{{x:.1f}}%<extra></extra>")
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_xaxes(title="% of samples", ticksuffix="%", range=[0, 100])
    return _style(fig, "WQI category mix by source type", 360)


def monthly_safe_rate(edf: pd.DataFrame, by: Optional[str] = "source_type") -> go.Figure:
    if "year_month" not in edf.columns:
        return _style(go.Figure(), "No date column available")
    fig = go.Figure()
    if by and by in edf.columns:
        groups = [g for g in SOURCE_ORDER if g in edf[by].unique()] + \
                 [g for g in edf[by].unique() if g not in SOURCE_ORDER]
        for i, g in enumerate(groups):
            sub = (edf[edf[by] == g].groupby("year_month")["is_safe"].mean() * 100).rolling(3, min_periods=1).mean()
            fig.add_scatter(x=sub.index, y=sub.values, name=g, mode="lines",
                            line=dict(width=2, color=SOURCE_COLORS.get(g, SERIES[i % 8])),
                            hovertemplate=f"{g}<br>%{{x|%b %Y}}: %{{y:.0f}}% safe<extra></extra>")
    else:
        sub = (edf.groupby("year_month")["is_safe"].mean() * 100).rolling(3, min_periods=1).mean()
        fig.add_scatter(x=sub.index, y=sub.values, mode="lines", line=dict(width=2, color=SERIES[0]),
                        hovertemplate="%{x|%b %Y}: %{y:.0f}% safe<extra></extra>")
    fig.update_yaxes(title="% samples safe to drink", ticksuffix="%", range=[-2, 102])
    fig.update_layout(hovermode="x unified")
    return _style(fig, "Share of samples meeting drinking-water limits (3-month rolling)", 400)


# ---------------------------------------------------------------- locations
def station_map(summary: pd.DataFrame, color: str = "mean_WQI") -> go.Figure:
    s = summary.dropna(subset=["latitude", "longitude"]).copy()
    s["size"] = 8 + 22 * (s["pct_critical"] / 100)
    fig = px.scatter_map(
        s, lat="latitude", lon="longitude", color=color, size="size", size_max=26,
        color_continuous_scale=DIVERGING, range_color=[0, 150] if color == "mean_WQI" else None,
        hover_name="station_name",
        hover_data={"city": True, "source_type": True, "mean_WQI": ":.1f", "pct_safe": ":.0f",
                    "pct_critical": ":.0f", "main_issue": True, "latitude": False,
                    "longitude": False, "size": False},
        zoom=3.6, center=dict(lat=22.5, lon=80.5), map_style="carto-positron")
    fig.update_layout(coloraxis_colorbar=dict(title="Mean WQI", thickness=12))
    return _style(fig, "Monitoring stations - colour = mean WQI, size = % critical samples", 560)


def location_heatmap(matrix: pd.DataFrame, title: str = "Typical value as multiple of the limit") -> go.Figure:
    """Diverging heat-map on log2(value/limit): grey = at the limit, red = above, blue = below."""
    m = matrix.copy()
    m.columns = [STANDARDS[c].label.split(" (")[0] if c in STANDARDS else c for c in m.columns]
    z = np.log2(m.clip(lower=1 / 16, upper=16).astype(float))
    text = m.map(lambda v: "" if pd.isna(v) else (f"{v:.1f}×" if v < 10 else f"{v:.0f}×"))
    fig = go.Figure(go.Heatmap(
        z=z.values, x=list(m.columns), y=list(m.index), text=text.values, texttemplate="%{text}",
        textfont=dict(size=10), colorscale=DIVERGING, zmid=0, zmin=-4, zmax=4, xgap=2, ygap=2,
        customdata=m.values,
        hovertemplate="%{y}<br>%{x}: %{customdata:.2f}× permissible limit<extra></extra>",
        colorbar=dict(title="× limit", tickvals=[-4, -2, 0, 2, 4],
                      ticktext=["1/16", "1/4", "1 (limit)", "4", "16"], thickness=12)))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(side="top", tickangle=-35)
    return _style(fig, title, max(420, 26 * len(m) + 140))


def station_ranking(summary: pd.DataFrame, top: int = 24) -> go.Figure:
    s = summary.sort_values("pct_safe").head(top)
    fig = go.Figure(go.Bar(
        y=s["station_name"], x=s["pct_safe"], orientation="h",
        marker=dict(color=[SOURCE_COLORS.get(t, SERIES[0]) for t in s["source_type"]], cornerradius=4),
        customdata=s[["city", "source_type", "main_issue"]].values,
        text=[f"{v:.0f}%" for v in s["pct_safe"]], textposition="outside", cliponaxis=False,
        showlegend=False,
        hovertemplate="%{y} (%{customdata[0]})<br>%{customdata[1]}<br>Safe: %{x:.0f}%"
                      "<br>Main issue: %{customdata[2]}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(title="% of samples safe to drink", range=[0, 112], ticksuffix="%")
    for src in [x for x in SOURCE_ORDER if x in set(s["source_type"])]:
        fig.add_scatter(x=[None], y=[None], mode="markers", name=src,
                        marker=dict(size=10, symbol="square", color=SOURCE_COLORS[src]))
    return _style(fig, "Station ranking - share of samples safe to drink", max(420, 24 * len(s) + 120))


# ---------------------------------------------------------------- parameters
def parameter_distribution(edf: pd.DataFrame, param: str, by: Optional[str] = "source_type",
                           log_x: bool = False) -> go.Figure:
    s: Standard = STANDARDS[param]
    data = edf[edf[param].notna()]
    color_map = SOURCE_COLORS if by == "source_type" else None
    fig = px.histogram(data, x=param, color=by if by in data.columns else None, nbins=60,
                       color_discrete_map=color_map, opacity=0.85, log_x=log_x,
                       category_orders={"source_type": SOURCE_ORDER}, barmode="stack")
    fig.update_traces(marker_line_color="#fcfcfb", marker_line_width=0.5)
    for val, name, dash in [(s.acceptable, "Acceptable", "dot"), (s.permissible, "Permissible", "dash"),
                            (s.lower, "Minimum", "dash")]:
        if val is not None and val > 0 and not (name == "Permissible" and val == s.acceptable):
            fig.add_vline(x=val, line=dict(color=STATUS["CRITICAL"] if name != "Acceptable" else STATUS["HIGH"],
                                           width=2, dash=dash),
                          annotation_text=f"{name} {val:g}", annotation_font_color=INK2)
    fig.update_xaxes(title=_label(param))
    fig.update_yaxes(title="Samples")
    return _style(fig, f"Distribution of {s.label}", 400)


def parameter_box(edf: pd.DataFrame, param: str, by: str = "source_type") -> go.Figure:
    s = STANDARDS[param]
    order = [g for g in SOURCE_ORDER if g in edf[by].unique()] if by == "source_type" else None
    fig = px.box(edf, x=by, y=param, color=by, points="outliers",
                 color_discrete_map=SOURCE_COLORS if by == "source_type" else None,
                 category_orders={by: order} if order else None, log_y=param in ("E_coli",))
    if s.permissible:
        fig.add_hline(y=s.permissible, line=dict(color=STATUS["CRITICAL"], dash="dash", width=2),
                      annotation_text=f"Limit {s.permissible:g}")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title=_label(param))
    fig.update_xaxes(title=None)
    return _style(fig, f"{s.label} by {by.replace('_', ' ')}", 400)


def seasonal_box(edf: pd.DataFrame, param: str) -> go.Figure:
    order = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
    fig = px.box(edf, x="season", y=param, category_orders={"season": order},
                 color_discrete_sequence=[SERIES[0]], points=False, log_y=param == "E_coli")
    fig.update_yaxes(title=_label(param))
    fig.update_xaxes(title=None)
    return _style(fig, f"Seasonal pattern - {STANDARDS[param].label}", 360)


def exceedance_rate_bar(rates: pd.DataFrame) -> go.Figure:
    r = rates.sort_values("pct_above_permissible").copy()
    r["label"] = [l + (" (advisory)" if not STANDARDS[p].affects_safety else "")
                  for l, p in zip(r["label"], r["parameter"])]
    fig = go.Figure()
    fig.add_bar(y=r["label"], x=r["pct_above_permissible"], name="Above permissible (unsafe)",
                orientation="h", marker=dict(color=STATUS["CRITICAL"], cornerradius=4),
                hovertemplate="%{y}: %{x:.1f}% above permissible<extra></extra>")
    fig.add_bar(y=r["label"], x=r["pct_above_acceptable"] - r["pct_above_permissible"],
                name="Above acceptable only", orientation="h",
                marker=dict(color=STATUS["MODERATE"], cornerradius=4, line=dict(color="#fcfcfb", width=2)),
                hovertemplate="%{y}: %{x:.1f}% above acceptable only<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="% of tested samples", ticksuffix="%")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _style(fig, "Limit exceedance rate by parameter", max(380, 28 * len(r) + 120))


def correlation_heatmap(edf: pd.DataFrame, params) -> go.Figure:
    c = edf[params].corr(method="spearman")
    labels = [STANDARDS[p].label.split(" (")[0] for p in c.columns]
    fig = go.Figure(go.Heatmap(z=c.values, x=labels, y=labels, zmin=-1, zmax=1, zmid=0,
                               colorscale=DIVERGING, xgap=2, ygap=2, text=np.round(c.values, 2),
                               texttemplate="%{text}", textfont=dict(size=9),
                               hovertemplate="%{y} vs %{x}: ρ = %{z:.2f}<extra></extra>",
                               colorbar=dict(title="ρ", thickness=12)))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(tickangle=-40)
    return _style(fig, "Spearman correlation between parameters", 560)


# ---------------------------------------------------------------- time series
def station_timeseries(edf: pd.DataFrame, station_ids, param: str,
                       anomalies: Optional[pd.DataFrame] = None) -> go.Figure:
    s = STANDARDS[param]
    fig = go.Figure()
    for i, sid in enumerate(station_ids[:8]):
        sub = edf[edf["station_id"] == sid].sort_values("sample_date")
        name = sub["station_name"].iloc[0] if "station_name" in sub and len(sub) else sid
        fig.add_scatter(x=sub["sample_date"], y=sub[param], mode="lines+markers", name=name,
                        line=dict(width=2, color=SERIES[i]), marker=dict(size=6),
                        hovertemplate=f"{name}<br>%{{x|%d %b %Y}}: %{{y:.3g}} {s.unit}<extra></extra>")
        if anomalies is not None:
            ev = sub[anomalies.loc[sub.index, "anomaly_flag"]]
            if len(ev):
                fig.add_scatter(x=ev["sample_date"], y=ev[param], mode="markers",
                                name=f"{name} - event", showlegend=i == 0,
                                legendgroup="events",
                                marker=dict(size=13, symbol="x-thin-open", color=STATUS["CRITICAL"],
                                            line=dict(width=3, color=STATUS["CRITICAL"])),
                                hovertemplate="Contamination event<br>%{x|%d %b %Y}: %{y:.3g}<extra></extra>")
    if s.permissible:
        fig.add_hline(y=s.permissible, line=dict(color=STATUS["CRITICAL"], dash="dash", width=2),
                      annotation_text=f"Permissible {s.permissible:g}")
    if s.acceptable and s.acceptable != s.permissible:
        fig.add_hline(y=s.acceptable, line=dict(color=STATUS["HIGH"], dash="dot", width=2),
                      annotation_text=f"Acceptable {s.acceptable:g}")
    if s.lower:
        fig.add_hline(y=s.lower, line=dict(color=STATUS["CRITICAL"], dash="dash", width=2),
                      annotation_text=f"Minimum {s.lower:g}")
    fig.update_yaxes(title=_label(param), type="log" if param == "E_coli" else None)
    fig.update_layout(hovermode="closest")
    return _style(fig, f"{s.label} over time", 440)


def trend_summary_bar(trends: pd.DataFrame) -> go.Figure:
    t = trends[trends["parameter"] != "WQI"]
    ct = pd.crosstab(t["parameter"], t["direction"]).reindex(
        columns=["Deteriorating", "Improving"], fill_value=0)
    ct = ct[(ct.sum(axis=1) > 0)].sort_values("Deteriorating")
    ct.index = [STANDARDS[p].label.split(" (")[0] for p in ct.index]
    fig = go.Figure()
    fig.add_bar(y=ct.index, x=ct["Deteriorating"], name="Deteriorating", orientation="h",
                marker=dict(color=STATUS["CRITICAL"], cornerradius=4))
    fig.add_bar(y=ct.index, x=ct["Improving"], name="Improving", orientation="h",
                marker=dict(color=SERIES[0], cornerradius=4))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Number of stations with a significant trend (p < 0.05)", dtick=1)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _style(fig, "Long-term trends by parameter", max(360, 34 * len(ct) + 120))


# ---------------------------------------------------------------- contamination
def anomaly_timeline(edf: pd.DataFrame, anomalies: pd.DataFrame) -> go.Figure:
    ev = edf[anomalies["anomaly_flag"]].join(anomalies[["probable_source", "jumped_params", "max_robust_z"]])
    sources = list(ev["probable_source"].value_counts().index)
    fig = go.Figure()
    for i, src in enumerate(sources[:8]):
        sub = ev[ev["probable_source"] == src]
        fig.add_scatter(x=sub["sample_date"], y=sub["station_name"], mode="markers", name=src,
                        marker=dict(size=np.clip(sub["max_robust_z"], 8, 22), color=SERIES[i],
                                    line=dict(color="#fcfcfb", width=2)),
                        customdata=sub[["jumped_params", "max_robust_z", "sample_id"]].values,
                        hovertemplate="%{y}<br>%{x|%d %b %Y}<br>" + src +
                                      "<br>Jumped: %{customdata[0]}<br>Max z: %{customdata[1]}"
                                      "<br>%{customdata[2]}<extra></extra>")
    fig.update_yaxes(gridcolor=GRID, categoryorder="total ascending")
    return _style(fig, "Detected contamination events (size = severity of the jump)",
                  max(420, 24 * ev["station_name"].nunique() + 140))


def cluster_profile_heatmap(centers: pd.DataFrame) -> go.Figure:
    c = centers.copy()
    c.columns = [STANDARDS[p].label.split(" (")[0] for p in c.columns]
    fig = go.Figure(go.Heatmap(z=c.values, x=list(c.columns), y=list(c.index), colorscale=DIVERGING,
                               zmid=0, zmin=-2.5, zmax=2.5, xgap=2, ygap=2,
                               text=np.round(c.values, 1), texttemplate="%{text}", textfont=dict(size=10),
                               hovertemplate="%{y}<br>%{x}: z = %{z:.2f}<extra></extra>",
                               colorbar=dict(title="z-score", thickness=12)))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(side="top", tickangle=-35)
    return _style(fig, "Contamination archetypes - cluster centroids (standardised)", 420)


# ---------------------------------------------------------------- model
def model_comparison(cv_results: Dict[str, dict]) -> go.Figure:
    names = list(cv_results)
    fig = go.Figure()
    fig.add_bar(x=names, y=[cv_results[n]["roc_auc"] for n in names], name="ROC-AUC",
                marker=dict(color=SERIES[0], cornerradius=4))
    fig.add_bar(x=names, y=[cv_results[n]["pr_auc"] for n in names], name="PR-AUC",
                marker=dict(color=SERIES[1], cornerradius=4))
    fig.update_layout(barmode="group", bargap=0.35)
    fig.update_yaxes(range=[0, 1.05], title="5-fold CV score")
    return _style(fig, "Model comparison (cross-validation)", 360)


def roc_curve_fig(roc: dict, auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dot", width=1),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=SERIES[0], width=2),
                    name=f"Test ROC (AUC {auc:.3f})",
                    hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>")
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    return _style(fig, "ROC curve - held-out test set", 360)


def feature_importance_fig(imp: pd.DataFrame, top: int = 12) -> go.Figure:
    d = imp.head(top).iloc[::-1]
    labels = [STANDARDS[f].label.split(" (")[0] if f in STANDARDS else f for f in d["feature"]]
    fig = go.Figure(go.Bar(x=d["importance"], y=labels, orientation="h",
                           error_x=dict(type="data", array=d["std"], color=MUTED, thickness=1),
                           marker=dict(color=SERIES[0], cornerradius=4),
                           hovertemplate="%{y}: %{x:.4f} drop in ROC-AUC<extra></extra>"))
    fig.update_xaxes(title="Permutation importance (drop in ROC-AUC)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _style(fig, "What drives the model's potability prediction", 380)


def confusion_fig(cm: dict) -> go.Figure:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Pred: not potable", "Pred: potable"],
                               y=["True: not potable", "True: potable"], colorscale=SEQUENTIAL,
                               showscale=False, text=z, texttemplate="%{text}", textfont=dict(size=18),
                               xgap=3, ygap=3, hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _style(fig, "Confusion matrix (tuned threshold)", 330)


def wqi_gauge(value: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number=dict(font=dict(size=40, color=INK)),
        gauge=dict(axis=dict(range=[0, 200], tickcolor=MUTED), bar=dict(color=INK, thickness=0.25),
                   steps=[dict(range=[0, 25], color=WQI_COLORS["Excellent"]),
                          dict(range=[25, 50], color=WQI_COLORS["Good"]),
                          dict(range=[50, 75], color=WQI_COLORS["Poor"]),
                          dict(range=[75, 100], color=WQI_COLORS["Very Poor"]),
                          dict(range=[100, 200], color=WQI_COLORS["Unsuitable"])])))
    return _style(fig, "Water Quality Index", 260)
