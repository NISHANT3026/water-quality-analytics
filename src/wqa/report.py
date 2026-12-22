"""Self-contained HTML assessment report (single file, opens offline, shareable)."""
from __future__ import annotations

import html
from datetime import datetime
from typing import Optional

import pandas as pd
import plotly.io as pio

from . import viz
from .compliance import exceedance_rates
from .data_loader import parameter_columns

CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--bg:#f9f9f7;--card:#fcfcfb;
--good:#0ca30c;--warn:#fab219;--serious:#ec835a;--crit:#d03b3b;--blue:#2a78d6}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;
background:var(--bg);color:var(--ink2);line-height:1.55}
header{background:#0d366b;color:#fff;padding:40px 6vw 32px}header h1{margin:0 0 6px;font-size:30px;color:#fff}
header p{margin:0;opacity:.85}main{padding:28px 6vw 60px;max-width:1500px;margin:auto}
h2{color:var(--ink);font-size:22px;margin:44px 0 6px;padding-top:8px;border-top:1px solid var(--line)}
h2+p.lead{margin-top:0}.lead{color:var(--ink2);max-width:900px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:22px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.kpi .v{font-size:30px;color:var(--ink);font-weight:600}.kpi .l{font-size:13px;color:var(--muted)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:18px}
.card{min-width:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:14px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th{text-align:left;color:var(--ink);border-bottom:2px solid var(--line);padding:7px 8px;white-space:nowrap}
td{border-bottom:1px solid var(--line);padding:6px 8px}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600;color:#fff}
.b-LOW{background:var(--good)}.b-MODERATE{background:var(--warn);color:#0b0b0b}.b-HIGH{background:var(--serious)}
.b-CRITICAL{background:var(--crit)}.note{font-size:13px;color:var(--muted)}
.sdg{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:14px}
.sdg div{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--blue);border-radius:8px;padding:14px}
.sdg b{color:var(--ink)}ul{margin:6px 0}@media(max-width:650px){.card:has(.plotly-graph-div)>div{min-width:540px}header h1{font-size:25px}}
"""

ICON = {"LOW": "✓", "MODERATE": "!", "HIGH": "▲", "CRITICAL": "✕"}


def _fig(fig, first=False):
    return f'<div class="card">{pio.to_html(fig, full_html=False, include_plotlyjs="inline" if first else False, default_width="100%", default_height=f"{fig.layout.height or 420}px", config={"displaylogo": False, "responsive": True})}</div>'


def _table(df: pd.DataFrame, max_rows: int = 25, risk_col: Optional[str] = None) -> str:
    d = df.head(max_rows).copy()
    if risk_col and risk_col in d:
        d[risk_col] = d[risk_col].astype(str).map(
            lambda r: f'<span class="badge b-{r}">{ICON.get(r, "")} {r}</span>' if r in ICON else r)
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:,.3g}" if abs(v) < 1 else f"{v:,.1f}")
    return '<div class="card">' + d.to_html(index=False, escape=False, border=0) + "</div>"


def build_report(edf: pd.DataFrame, summary: pd.DataFrame, trends: pd.DataFrame,
                 anomalies: pd.DataFrame, assign: pd.DataFrame, centers: pd.DataFrame,
                 model=None, anomaly_metrics: Optional[dict] = None, dq: Optional[dict] = None,
                 title: str = "Water Quality Assessment & Safe Drinking Water Analytics") -> str:
    params = parameter_columns(edf)
    rates = exceedance_rates(edf)
    n, safe = len(edf), edf["is_safe"].mean() * 100
    crit = (edf["risk_level"] == "CRITICAL").sum()
    has_loc = not summary.empty
    period = ""
    if "sample_date" in edf:
        period = f'{edf["sample_date"].min():%b %Y} – {edf["sample_date"].max():%b %Y}'

    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>",
             f"<header><h1>{html.escape(title)}</h1><p>{n:,} samples"
             + (f" · {summary.shape[0]} monitoring stations" if has_loc else "")
             + (f" · {period}" if period else "")
             + f" · Standards: BIS IS 10500:2012 / WHO · Generated {datetime.now():%d %b %Y %H:%M}</p></header><main>"]

    # ---------------- KPIs
    kpis = [(f"{n:,}", "Samples analysed"), (f"{safe:.1f}%", "Samples safe to drink"),
            (f"{crit:,}", "Critical health-risk samples"), (f"{edf['WQI'].median():.0f}", "Median WQI (lower = better)")]
    if has_loc:
        kpis.append((f"{(summary['pct_safe'] < 50).sum()} / {len(summary)}", "Stations failing most of the time"))
    if anomalies is not None:
        kpis.append((f"{int(anomalies['anomaly_flag'].sum())}", "Contamination events detected"))
    parts.append('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in kpis) + "</div>")

    # ---------------- key findings
    findings = []
    from .standards import STANDARDS
    safety_rates = rates[[STANDARDS[p].affects_safety for p in rates["parameter"]]]
    if len(safety_rates):
        top = safety_rates.iloc[0]
        findings.append(f"<b>{top['label']}</b> is the most frequently breached parameter "
                        f"({top['pct_above_permissible']:.0f}% of tested samples above the permissible limit).")
    if has_loc:
        worst = summary.iloc[0]
        best = summary.sort_values("risk_score").iloc[0]
        findings.append(f"Highest-risk location: <b>{html.escape(str(worst['station_name']))}</b> "
                        f"({worst['city']}) — {worst['pct_safe']:.0f}% safe, main issue {worst['main_issue']}.")
        findings.append(f"Best-performing location: <b>{html.escape(str(best['station_name']))}</b> "
                        f"({best['pct_safe']:.0f}% safe).")
        by_src = edf.groupby("source_type")["is_safe"].mean().sort_values() * 100
        findings.append("Safe-sample rate by source: " + ", ".join(f"{k} {v:.0f}%" for k, v in by_src.items()) + ".")
    if trends is not None and len(trends):
        det = trends[(trends["direction"] == "Deteriorating") & (trends["parameter"] != "WQI")]
        if len(det):
            findings.append(f"{det['station_id'].nunique()} stations show a statistically significant "
                            f"deteriorating trend in at least one parameter (Mann-Kendall, p &lt; 0.05).")
    if model is not None:
        m = model.metrics
        findings.append(f"ML model ({model.model_name}) predicts potability with ROC-AUC {m['roc_auc']:.2f}; "
                        f"its threshold is tuned so only {100 * m['false_safe_rate']:.1f}% of unsafe test samples are called potable.")
    parts.append("<h2>Key findings</h2><ul>" + "".join(f"<li>{f}</li>" for f in findings) + "</ul>")

    first = True
    parts.append("<h2>1 · Overall water safety</h2><p class='lead'>Each sample is checked against BIS/WHO limits. "
                 "Risk is CRITICAL when a toxic or pathogenic parameter (E. coli, arsenic, lead, nitrate, fluoride, THMs) "
                 "exceeds its limit.</p><div class='grid2'>")
    parts.append(_fig(viz.risk_distribution(edf), first)); first = False
    parts.append(_fig(viz.wqi_category_bar(edf)) + "</div>")
    if "year_month" in edf:
        parts.append(_fig(viz.monthly_safe_rate(edf)))

    if has_loc:
        parts.append("<h2>2 · Location analytics</h2><p class='lead'>Where is the water unsafe, and why? "
                     "The heat-map shows each station's typical value as a multiple of the permissible limit "
                     "(grey = at the limit, red = above, blue = comfortably below).</p>")
        parts.append(_fig(viz.station_map(summary)))
        from .analytics import location_parameter_matrix
        parts.append(_fig(viz.location_heatmap(location_parameter_matrix(edf))))
        parts.append(_fig(viz.station_ranking(summary)))
        cols = ["station_name", "city", "state", "source_type", "samples", "mean_WQI", "pct_safe",
                "pct_critical", "main_issue", "latest_risk"]
        parts.append(_table(summary[[c for c in cols if c in summary]], 30, "latest_risk"))

    parts.append("<h2>3 · Parameter analysis &amp; threshold compliance</h2>")
    parts.append(_fig(viz.exceedance_rate_bar(rates)))
    parts.append("<div class='grid2'>")
    for p in [x for x in ["Turbidity", "Fluoride", "Nitrate", "Solids"] if x in params][:4]:
        parts.append(_fig(viz.parameter_box(edf, p) if "source_type" in edf else viz.parameter_distribution(edf, p, None)))
    parts.append("</div>")
    parts.append(_fig(viz.correlation_heatmap(edf, params)))

    if trends is not None and len(trends):
        parts.append("<h2>4 · Trends over time</h2><p class='lead'>Mann-Kendall trend test with Theil-Sen slope on monthly medians.</p>")
        parts.append(_fig(viz.trend_summary_bar(trends)))
        det = trends[trends["direction"] != "No significant trend"].head(20)
        parts.append(_table(det[["station_name", "parameter", "direction", "kendall_tau", "p_value",
                                 "pct_change_over_period"]], 20))

    if anomalies is not None and anomalies["anomaly_flag"].any():
        parts.append("<h2>5 · Contamination pattern intelligence</h2><p class='lead'>Events are sudden jumps against a "
                     "station's own baseline (robust z-score) confirmed by an Isolation Forest; the jumped parameters are "
                     "matched to pollution signatures to suggest a probable source.</p>")
        if has_loc and "station_name" in edf:
            parts.append(_fig(viz.anomaly_timeline(edf, anomalies)))
        if anomaly_metrics:
            parts.append(f"<p class='note'>Validation against injected ground-truth events: precision "
                         f"{anomaly_metrics['precision']:.2f}, recall {anomaly_metrics['recall']:.2f} "
                         f"({anomaly_metrics['true_positives']}/{anomaly_metrics['true_events']} events found).</p>")
        if centers is not None and len(centers):
            parts.append(_fig(viz.cluster_profile_heatmap(centers)))
            parts.append(_table(assign[["station_name", "city", "source_type", "cluster_profile"]]
                                .sort_values("cluster_profile"), 40))

    if model is not None:
        parts.append("<h2>6 · Predictive model</h2><p class='lead'>Advisory only — the regulatory rule engine always has the "
                     "final say; the model is used to prioritise re-sampling and flag borderline water.</p><div class='grid2'>")
        parts.append(_fig(viz.model_comparison(model.cv_results)))
        parts.append(_fig(viz.roc_curve_fig(model.roc, model.metrics["roc_auc"])))
        parts.append(_fig(viz.feature_importance_fig(model.importance)))
        parts.append(_fig(viz.confusion_fig(model.metrics["confusion_matrix"])) + "</div>")
        mt = {k: v for k, v in model.metrics.items() if not isinstance(v, dict)}
        parts.append(_table(pd.DataFrame([mt])))

    parts.append("""<h2>7 · Sustainable Development Goal alignment</h2><div class="sdg">
<div><b>SDG 6 · Clean Water &amp; Sanitation</b><br>Indicator 6.1.1 (safely managed drinking water) → share of samples
meeting BIS limits; 6.3.2 (good ambient water quality) → WQI categories and dissolved-oxygen compliance of rivers/lakes.</div>
<div><b>SDG 3 · Good Health &amp; Well-being</b><br>Target 3.9 (deaths/illness from hazardous chemicals and water contamination)
→ CRITICAL-risk tracking of E. coli, arsenic, fluoride, nitrate, lead and THMs.</div>
<div><b>SDG 14 · Life Below Water</b><br>Target 14.1 (reduce marine pollution, incl. nutrients) → estuary/coastal stations,
nitrate loads and low dissolved oxygen at river mouths.</div></div>""")

    if dq:
        parts.append("<h2>Data quality</h2>" + _table(pd.DataFrame(
            [{"parameter": k, "missing_%": v} for k, v in dq.get("missing_pct", {}).items()]), 30))
        if dq.get("warnings"):
            parts.append("<ul class='note'>" + "".join(f"<li>{html.escape(w)}</li>" for w in dq["warnings"]) + "</ul>")
    parts.append("<p class='note'>Methodology: compliance vs BIS IS 10500:2012/WHO; WQI = weighted arithmetic index "
                 "(Brown 1972); trends = Mann-Kendall + Theil-Sen; events = robust z + Isolation Forest; "
                 "archetypes = K-Means (silhouette-selected k).</p></main></body></html>")
    return "".join(parts)
