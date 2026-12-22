"""
Water Quality Assessment & Safe Drinking Water Analytics - interactive dashboard.

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wqa import viz  # noqa: E402
from wqa.analytics import (anomaly_detection_metrics, cluster_locations, detect_anomalies, enrich,  # noqa: E402
                           location_parameter_matrix, station_summary, trend_analysis)
from wqa.compliance import RISK_ORDER, assess_compliance, exceedance_rates, violation_log  # noqa: E402
from wqa.data_loader import load_dataset, parameter_columns, prepare, read_any  # noqa: E402
from wqa.models import PotabilityModel, final_verdict  # noqa: E402
from wqa.report import build_report  # noqa: E402
from wqa.standards import ALL_PARAMETERS, STANDARDS, standards_table  # noqa: E402
from wqa.wqi import compute_wqi, wqi_weights  # noqa: E402

st.set_page_config(page_title="Water Quality Analytics", page_icon="💧", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1500px}
div[data-testid="stMetric"]{background:#fcfcfb;border:1px solid #e1e0d9;border-radius:10px;padding:12px 16px}
div[data-testid="stMetricLabel"] p{color:#898781}
.verdict{padding:16px 20px;border-radius:10px;font-size:20px;font-weight:600;color:#fff;margin:6px 0 14px}
.v-safe{background:#0ca30c}.v-unsafe{background:#d03b3b}.v-review{background:#fab219;color:#0b0b0b}
</style>""", unsafe_allow_html=True)

MODEL_DIR = ROOT / "outputs" / "models"


# ============================================================ data & model (cached)
@st.cache_data(show_spinner="Loading and assessing data…")
def get_data(file_bytes: bytes | None, file_name: str | None):
    if file_bytes is None:
        df, dq = load_dataset(os.environ.get("WQA_DATA") or None)   # WQA_DATA = default dataset path
    else:
        buf = io.BytesIO(file_bytes)
        buf.name = file_name
        df, dq = prepare(read_any(buf))
    edf = enrich(df)
    return edf, dq.as_dict()


@st.cache_data(show_spinner="Detecting contamination events…")
def get_anomalies(edf: pd.DataFrame):
    return detect_anomalies(edf)


@st.cache_data(show_spinner="Running trend tests…")
def get_trends(edf: pd.DataFrame):
    return trend_analysis(edf)


@st.cache_data(show_spinner="Clustering locations…")
def get_clusters(edf: pd.DataFrame):
    return cluster_locations(edf)


@st.cache_resource(show_spinner="Training potability model (one-off, ~30 s)…")
def get_model(_edf: pd.DataFrame, key: str):
    if key == "bundled" and (MODEL_DIR / "potability_model.joblib").exists():
        try:
            return PotabilityModel.load(MODEL_DIR)
        except Exception:
            pass
    if "Potability" not in _edf.columns:
        return None
    m = PotabilityModel.train(_edf, verbose=False)
    if key == "bundled":
        m.save(MODEL_DIR)
    return m


# ============================================================ sidebar
st.sidebar.title("💧 Water Quality Analytics")
st.sidebar.caption("BIS IS 10500:2012 · WHO · SDG 6 / 3 / 14")
up = st.sidebar.file_uploader("Upload your own data (CSV / Excel)", type=["csv", "xlsx", "xls"],
                              help="Kaggle water_potability.csv or any file with columns like "
                                   "ph, Hardness, Solids/TDS, Turbidity… Optional: station_id, "
                                   "latitude, longitude, sample_date.")
try:
    edf_all, dq = get_data(up.getvalue() if up else None, up.name if up else None)
except Exception as e:  # pragma: no cover - user feedback
    st.error(f"Could not read that file: {e}")
    st.stop()

has_loc, has_time = dq["has_locations"], dq["has_time"]
params_all = parameter_columns(edf_all)

st.sidebar.markdown("### Filters")
edf = edf_all
if has_time:
    dmin, dmax = edf["sample_date"].min().date(), edf["sample_date"].max().date()
    dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    if isinstance(dr, (list, tuple)) and len(dr) == 2:
        edf = edf[(edf["sample_date"].dt.date >= dr[0]) & (edf["sample_date"].dt.date <= dr[1])]
for col, label in [("state", "State"), ("source_type", "Source type")]:
    if col in edf.columns:
        opts = sorted(edf_all[col].dropna().unique())
        sel = st.sidebar.multiselect(label, opts, placeholder="All")
        if sel:
            edf = edf[edf[col].isin(sel)]
if "station_name" in edf.columns:
    sel = st.sidebar.multiselect("Station", sorted(edf["station_name"].unique()), placeholder="All")
    if sel:
        edf = edf[edf["station_name"].isin(sel)]
risk_sel = st.sidebar.multiselect("Risk level", RISK_ORDER, placeholder="All")
if risk_sel:
    edf = edf[edf["risk_level"].astype(str).isin(risk_sel)]

if edf.empty:
    st.warning("No samples match the current filters.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption(f"Dataset: **{dq['dataset_kind']}** · {len(edf_all):,} rows · "
                   f"{len(params_all)} parameters")
for w in dq["warnings"]:
    st.sidebar.warning(w, icon="⚠️")

model_key = up.name if up else (os.environ.get("WQA_DATA") or "bundled")
anoms_all = get_anomalies(edf_all)
anoms = anoms_all.loc[edf.index]
summary = station_summary(edf) if has_loc else pd.DataFrame()

# ============================================================ header & KPIs
st.title("Water Quality Assessment & Safe Drinking Water Analytics")
st.caption("Is the water safe, where is it unsafe, why, and is it getting better or worse?")

k = st.columns(6)
k[0].metric("Samples", f"{len(edf):,}")
k[1].metric("Safe to drink", f"{edf['is_safe'].mean():.1%}")
k[2].metric("Critical-risk samples", f"{(edf['risk_level'] == 'CRITICAL').sum():,}")
k[3].metric("Median WQI", f"{edf['WQI'].median():.0f}", help="Weighted arithmetic WQI; lower is better. "
            "0-25 Excellent, 26-50 Good, 51-75 Poor, 76-100 Very poor, >100 Unsuitable")
k[4].metric("Stations", f"{edf['station_id'].nunique()}" if has_loc else "—")
k[5].metric("Contamination events", f"{int(anoms['anomaly_flag'].sum())}")

tabs = st.tabs(["📊 Overview", "🗺️ Locations", "🧪 Parameters", "🚨 Compliance & Alerts",
                "📈 Trends", "🔬 Contamination Intelligence", "🤖 Test a Sample / Model",
                "🌍 SDG Impact", "📘 Standards & Method"])

# ------------------------------------------------------------ Overview
with tabs[0]:
    c1, c2 = st.columns([1, 1.3])
    c1.plotly_chart(viz.risk_distribution(edf), width="stretch")
    c2.plotly_chart(viz.wqi_category_bar(edf, "source_type" if "source_type" in edf else None),
                    width="stretch")
    if has_time:
        st.plotly_chart(viz.monthly_safe_rate(edf, "source_type" if "source_type" in edf else None),
                        width="stretch")
    if has_loc and len(summary):
        st.subheader("Priority locations")
        st.caption("Ranked by risk score = 0.6 × % unsafe + 0.4 × % critical")
        st.dataframe(summary[["station_name", "city", "state", "source_type", "samples", "mean_WQI",
                              "pct_safe", "pct_critical", "main_issue", "latest_risk"]].head(10),
                     hide_index=True, width="stretch",
                     column_config={"pct_safe": st.column_config.ProgressColumn("% safe", min_value=0,
                                                                                max_value=100, format="%.0f%%"),
                                    "pct_critical": st.column_config.NumberColumn("% critical", format="%.0f%%")})

# ------------------------------------------------------------ Locations
with tabs[1]:
    if not has_loc:
        st.info("This dataset has no station / latitude / longitude columns, so location analytics are "
                "unavailable. Add `station_id`, `latitude`, `longitude` columns to enable them.")
    else:
        st.plotly_chart(viz.station_map(summary), width="stretch")
        grp = st.radio("Heat-map rows", ["station_name", "city", "state", "source_type"], horizontal=True,
                       format_func=lambda s: s.replace("_", " ").title())
        stat = st.radio("Statistic", ["median", "mean", "max"], horizontal=True)
        st.plotly_chart(viz.location_heatmap(location_parameter_matrix(edf, grp, stat=stat),
                                             f"Location-wise heat-map — {stat} value as multiple of permissible limit"),
                        width="stretch")
        st.plotly_chart(viz.station_ranking(summary), width="stretch")
        st.dataframe(summary, hide_index=True, width="stretch")

# ------------------------------------------------------------ Parameters
with tabs[2]:
    c1, c2 = st.columns([1, 3])
    p = c1.selectbox("Parameter", params_all, format_func=lambda x: STANDARDS[x].label)
    s = STANDARDS[p]
    c1.markdown(f"**Unit:** {s.unit or '—'}  \n**Acceptable:** {s.acceptable}  \n"
                f"**Permissible:** {s.permissible}  \n" + (f"**Minimum:** {s.lower}  \n" if s.lower else "") +
                f"**Source:** {s.source}  \n{s.note}")
    desc = edf[p].describe(percentiles=[.05, .5, .95]).round(3)
    c1.dataframe(desc, width="stretch")
    logx = c1.checkbox("Log scale", value=p in ("E_coli", "Turbidity", "Arsenic", "Lead"))
    c2.plotly_chart(viz.parameter_distribution(edf, p, "source_type" if "source_type" in edf else None, logx),
                    width="stretch")
    c3, c4 = st.columns(2)
    if "source_type" in edf:
        c3.plotly_chart(viz.parameter_box(edf, p), width="stretch")
    if has_time:
        c4.plotly_chart(viz.seasonal_box(edf, p), width="stretch")
    st.plotly_chart(viz.correlation_heatmap(edf, params_all), width="stretch")

    if has_loc:
        st.subheader("Compare samples / locations")
        cc = st.columns(2)
        a = cc[0].selectbox("Location A", sorted(edf["station_name"].unique()), index=0)
        b = cc[1].selectbox("Location B", sorted(edf["station_name"].unique()), index=1)
        comp = edf[edf["station_name"].isin([a, b])].groupby("station_name")[params_all].median().T
        comp["Permissible"] = [STANDARDS[x].permissible for x in comp.index]
        comp.index = [STANDARDS[x].label for x in comp.index]
        st.dataframe(comp.round(3), width="stretch")

# ------------------------------------------------------------ Compliance & Alerts
with tabs[3]:
    rates = exceedance_rates(edf)
    st.plotly_chart(viz.exceedance_rate_bar(rates), width="stretch")
    vlog = violation_log(edf)
    st.subheader(f"Alert log — {len(vlog):,} limit breaches")
    f1, f2, f3 = st.columns(3)
    sev = f1.multiselect("Severity", ["CRITICAL", "HIGH", "MODERATE", "ADVISORY"], default=["CRITICAL", "HIGH"])
    prm = f2.multiselect("Parameter", sorted(vlog["parameter"].unique()) if len(vlog) else [])
    min_ratio = f3.slider("Minimum × limit", 0.0, 10.0, 0.0, 0.5)
    v = vlog[vlog["severity"].isin(sev)] if sev else vlog
    if prm:
        v = v[v["parameter"].isin(prm)]
    v = v[v["exceedance_ratio"].fillna(0) >= min_ratio]
    st.dataframe(v, hide_index=True, width="stretch", height=420)
    st.download_button("⬇️ Download alert log (CSV)", v.to_csv(index=False).encode(), "alert_log.csv", "text/csv")

    if has_loc and has_time:
        st.subheader("Latest status per station")
        latest = edf.sort_values("sample_date").groupby("station_id").tail(1)
        st.dataframe(latest[["station_name", "city", "sample_date", "risk_level", "WQI", "violations"]]
                     .sort_values("risk_level", ascending=False), hide_index=True, width="stretch")

# ------------------------------------------------------------ Trends
with tabs[4]:
    if not (has_loc and has_time):
        st.info("Trend analysis needs `station_id` and `sample_date` columns.")
    else:
        trends = get_trends(edf_all)
        trends_f = trends[trends["station_id"].isin(edf["station_id"].unique())]
        st.plotly_chart(viz.trend_summary_bar(trends_f), width="stretch")
        c1, c2 = st.columns([1, 3])
        tp = c1.selectbox("Parameter ", params_all + [], format_func=lambda x: STANDARDS[x].label, key="tp")
        st_names = edf.groupby("station_id")["station_name"].first()
        default = list(trends_f[(trends_f["parameter"] == tp) & (trends_f["direction"] != "No significant trend")]
                       ["station_id"].head(3)) or list(st_names.index[:2])
        chosen = c1.multiselect("Stations (max 8)", list(st_names.index), default=default,
                                format_func=lambda x: st_names.get(x, x), max_selections=8)
        if chosen:
            c2.plotly_chart(viz.station_timeseries(edf, chosen, tp, anoms), width="stretch")
        st.subheader("Significant trends (Mann-Kendall p < 0.05)")
        st.dataframe(trends_f[trends_f["direction"] != "No significant trend"], hide_index=True,
                     width="stretch")

# ------------------------------------------------------------ Contamination
with tabs[5]:
    am = anomaly_detection_metrics(edf_all, anoms_all)
    st.markdown("Sudden jumps against each station's **own baseline** (robust z-score on log scale) are combined "
                "with a multivariate **Isolation Forest**. The parameters that jumped are matched against pollution "
                "signatures (sewage, industrial, disinfection fault, geogenic, agricultural, salinity).")
    if am:
        m = st.columns(4)
        m[0].metric("Injected test events", am["true_events"])
        m[1].metric("Detected", am["true_positives"])
        m[2].metric("Precision", f"{am['precision']:.2f}")
        m[3].metric("Recall", f"{am['recall']:.2f}")
    ev = edf[anoms["anomaly_flag"]]
    if len(ev) and has_loc:
        st.plotly_chart(viz.anomaly_timeline(edf, anoms), width="stretch")
    cols = [c for c in ["sample_id", "station_name", "city", "sample_date"] if c in edf]
    st.dataframe(ev[cols].join(anoms.loc[ev.index, ["probable_source", "jumped_params", "max_robust_z",
                                                    "isolation_score"]]).sort_values("max_robust_z", ascending=False),
                 hide_index=True, width="stretch")
    if has_loc:
        assign, centers = get_clusters(edf_all)
        if len(centers):
            st.subheader(f"Contamination archetypes (k = {centers.attrs.get('k')}, "
                         f"silhouette = {centers.attrs.get('silhouette')})")
            st.plotly_chart(viz.cluster_profile_heatmap(centers), width="stretch")
            st.dataframe(assign.sort_values("cluster_profile")[["station_name", "city", "source_type",
                                                                 "cluster_profile"]],
                         hide_index=True, width="stretch")

# ------------------------------------------------------------ Predict
with tabs[6]:
    model = get_model(edf_all, model_key)
    st.subheader("Test a water sample")
    st.caption("Enter lab results. Leave a field blank if the test was not run. The rule engine (BIS/WHO) gives the "
               "regulatory verdict; the ML model adds an advisory probability.")
    defaults = {"ph": 7.2, "Hardness": 180.0, "Solids": 420.0, "Chloramines": 2.0, "Sulfate": 150.0,
                "Conductivity": 450.0, "Organic_carbon": 1.8, "Trihalomethanes": 45.0, "Turbidity": 0.8,
                "Nitrate": 20.0, "Fluoride": 0.6, "Arsenic": 0.002, "Lead": 0.003, "E_coli": 0.0,
                "Dissolved_oxygen": None}
    with st.form("sample"):
        cols = st.columns(5)
        vals = {}
        for i, prm in enumerate(ALL_PARAMETERS):
            s = STANDARDS[prm]
            vals[prm] = cols[i % 5].number_input(f"{s.label} {f'({s.unit})' if s.unit else ''}",
                                                 value=defaults.get(prm), min_value=0.0, format="%.4g",
                                                 help=f"Acceptable {s.acceptable} · Permissible {s.permissible}"
                                                      + (f" · Min {s.lower}" if s.lower else ""))
        submitted = st.form_submit_button("Assess sample", type="primary")
    if submitted:
        one = pd.DataFrame([{k_: (np.nan if v_ is None else v_) for k_, v_ in vals.items()}])
        comp = assess_compliance(one)
        w = compute_wqi(one)
        mlp = model.predict(one) if model is not None else None
        verdict = final_verdict(comp["is_safe"], mlp["ml_prediction"] if mlp is not None else None).iloc[0]
        cls = "v-safe" if verdict == "SAFE" else ("v-review" if verdict.startswith("REVIEW") else "v-unsafe")
        icon = "✓" if cls == "v-safe" else ("!" if cls == "v-review" else "✕")
        st.markdown(f'<div class="verdict {cls}">{icon} {verdict} — risk level {comp["risk_level"].iloc[0]}</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1.4])
        c1.plotly_chart(viz.wqi_gauge(float(w["WQI"].iloc[0])), width="stretch")
        c1.markdown(f"**WQI category:** {w['WQI_category'].iloc[0]}  \n**Main WQI driver:** {w['wqi_driver'].iloc[0]}")
        if mlp is not None:
            c1.markdown(f"**ML probability potable:** {mlp['ml_prob_potable'].iloc[0]:.1%} "
                        f"(threshold {model.threshold:.2f}, {model.model_name})")
        log = violation_log(one.assign(sample_id="input"))
        if len(log):
            c2.markdown("**Limit breaches & recommended actions**")
            actions = {
                "E_coli": "Boil / chlorinate immediately; inspect for sewage ingress; resample within 24 h.",
                "Arsenic": "Switch to an alternate source; arsenic-removal (adsorption / RO) unit.",
                "Fluoride": "Defluoridation (activated alumina / Nalgonda technique / RO).",
                "Nitrate": "Alternate source for infants; check fertiliser / septic contamination; ion exchange / RO.",
                "Lead": "Flush lines; replace lead pipes/fittings; investigate industrial discharge.",
                "Trihalomethanes": "Optimise chlorine dose, remove organic precursors (coagulation / GAC).",
                "Turbidity": "Improve coagulation-filtration; turbidity shields pathogens from disinfection.",
                "Solids": "RO / blending with low-TDS source.", "Hardness": "Softening (ion exchange / lime).",
                "ph": "pH correction (lime / CO2 dosing); low pH corrodes pipes and leaches metals.",
                "Chloramines": "Reduce disinfectant dose; check dosing pump.",
                "Sulfate": "RO / blending; check industrial effluent.",
            }
            log["action"] = log["parameter"].map(actions).fillna("Investigate source.")
            c2.dataframe(log[["label", "value", "unit", "limit", "severity", "exceedance_ratio", "action"]],
                         hide_index=True, width="stretch")
        else:
            c2.success("All tested parameters are within the acceptable limits.")

    st.divider()
    st.subheader("Batch scoring")
    bfile = st.file_uploader("Upload a CSV of samples to score", type=["csv"], key="batch")
    if bfile is not None:
        bdf, _ = prepare(pd.read_csv(bfile))
        scored = bdf.join(assess_compliance(bdf)).join(compute_wqi(bdf))
        if model is not None:
            scored = scored.join(model.predict(bdf))
            scored["final_verdict"] = final_verdict(scored["is_safe"], scored["ml_prediction"])
        st.dataframe(scored, width="stretch", hide_index=True)
        st.download_button("⬇️ Download scored file", scored.to_csv(index=False).encode(), "scored_samples.csv")

    if model is not None:
        st.divider()
        st.subheader("Model performance")
        mm = model.metrics
        m = st.columns(5)
        m[0].metric("Best model", model.model_name)
        m[1].metric("Test ROC-AUC", f"{mm['roc_auc']:.3f}")
        m[2].metric("Unseen-location ROC-AUC", f"{mm.get('unseen_location_roc_auc', float('nan')):.3f}",
                    help="GroupKFold by station — how well it generalises to a new location")
        m[3].metric("False-safe rate", f"{mm['false_safe_rate']:.1%}", help="Unsafe samples predicted potable")
        m[4].metric("Recall (potable)", f"{mm['recall_potable']:.1%}")
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.model_comparison(model.cv_results), width="stretch")
        c2.plotly_chart(viz.roc_curve_fig(model.roc, mm["roc_auc"]), width="stretch")
        c1.plotly_chart(viz.feature_importance_fig(model.importance), width="stretch")
        c2.plotly_chart(viz.confusion_fig(mm["confusion_matrix"]), width="stretch")
    else:
        st.info("No `Potability` label column in this dataset — ML training skipped; rule-based assessment still works.")

# ------------------------------------------------------------ SDG
with tabs[7]:
    st.subheader("Contribution to the Sustainable Development Goals")
    surface = edf[edf.get("source_type", pd.Series(index=edf.index, dtype=str))
                  .isin(["River", "Lake/Reservoir", "Coastal/Estuary"])] if "source_type" in edf else edf.iloc[0:0]
    drink = edf[edf["source_type"].isin(["Treated Supply"])] if "source_type" in edf else edf
    c = st.columns(3)
    with c[0]:
        st.markdown("#### SDG 6 · Clean Water & Sanitation")
        st.metric("6.1.1 proxy — treated supply meeting all limits",
                  f"{drink['is_safe'].mean():.1%}" if len(drink) else "—")
        st.metric("6.3.2 proxy — ambient water bodies with WQI ≤ 50",
                  f"{(surface['WQI'] <= 50).mean():.1%}" if len(surface) else "—")
    with c[1]:
        st.markdown("#### SDG 3 · Good Health & Well-being")
        for prm in ["E_coli", "Arsenic", "Fluoride", "Nitrate", "Lead"]:
            if prm in edf and edf[prm].notna().any():
                st.metric(f"Samples with {STANDARDS[prm].label} above limit",
                          f"{(edf[prm] > STANDARDS[prm].permissible).sum():,}")
    with c[2]:
        st.markdown("#### SDG 14 · Life Below Water")
        if "Dissolved_oxygen" in edf and edf["Dissolved_oxygen"].notna().any():
            st.metric("Surface samples with DO < 5 mg/L (stress for aquatic life)",
                      f"{(surface['Dissolved_oxygen'] < 5).mean():.1%}" if len(surface) else "—")
        if "source_type" in edf:
            est = edf[edf["source_type"] == "Coastal/Estuary"]
            if len(est):
                st.metric("Estuary samples – median nitrate (mg/L)", f"{est['Nitrate'].median():.1f}")
                st.metric("Estuary samples with E. coli detected", f"{(est['E_coli'] > 0).mean():.1%}")
    st.caption("Proxies computed from monitoring data; official SDG indicators need population-weighted service data.")

    st.divider()
    st.subheader("Export")
    if st.button("Build full HTML report for the current filters"):
        with st.spinner("Building report…"):
            tr = get_trends(edf_all) if (has_loc and has_time) else None
            assign, centers = get_clusters(edf_all) if has_loc else (None, None)
            html = build_report(edf, summary, tr, anoms, assign, centers,
                                get_model(edf_all, model_key),
                                anomaly_detection_metrics(edf_all, anoms_all), dq)
        st.download_button("⬇️ Download report", html.encode("utf-8"), "water_quality_report.html", "text/html")

# ------------------------------------------------------------ Standards
with tabs[8]:
    st.subheader("Drinking-water standards in use")
    st.dataframe(standards_table(), hide_index=True, width="stretch")
    st.subheader("WQI weights (weighted arithmetic method)")
    st.dataframe(wqi_weights(), hide_index=True)
    st.markdown("""
**Risk levels** — CRITICAL: toxic/pathogenic parameter above limit · HIGH: other safety parameter above
permissible limit or pH outside 6.5–8.5 · MODERATE: above desirable limit only · LOW: all within desirable limits.

**Decision logic** — the regulatory rule engine is authoritative. The ML model can only add caution
(`REVIEW`) and can never overrule a limit breach.

**Data quality report**""")
    st.json(dq)
