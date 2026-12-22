# 💧 Water Quality Assessment & Safe Drinking Water Analytics

[Open the browser demo](https://nishant3026.github.io/water-quality-analytics/) · The demo runs in your browser. Server features require the local setup below.

An end-to-end analytics system that answers four questions a water utility, pollution-control board or
public-health team actually asks:

1. **Is this water safe to drink?** Each sample is checked against **BIS IS 10500:2012 / WHO** limits, given a risk level and a **Water Quality Index (WQI)**.
2. **Where is it unsafe, and why?** Location heat-maps, a station map, station rankings and the main failing parameter at each station.
3. **Is it getting better or worse?** Mann-Kendall trend tests with Theil-Sen slopes for every station and parameter.
4. **Did something just go wrong?** The system detects contamination events, suggests a likely source (sewage, industrial, disinfection fault, geogenic…) and groups locations into contamination archetypes.

**SDG alignment:** SDG 6 (Clean Water & Sanitation) · SDG 3 (Good Health & Well-being) · SDG 14 (Life Below Water)

---

## ✨ Features

| Layer | What it does |
|---|---|
| **Data ingestion** | Reads CSV/Excel/Parquet, maps column names (pH, TDS, EC, NO3, DO…), nulls physically impossible values and writes a data-quality report. Works with the **Kaggle `water_potability.csv`** without changes. |
| **Compliance engine** | Uses BIS/WHO acceptable and permissible limits to assign a risk level (LOW / MODERATE / HIGH / CRITICAL), logs each violation with its severity, and lets you override limits from a JSON file. |
| **Water Quality Index** | Weighted Arithmetic WQI (the CPCB / Tiwari-Mishra method). It handles missing tests and reports the parameter driving each score. |
| **Location analytics** | Station summary and ranking, a location × parameter heat-map (value as a multiple of the limit), an interactive map, and a side-by-side comparison of two locations. |
| **Trend analysis** | Mann-Kendall significance test plus Theil-Sen slope on monthly medians. Each station/parameter is marked Deteriorating, Improving or No significant trend. |
| **Contamination intelligence** | Robust station-baseline z-scores combined with an Isolation Forest to find events, signature matching to suggest a probable source, and K-Means archetypes chosen by silhouette score. |
| **ML potability model** | Compares Logistic Regression, Random Forest, HistGradientBoosting and XGBoost with cross-validation. The threshold is tuned to cap the **false-safe rate**, the model is also tested on unseen locations (GroupKFold), and permutation importance shows what drives it. |
| **Dashboard** | Streamlit app with 9 tabs, filters, a sample tester with treatment recommendations, batch scoring, CSV export and a one-click HTML report. |
| **REST API** | FastAPI service (`/assess`, `/assess/batch`, `/standards`, `/health`) for lab systems, IoT sensors or mobile apps. |
| **Report** | A single-file HTML assessment report (opens offline, ready to share). |
| **Engineering** | 19 pytest tests, GitHub Actions CI, Docker / docker-compose, Makefile, an executed EDA notebook. |

---

## 🏗️ Architecture

```
            ┌──────────────┐   CSV / Excel / Kaggle / LIMS export
            │ data_loader  │── alias mapping · validation · data-quality report
            └──────┬───────┘
                   ▼
   ┌───────────────────────────────┐
   │ compliance (BIS/WHO rules)    │──► risk level, violations, is_safe   (authoritative)
   │ wqi (weighted arithmetic)     │──► WQI score, category, driver
   └──────┬────────────────────────┘
          ▼
   ┌───────────────────────────────┐        ┌────────────────────────┐
   │ analytics                     │        │ models (ML, advisory)  │
   │  station summary · heat-maps  │        │  CV model selection    │
   │  Mann-Kendall trends          │        │  false-safe threshold  │
   │  anomaly / event detection    │        │  unseen-location test  │
   │  location clustering          │        └──────────┬─────────────┘
   └──────┬────────────────────────┘                   │
          ▼                                            ▼
   viz (shared Plotly figures) ──► Streamlit dashboard · HTML report · FastAPI
```

**Decision rule used in practice:** the regulatory rule engine always decides. The ML model can only *add* caution
(`REVIEW - model flags risk`). It can never mark water as safe if a limit is breached.

---

## 📁 Project structure

```
water-quality-analytics/
├── app/dashboard.py            # Streamlit dashboard
├── api/main.py                 # FastAPI service
├── src/wqa/
│   ├── standards.py            # BIS / WHO / EPA limits (overridable)
│   ├── data_loader.py          # ingestion, alias mapping, validation
│   ├── data_generator.py       # realistic India monitoring-network dataset
│   ├── compliance.py           # rule engine, risk levels, alert log
│   ├── wqi.py                  # Water Quality Index
│   ├── analytics.py            # locations, trends, anomalies, clustering
│   ├── models.py               # ML potability classifier
│   ├── viz.py                  # shared Plotly figures
│   └── report.py               # HTML report builder
├── pipeline.py                 # one-command end-to-end run
├── notebooks/01_exploratory_analysis.ipynb
├── tests/                      # pytest suite (core + API)
├── config/custom_standards.example.json
├── data/raw/                   # input data
├── outputs/                    # generated CSVs, report, model
├── Dockerfile · docker-compose.yml · Makefile · .github/workflows/ci.yml
└── requirements.txt
```

---

## 🚀 Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python pipeline.py                  # data → analytics → model → outputs/ + HTML report (~30 s)
streamlit run app/dashboard.py      # http://localhost:8501
uvicorn api.main:app --reload       # http://localhost:8000/docs
pytest -q                           # 19 tests
```

With Docker: `docker compose up --build` starts the dashboard on port 8501 and the API on port 8000.

### Using the Kaggle dataset

1. Download `water_potability.csv` from Kaggle ("Water Quality" by Aditya Kadiwal) and save it to `data/raw/`.
2. Run `python pipeline.py --data data/raw/water_potability.csv --out outputs/kaggle`, or upload the file in the dashboard sidebar.

The Kaggle file has no location or date columns, so the map, trend and station tabs are switched off automatically.
Compliance, WQI, distributions, correlations, the ML model and the sample tester all still work.

> **Note on the Kaggle data:** its `Solids` median is about 20,000 mg/L, roughly 40× the BIS TDS limit, so almost every
> sample fails the TDS rule. Published models on its `Potability` label also reach only about 0.65–0.70 ROC-AUC,
> because the label is not consistent with the parameters. The pipeline flags this in the data-quality report
> instead of hiding it. That is why the project also includes a realistic monitoring-network dataset.

### Using your own lab data

Any CSV or Excel file works. Columns are recognised by name or common alias:

| Required (at least one) | Optional for location/time analytics |
|---|---|
| `ph`/`pH`, `Hardness`, `Solids`/`TDS`, `Chloramines`, `Sulfate`, `Conductivity`/`EC`, `Organic_carbon`/`TOC`, `Trihalomethanes`/`THM`, `Turbidity`, `Nitrate`/`NO3`, `Fluoride`, `Arsenic`, `Lead`, `E_coli`, `Dissolved_oxygen`/`DO` | `station_id`, `station_name`, `city`, `state`, `latitude`, `longitude`, `source_type`, `sample_date`, `Potability` (0/1 label used for ML) |

To use your regulator's limits: `python pipeline.py --standards config/custom_standards.example.json`

To point the dashboard at a default file: `WQA_DATA=path/to/file.csv streamlit run app/dashboard.py`

---

## 📊 The bundled dataset

`data_generator.py` builds a realistic **24-station, 36-month monitoring network across India**: 1,600+ samples,
15 parameters and 6 source types. Each station has a contamination signature that matches documented problems
in that region:

| Signature | Example stations | Driver |
|---|---|---|
| Urban sewage-impacted rivers | Delhi (Yamuna), Varanasi, Bellandur Lake | E. coli, turbidity, low DO |
| Industrial | Kanpur tanneries, Vapi GIDC | Lead, sulfate, conductivity, low pH |
| Geogenic fluoride | Nalgonda, Nagaur, Barmer | Fluoride 1.5–3 mg/L, hardness |
| Geogenic arsenic | Nadia (WB), Bhojpur (Bihar) | Arsenic 0.02–0.08 mg/L |
| Agricultural | Bathinda, Ludhiana | Nitrate > 45 mg/L |
| Coastal salinity / estuary | Chennai aquifer, Mahim Creek, Kochi | TDS, conductivity, sulfate |
| Treated supply / pristine | WTP outlets, Shimla spring | THM (disinfection by-products) |

The data also includes monsoon seasonality, long-term trends, realistic gaps in testing, a 3% lab-label noise rate,
and **40 injected contamination events** (`true_event` column). The injected events give the anomaly detector a ground truth to be scored against.
Station coordinates are city-level. The values are simulated, not official measurements.

---

## 🔬 Methodology

**Risk levels**
- **CRITICAL:** a health-critical parameter (E. coli, arsenic, lead, nitrate, fluoride, THMs) is above its permissible limit.
- **HIGH:** any other safety parameter is above its permissible limit, or pH is outside 6.5–8.5.
- **MODERATE:** only the desirable (acceptable) limit is exceeded, or an advisory parameter (conductivity, TOC, DO) is out of range.
- **LOW:** everything is within the desirable limits.

**WQI.** `WQI = Σ(Qi·Wi)/ΣWi`, with `Qi = 100·(Vi − Videal)/(Si − Videal)` and `Wi ∝ 1/Si`.
Categories: 0–25 Excellent, 26–50 Good, 51–75 Poor, 76–100 Very poor, >100 Unsuitable.
pH is scored on |pH − 7|. Each sub-index is capped at 300 so one extreme value cannot hide the others.
Trace toxics (As, Pb) and E. coli are handled by the compliance gate instead, because their tiny limits would swamp the index.

**Trends.** Monthly medians per station. Kendall's τ against time (Mann-Kendall) gives significance at p < 0.05, and the
Theil-Sen slope gives the size of the change per year. For pH, the test uses the deviation from 7.

**Contamination events.** Each value gets a robust z-score against its *own station's* median/MAD on a log scale, counted only in the harmful direction.
A sample is an event if 2 or more parameters jump (z > 3.5), or if the Isolation Forest flags it and at least 1 parameter jumps.
The parameters that jumped are matched to pollution signatures to suggest a probable source.

**ML.** Missing values are imputed inside the pipeline (with missing-value indicators), and 4 model families are compared with 5-fold stratified CV.
The decision threshold is set from out-of-fold predictions so that **≤ 5% of unsafe samples are predicted potable**.
GroupKFold by station estimates performance at new locations.

### Results on the bundled dataset

| Metric | Value |
|---|---|
| Samples safe to drink | 18.7% (treated supply 75%, spring 97%, raw river / estuary 0%) |
| Best model (CV) | Random Forest, CV ROC-AUC 0.924 |
| Test ROC-AUC / accuracy | 0.961 / 94.4% |
| False-safe rate (unsafe predicted potable) | 4.7% |
| ROC-AUC at **unseen locations** | 0.863 |
| Event detection vs injected ground truth | precision 1.00 · recall 0.90 |
| Location archetypes | 7 clusters (silhouette 0.60), e.g. *High Fluoride & High pH*, *High Lead & High Sulfate* |

---

## 🌍 Real-world deployment notes

- **Pilot first, on a known network.** Load 1–2 years of a utility's or SPCB's historical lab data. The trend and event results can then be checked against incidents the team already knows about.
- **Retraining.** Re-run `pipeline.py` on a schedule (cron or Airflow). The model card (`outputs/models/model_card.json`) records the metrics, threshold and training date for audit.
- **Real-time use.** Send each new lab result or IoT reading to `POST /assess`. Push CRITICAL results to SMS or email alerts.
- **Live baselines.** For real-time event detection, compute each station's baseline over a trailing window (for example 12 months) instead of the full history.
- **Data governance.** Keep the raw lab values unchanged. The analytics never impute missing tests (only the ML pipeline does internally), and impossible values are logged.
- **Limitations.** The ML model only learns what the labels encode, so it is advisory. Single-sample microbiology needs confirmatory resampling. SDG figures are proxies, not official population-weighted indicators.

---

## 📜 Standards referenced
- BIS IS 10500:2012 *Drinking Water – Specification* (Amendment 2015)
- WHO *Guidelines for Drinking-water Quality*, 4th ed. incl. addenda
- US EPA National Primary Drinking Water Regulations (THMs, chloramines, TOC)
- CPCB designated-best-use criteria (dissolved oxygen for ambient water)
