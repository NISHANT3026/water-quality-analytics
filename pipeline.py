#!/usr/bin/env python3
"""
End-to-end pipeline:  ingest -> validate -> compliance -> WQI -> location & trend analytics
                      -> contamination detection -> ML training -> outputs + HTML report

Usage
  python pipeline.py                                   # bundled India monitoring dataset
  python pipeline.py --data data/raw/water_potability.csv   # Kaggle file
  python pipeline.py --data my_lab_results.xlsx --standards config/my_limits.json
  python pipeline.py --regenerate --seed 7             # fresh synthetic dataset
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from wqa.analytics import (anomaly_detection_metrics, cluster_locations, detect_anomalies, enrich,  # noqa: E402
                           station_summary, trend_analysis)
from wqa.compliance import exceedance_rates, violation_log  # noqa: E402
from wqa.data_generator import generate_dataset  # noqa: E402
from wqa.data_loader import DEFAULT_DATA, load_dataset  # noqa: E402
from wqa.models import PotabilityModel, final_verdict  # noqa: E402
from wqa.report import build_report  # noqa: E402
from wqa.standards import STANDARDS, load_custom_standards  # noqa: E402


def run(data=None, out_dir=ROOT / "outputs", standards_path=None, regenerate=False, seed=42,
        train_model=True):
    t0 = time.time()
    out = Path(out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    standards = load_custom_standards(standards_path) if standards_path else STANDARDS

    if regenerate or (data is None and not DEFAULT_DATA.exists()):
        DEFAULT_DATA.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset(seed=seed).to_csv(DEFAULT_DATA, index=False)
        print(f"[data] generated synthetic monitoring dataset -> {DEFAULT_DATA.relative_to(ROOT)}")

    print("[1/6] Loading & validating data")
    df, dq = load_dataset(data)
    print(f"      {dq.n_rows:,} rows · kind={dq.dataset_kind} · params={len(dq.parameters_found)}")
    for w in dq.warnings:
        print(f"      ! {w}")

    print("[2/6] Compliance check + Water Quality Index")
    edf = enrich(df, standards)
    vlog = violation_log(edf, standards)
    rates = exceedance_rates(edf, standards)
    print(f"      safe samples: {edf['is_safe'].mean():.1%} · violations logged: {len(vlog):,}")

    print("[3/6] Location & trend analytics")
    summary = station_summary(edf) if dq.has_locations else None
    trends = trend_analysis(edf) if (dq.has_locations and dq.has_time) else None
    if summary is not None:
        print(f"      {len(summary)} stations · worst: {summary.iloc[0]['station_name']}")

    print("[4/6] Contamination-event detection & location clustering")
    anomalies = detect_anomalies(edf)
    am = anomaly_detection_metrics(edf, anomalies)
    assign, centers = cluster_locations(edf) if dq.has_locations else (None, None)
    print(f"      events flagged: {int(anomalies['anomaly_flag'].sum())}" + (f" · validation {am}" if am else ""))

    model = None
    if train_model and dq.has_label:
        print("[5/6] Training potability model")
        model = PotabilityModel.train(edf)
        model.save(out / "models")
        pred = model.predict(edf)
        edf = edf.join(pred)
        edf["final_verdict"] = final_verdict(edf["is_safe"], edf["ml_prediction"])
    else:
        print("[5/6] Skipping model (no 'Potability' label column)")
        edf["final_verdict"] = final_verdict(edf["is_safe"])

    print("[6/6] Writing outputs")
    edf.join(anomalies).to_csv(out / "enriched_samples.csv", index=False)
    vlog.to_csv(out / "violation_log.csv", index=False)
    rates.to_csv(out / "exceedance_rates.csv", index=False)
    if summary is not None:
        summary.to_csv(out / "station_summary.csv", index=False)
    if trends is not None:
        trends.to_csv(out / "trends.csv", index=False)
    if assign is not None and len(assign):
        assign.to_csv(out / "station_clusters.csv", index=False)
    (out / "data_quality.json").write_text(json.dumps(dq.as_dict(), indent=2, default=str))
    if am:
        (out / "anomaly_validation.json").write_text(json.dumps(am, indent=2))
    html = build_report(edf, summary if summary is not None else __import__("pandas").DataFrame(),
                        trends, anomalies, assign, centers, model, am, dq.as_dict())
    (out / "water_quality_report.html").write_text(html, encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/")
    return edf


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="CSV/XLSX/Parquet file (default: bundled monitoring dataset)")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--standards", help="JSON file overriding limits")
    ap.add_argument("--regenerate", action="store_true", help="regenerate the synthetic dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args()
    run(a.data, a.out, a.standards, a.regenerate, a.seed, not a.no_model)
