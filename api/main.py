"""
REST API for integrating the assessment engine with LIMS, IoT sensors or mobile apps.

Run:   uvicorn api.main:app --reload --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wqa.compliance import assess_compliance, violation_log  # noqa: E402
from wqa.models import PotabilityModel, final_verdict  # noqa: E402
from wqa.standards import STANDARDS, standards_table  # noqa: E402
from wqa.wqi import compute_wqi  # noqa: E402

MODEL_PATH = ROOT / "outputs" / "models"
app = FastAPI(title="Water Quality Assessment API", version="1.0.0",
              description="BIS/WHO compliance, Water Quality Index and ML potability scoring.")
_model: Optional[PotabilityModel] = None


def model() -> Optional[PotabilityModel]:
    global _model
    if _model is None and (MODEL_PATH / "potability_model.joblib").exists():
        try:
            _model = PotabilityModel.load(MODEL_PATH)
        except Exception as e:  # e.g. scikit-learn version mismatch -> re-run pipeline.py
            print(f"[api] could not load model ({e}); serving rule-based assessment only")
    return _model


class Sample(BaseModel):
    sample_id: Optional[str] = None
    station_id: Optional[str] = None
    ph: Optional[float] = Field(None, ge=0, le=14)
    Hardness: Optional[float] = Field(None, ge=0)
    Solids: Optional[float] = Field(None, ge=0, description="TDS, mg/L")
    Chloramines: Optional[float] = Field(None, ge=0)
    Sulfate: Optional[float] = Field(None, ge=0)
    Conductivity: Optional[float] = Field(None, ge=0)
    Organic_carbon: Optional[float] = Field(None, ge=0)
    Trihalomethanes: Optional[float] = Field(None, ge=0)
    Turbidity: Optional[float] = Field(None, ge=0)
    Nitrate: Optional[float] = Field(None, ge=0)
    Fluoride: Optional[float] = Field(None, ge=0)
    Arsenic: Optional[float] = Field(None, ge=0)
    Lead: Optional[float] = Field(None, ge=0)
    E_coli: Optional[float] = Field(None, ge=0)
    Dissolved_oxygen: Optional[float] = Field(None, ge=0)

    model_config = {"json_schema_extra": {"example": {
        "sample_id": "LAB-2026-001", "ph": 7.1, "Solids": 420, "Turbidity": 0.7, "Nitrate": 18,
        "Fluoride": 1.8, "E_coli": 0, "Trihalomethanes": 40}}}


def _score(samples: List[Sample]) -> List[dict]:
    df = pd.DataFrame([s.model_dump() for s in samples])
    params = [p for p in STANDARDS if p in df.columns]
    if df[params].isna().all(axis=None):
        raise HTTPException(422, "At least one water-quality parameter is required.")
    df[params] = df[params].astype(float)
    df["sample_id"] = df["sample_id"].fillna(pd.Series([f"req-{i}" for i in range(len(df))]))
    comp, wqi = assess_compliance(df), compute_wqi(df)
    m = model()
    ml = m.predict(df) if m is not None else None
    verdict = final_verdict(comp["is_safe"], ml["ml_prediction"] if ml is not None else None)
    log = violation_log(df)
    out = []
    for i, row in df.iterrows():
        v = log[log["sample_id"] == row["sample_id"]]
        out.append({
            "sample_id": row["sample_id"],
            "verdict": verdict.iloc[i],
            "risk_level": str(comp["risk_level"].iloc[i]),
            "is_safe": bool(comp["is_safe"].iloc[i]),
            "wqi": None if pd.isna(wqi["WQI"].iloc[i]) else float(wqi["WQI"].iloc[i]),
            "wqi_category": None if pd.isna(wqi["WQI_category"].iloc[i]) else str(wqi["WQI_category"].iloc[i]),
            "ml_prob_potable": None if ml is None else float(ml["ml_prob_potable"].iloc[i]),
            "violations": [dict(parameter=r.parameter, value=float(r.value), limit=None if r.limit is None else float(r.limit),
                                severity=r.severity, exceedance_ratio=None if pd.isna(r.exceedance_ratio)
                                else float(r.exceedance_ratio)) for r in v.itertuples()],
            "parameters_tested": int(comp["n_params_tested"].iloc[i]),
        })
    return out


@app.get("/health")
def health():
    m = model()
    return {"status": "ok", "model_loaded": m is not None,
            "model": None if m is None else {"name": m.model_name, "roc_auc": m.metrics.get("roc_auc"),
                                             "trained_at": m.meta.get("trained_at")}}


@app.get("/standards")
def standards():
    return standards_table().replace({np.nan: None}).to_dict("records")


@app.post("/assess")
def assess(sample: Sample):
    return _score([sample])[0]


@app.post("/assess/batch")
def assess_batch(samples: List[Sample]):
    if len(samples) > 5000:
        raise HTTPException(413, "Max 5000 samples per request.")
    return _score(samples)
