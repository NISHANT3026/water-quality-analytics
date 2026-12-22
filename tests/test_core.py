import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wqa.analytics import (anomaly_detection_metrics, cluster_locations, detect_anomalies, enrich,  # noqa: E402
                           location_parameter_matrix, station_summary, trend_analysis)
from wqa.compliance import assess_compliance, exceedance_ratio, violation_log  # noqa: E402
from wqa.data_generator import generate_dataset  # noqa: E402
from wqa.data_loader import prepare  # noqa: E402
from wqa.models import PotabilityModel, final_verdict  # noqa: E402
from wqa.wqi import compute_wqi  # noqa: E402


@pytest.fixture(scope="module")
def data():
    df, rep = prepare(generate_dataset(months=18, seed=1))
    return enrich(df), rep


def kaggle_like(n=400, seed=0):
    """Same schema & approximate distributions as Kaggle water_potability.csv."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "ph": r.normal(7.08, 1.59, n), "Hardness": r.normal(196, 33, n), "Solids": r.normal(22014, 8768, n),
        "Chloramines": r.normal(7.1, 1.6, n), "Sulfate": r.normal(333, 41, n),
        "Conductivity": r.normal(426, 80, n), "Organic_carbon": r.normal(14.3, 3.3, n),
        "Trihalomethanes": r.normal(66.4, 16, n), "Turbidity": r.normal(3.97, 0.78, n),
        "Potability": (r.random(n) < 0.39).astype(int)})
    df.loc[r.random(n) < 0.15, "ph"] = np.nan
    df.loc[r.random(n) < 0.24, "Sulfate"] = np.nan
    return df


# ------------------------------------------------------------------ compliance
def test_compliance_rules():
    df = pd.DataFrame({"ph": [7.0, 5.9, 7.2, 7.1], "Turbidity": [0.5, 0.5, 3.0, 0.5],
                       "E_coli": [0, 0, 0, 12], "Fluoride": [0.5, 0.5, 0.5, 0.5]})
    c = assess_compliance(df)
    assert list(c["risk_level"].astype(str)) == ["LOW", "HIGH", "MODERATE", "CRITICAL"]
    assert list(c["is_safe"]) == [True, False, True, False]
    assert "E_coli" in c.loc[3, "critical_violations"]


def test_missing_values_are_not_violations():
    c = assess_compliance(pd.DataFrame({"ph": [np.nan], "Nitrate": [np.nan], "Turbidity": [0.3]}))
    assert c.loc[0, "risk_level"] == "LOW" and c.loc[0, "n_params_tested"] == 1


def test_ph_ratio_is_asymmetric():
    r = exceedance_ratio(pd.DataFrame({"ph": [6.0, 8.5, 7.0]}))["ph"].round(3).tolist()
    assert r == [2.0, 1.0, 0.0]


def test_violation_log_limits():
    log = violation_log(pd.DataFrame({"sample_id": ["a"], "ph": [9.2], "Lead": [0.05]}))
    assert set(log["parameter"]) == {"ph", "Lead"}
    assert log.set_index("parameter").loc["Lead", "severity"] == "CRITICAL"


# ------------------------------------------------------------------ WQI
def test_wqi_monotonic_and_categories():
    df = pd.DataFrame({"Turbidity": [0.2, 2, 6], "Fluoride": [0.2, 1.0, 2.5], "Solids": [100, 600, 2500]})
    w = compute_wqi(df)
    assert w["WQI"].is_monotonic_increasing
    assert str(w["WQI_category"].iloc[0]) == "Excellent"
    assert str(w["WQI_category"].iloc[2]) == "Unsuitable"


def test_wqi_all_missing_row():
    w = compute_wqi(pd.DataFrame({"Turbidity": [np.nan, 1.0]}))
    assert np.isnan(w["WQI"].iloc[0]) and not np.isnan(w["WQI"].iloc[1])


# ------------------------------------------------------------------ loader
def test_alias_mapping_and_bounds():
    raw = pd.DataFrame({"pH": [7, 20], "TDS": [300, 400], "Date": ["2025-01-01", "2025-02-01"]})
    df, rep = prepare(raw)
    assert {"ph", "Solids", "sample_date"}.issubset(df.columns)
    assert np.isnan(df.loc[1, "ph"]) and rep.impossible_values_nulled["ph"] == 1


def test_kaggle_format_end_to_end():
    df, rep = prepare(kaggle_like())
    assert rep.dataset_kind == "kaggle_potability" and not rep.has_locations
    e = enrich(df)
    assert station_summary(e).empty and trend_analysis(e).empty
    a = detect_anomalies(e)
    assert a["anomaly_flag"].dtype == bool
    m = PotabilityModel.train(e, cv_folds=3, models=["Logistic Regression", "Random Forest"], verbose=False)
    assert 0 <= m.metrics["roc_auc"] <= 1


def test_no_parameters_raises():
    with pytest.raises(ValueError):
        prepare(pd.DataFrame({"foo": [1]}))


# ------------------------------------------------------------------ analytics
def test_station_analytics(data):
    e, rep = data
    assert rep.dataset_kind == "monitoring_network"
    s = station_summary(e)
    assert len(s) == 24 and s["pct_safe"].between(0, 100).all()
    treated = s[s["source_type"] == "Treated Supply"]["pct_safe"].mean()
    river = s[s["source_type"] == "River"]["pct_safe"].mean()
    assert treated > river
    m = location_parameter_matrix(e)
    assert m.shape[0] == 24


def test_anomaly_detector_finds_injected_events(data):
    e, _ = data
    a = detect_anomalies(e)
    met = anomaly_detection_metrics(e, a)
    assert met["recall"] >= 0.7 and met["precision"] >= 0.7


def test_trends_and_clusters(data):
    e, _ = data
    t = trend_analysis(e, min_points=10)
    assert {"direction", "kendall_tau"}.issubset(t.columns)
    assign, centers = cluster_locations(e)
    assert assign["cluster"].nunique() >= 3


# ------------------------------------------------------------------ model
def test_model_train_predict_save(tmp_path, data):
    e, _ = data
    m = PotabilityModel.train(e, cv_folds=3, models=["Random Forest"], verbose=False)
    assert m.metrics["roc_auc"] > 0.8
    assert m.metrics["false_safe_rate"] <= 0.15
    m.save(tmp_path)
    m2 = PotabilityModel.load(tmp_path)
    one = pd.DataFrame([{"ph": 7.1, "Turbidity": 0.4}])           # partial panel
    p = m2.predict(one)
    assert 0 <= p["ml_prob_potable"].iloc[0] <= 1


def test_rules_veto_model():
    v = final_verdict(pd.Series([False, True, True]), pd.Series(["Potable", "Not potable", "Potable"]))
    assert v.tolist() == ["UNSAFE - limit breached", "REVIEW - model flags risk", "SAFE"]
