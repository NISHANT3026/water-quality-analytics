import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_assess_unsafe_fluoride():
    r = client.post("/assess", json={"ph": 7.1, "Fluoride": 2.2, "E_coli": 0, "Turbidity": 0.5}).json()
    assert r["is_safe"] is False and r["risk_level"] == "CRITICAL"
    assert r["violations"][0]["parameter"] == "Fluoride"


def test_assess_safe():
    r = client.post("/assess", json={"ph": 7.2, "Turbidity": 0.4, "Fluoride": 0.3, "E_coli": 0}).json()
    assert r["is_safe"] is True and r["verdict"] in ("SAFE", "REVIEW - model flags risk")


def test_validation_errors():
    assert client.post("/assess", json={}).status_code == 422
    assert client.post("/assess", json={"ph": 20}).status_code == 422


def test_batch():
    r = client.post("/assess/batch", json=[{"ph": 6.0}, {"Lead": 0.05}]).json()
    assert [x["risk_level"] for x in r] == ["HIGH", "CRITICAL"]
