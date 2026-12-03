import json

import pytest
from fastapi.testclient import TestClient

from api.index import INFERENCE_PATH, app

pytestmark = pytest.mark.skipif(
    not INFERENCE_PATH.exists(), reason="run `python -m src.pipeline` before the API tests"
)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def payload():
    with open(INFERENCE_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def _run_key(payload):
    return "standin" if "standin" in payload["runs"] else next(iter(payload["runs"]))


def _household(payload):
    return sorted(payload["runs"][_run_key(payload)]["households"])[0]


def test_health_reports_runs(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["runs"]
    assert body["horizon"] == 12


def test_meta_has_grid_and_dataset(client):
    body = client.get("/api/meta").json()
    assert body["levels"][0] == 0.05
    assert body["horizon"] == 12
    assert body["dataset"]["households"] >= 1
    assert body["scenarios_max"] >= body["scenarios_default"]


def test_households_list_matches_payload(client, payload):
    body = client.get("/api/households", params={"run": _run_key(payload)}).json()
    assert body["households"] == sorted(payload["runs"][body["run"]]["households"])


def test_household_detail_exposes_quantiles(client, payload):
    household = _household(payload)
    body = client.get(f"/api/household/{household}", params={"run": _run_key(payload)}).json()
    assert body["household_id"] == household
    assert len(body["quantiles"]["pv"]) == 12
    assert len(body["quantiles"]["pv"][0]) == len(body["levels"])
    assert len(body["corr"]) == 3


def test_whatif_returns_a_distribution(client, payload):
    response = client.post(
        "/api/whatif",
        json={"household_id": _household(payload), "run": _run_key(payload), "scenarios": 2000},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["scenarios"] == 2000
    assert 0 <= body["p10"] <= body["p50"] <= body["p90"]
    assert 0 <= body["prob_meet"] <= 1
    assert len(body["monthly_q50"]) == 12
    assert sum(body["hist"]["counts"]) == 2000
    assert body["elapsed_ms"] >= 0
    assert response.headers["cache-control"] == "no-store"


def test_more_pv_raises_essr_and_less_demand_raises_it(client, payload):
    base = {"household_id": _household(payload), "run": _run_key(payload), "scenarios": 3000}
    baseline = client.post("/api/whatif", json=base).json()
    more_pv = client.post("/api/whatif", json={**base, "pv_scale": 1.3}).json()
    less_demand = client.post("/api/whatif", json={**base, "demand_scale": 0.8}).json()

    assert more_pv["mean"] > baseline["mean"] + 0.01
    assert less_demand["mean"] > baseline["mean"] + 0.01
    assert more_pv["delta_mean"] > 0
    assert abs(baseline["delta_mean"]) < 1e-9


def test_threshold_probability_falls_as_the_target_rises(client, payload):
    base = {"household_id": _household(payload), "run": _run_key(payload), "scenarios": 3000}
    low = client.post("/api/whatif", json={**base, "threshold": 0.2}).json()
    high = client.post("/api/whatif", json={**base, "threshold": 0.8}).json()
    assert low["prob_meet"] >= high["prob_meet"]


def test_unknown_household_is_404(client, payload):
    response = client.post(
        "/api/whatif", json={"household_id": "NOPE", "run": _run_key(payload)}
    )
    assert response.status_code == 404
    assert "unknown household" in response.json()["detail"]


def test_unknown_run_is_404(client, payload):
    response = client.post(
        "/api/whatif", json={"household_id": _household(payload), "run": "nope"}
    )
    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"pv_scale": 0.1},
        {"demand_scale": 9.0},
        {"scenarios": 999_999},
        {"threshold": 4.0},
        {"household_id": "bad id!"},
    ],
)
def test_invalid_input_is_422(client, payload, body):
    request = {"household_id": _household(payload), "run": _run_key(payload), **body}
    response = client.post("/api/whatif", json=request)
    assert response.status_code == 422


def test_export_serves_the_dashboard(client):
    response = client.get("/api/export")
    assert response.status_code == 200
    assert response.json()["schema"] >= 1
