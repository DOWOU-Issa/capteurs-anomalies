import math

from capteurs.simulate import SAMPLES_PER_DAY
from tests.conftest import payload


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    info = client.get("/model").json()
    assert info["method"] == "zscore"
    assert info["warmup_readings"] == 11
    assert info["min_consecutive_for_alert"] == 3


def test_normal_period_gives_no_alert(client, data):
    df, _ = data
    a = 7 * SAMPLES_PER_DAY  # lendemain de l'apprentissage, avant le premier incident
    r = client.post("/detect", json=payload(df, a, a + 2 * SAMPLES_PER_DAY)).json()
    assert r["summary"]["alert_episodes"] == 0


def test_warmup_points_have_no_score(client, data):
    df, _ = data
    r = client.post("/detect", json=payload(df, 3000, 3030)).json()
    first = r["results"][:11]
    assert all(p["status"] == "echauffement" and p["score"] is None for p in first)
    assert r["results"][11]["score"] is not None
    assert r["summary"]["warmup_readings"] == 11


def test_overheating_triggers_alert_with_cause(client, data):
    df, events = data
    e = events[events["type"] == "surchauffe"].iloc[0]
    a, b = int(e.start_idx) - 60, int(e.end_idx) + 12
    r = client.post("/detect", json=payload(df, a, b)).json()
    alerts = [p for p in r["results"] if p["status"] == "alerte"]
    assert r["summary"]["alert_episodes"] >= 1
    assert alerts and alerts[0]["main_cause"] in ("température", "courant")


def test_stuck_sensor_is_detected(client, data):
    df, events = data
    e = events[events["type"] == "capteur_bloque"].iloc[0]
    r = client.post("/detect", json=payload(df, int(e.start_idx) - 60, int(e.end_idx) + 12)).json()
    assert r["summary"]["alert_episodes"] >= 1


def test_scores_are_finite_json(client, data):
    df, _ = data
    r = client.post("/detect", json=payload(df, 3000, 3100)).json()
    assert all(p["score"] is None or math.isfinite(p["score"]) for p in r["results"])


def test_unsorted_readings_rejected(client, data):
    df, _ = data
    body = payload(df, 3000, 3030)
    body["readings"].reverse()
    assert client.post("/detect", json=body).status_code == 422


def test_gap_in_readings_rejected(client, data):
    df, _ = data
    body = payload(df, 3000, 3030)
    del body["readings"][10]
    r = client.post("/detect", json=body)
    assert r.status_code == 422
    assert "5 minutes" in r.text


def test_empty_and_missing_fields_rejected(client, data):
    assert client.post("/detect", json={"readings": []}).status_code == 422
    df, _ = data
    body = payload(df, 3000, 3003)
    del body["readings"][0]["pressure_bar"]
    assert client.post("/detect", json=body).status_code == 422


def test_nan_value_rejected(client, data):
    df, _ = data
    body = payload(df, 3000, 3003)
    body["readings"][0]["temperature_c"] = "NaN"
    assert client.post("/detect", json=body).status_code == 422
