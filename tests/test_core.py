import numpy as np

from capteurs.detector import AnomalyDetector, consecutive_alerts
from capteurs.evaluate import baseline_alerts, evaluate
from capteurs.simulate import SAMPLES_PER_DAY, TRAIN_DAYS, simulate, train_slice


def test_simulation_is_reproducible():
    a, _ = simulate(seed=1)
    b, _ = simulate(seed=1)
    assert a.equals(b)
    assert not a.equals(simulate(seed=2)[0])


def test_training_period_is_clean():
    df, events = simulate()
    assert train_slice(df).is_anomaly.sum() == 0
    assert events.start_idx.min() >= TRAIN_DAYS * SAMPLES_PER_DAY


def test_consecutive_alerts_needs_three_in_a_row():
    flags = np.array([1, 1, 0, 1, 1, 1, 1, 0])
    assert consecutive_alerts(flags).tolist() == [False, False, False, False, False, True, True, False]


def test_perfect_alerts_score_perfectly():
    df, events = simulate()
    r = evaluate(df, events, df["is_anomaly"].to_numpy() == 1)
    assert r["events_detected"] == r["events_total"] == 9
    assert r["false_alert_episodes"] == 0


def test_no_alerts_detects_nothing():
    df, events = simulate()
    r = evaluate(df, events, np.zeros(len(df), dtype=bool))
    assert r["events_detected"] == 0 and r["recall_events"] == 0


def test_detector_save_load_roundtrip(tmp_path):
    df, _ = simulate()
    det = AnomalyDetector.fit(train_slice(df))
    det.save(tmp_path / "m.joblib")
    again = AnomalyDetector.load(tmp_path / "m.joblib")
    assert np.allclose(det.score(df).dropna(), again.score(df).dropna())


def test_threshold_keeps_99_9_percent_of_normal_below():
    df, _ = simulate()
    tr = train_slice(df)
    det = AnomalyDetector.fit(tr)
    s = det.score(tr).dropna()
    assert (s > det.threshold).mean() <= 0.0015


def test_final_detector_finds_all_incidents_and_beats_reference():
    df, events = simulate()
    det = AnomalyDetector.fit(train_slice(df))
    final = evaluate(df, events, det.predict(df)["alert"].to_numpy())
    ref = evaluate(df, events, baseline_alerts(df))
    assert final["events_detected"] == 9
    assert final["events_detected"] > ref["events_detected"]
