"""Construit dashboard/index.html : page autonome (aucun serveur ni réseau nécessaire).

Usage : python dashboard/build_dashboard.py   (après python -m capteurs.train)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from capteurs.detector import AnomalyDetector, cause_label  # noqa: E402
from capteurs.simulate import CHANNELS, SAMPLES_PER_DAY, STEP_MIN, TRAIN_DAYS  # noqa: E402

det = AnomalyDetector.load(ROOT / "models" / "detector.joblib")
metrics = json.loads((ROOT / "models" / "metrics.json").read_text())


def pack(csv: str, events_csv: str, key: str) -> dict:
    df = pd.read_csv(ROOT / "data" / csv)
    ev = pd.read_csv(ROOT / "data" / events_csv)
    pred = det.predict(df)
    cause = det.explain(df)
    m = metrics[key]["zscore_ecarts"]
    det_by_id = {d["event_id"]: d for d in m["details"]}
    return {
        "n": len(df),
        "test_days": (len(df) // SAMPLES_PER_DAY) - TRAIN_DAYS,
        "ch": {c: df[c].round(2).tolist() for c in CHANNELS},
        "score": [None if pd.isna(s) else round(float(s), 2) for s in pred["score"]],
        "alert": pred["alert"].astype(int).tolist(),
        "cause": [cause_label(c) if a else None for c, a in zip(cause, pred["alert"])],
        "events": [
            {
                "event_id": int(r.event_id), "type": r.type, "start_idx": int(r.start_idx), "end_idx": int(r.end_idx),
                "detected": det_by_id[int(r.event_id)]["detected"], "delay_min": det_by_id[int(r.event_id)]["delay_min"],
            }
            for r in ev.itertuples()
        ],
        "metrics": {k: m[k] for k in ("events_total", "events_detected", "false_alert_episodes", "false_alerts_per_day", "median_delay_min")},
    }


payload = {
    "start": "2026-10-01T00:00:00",
    "step_min": STEP_MIN,
    "threshold": round(det.threshold, 3),
    "sets": {
        "developpement": pack("capteurs.csv", "incidents.csv", "developpement"),
        "validation": pack("capteurs_validation.csv", "incidents_validation.csv", "validation"),
    },
}
html = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8").replace(
    "/*__DATA__*/null", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
)
out = ROOT / "dashboard" / "index.html"
out.write_text(html, encoding="utf-8")
print(f"{out.name} : {out.stat().st_size / 1024:.0f} Ko")
