"""Génère les données, entraîne les détecteurs, évalue sur plusieurs jeux et sauvegarde tout.

Usage : python -m capteurs.train

- « développement » (seed 42) : jeu sur lequel la méthode a été conçue ;
- « validation » (seed 7, incidents décalés de 7 h 15) : évalué avec le même modèle, sans réglage ;
- « robustesse » : 5 autres simulations (seeds 11 à 15, décalages différents), mêmes règles.
"""
from __future__ import annotations

import json
from pathlib import Path

from .detector import AnomalyDetector
from .evaluate import baseline_alerts, evaluate
from .simulate import simulate, train_slice

ROOT = Path(__file__).resolve().parent.parent
VALIDATION = {"seed": 7, "shift_h": 7.25}
ROBUSTNESS = [{"seed": 11 + i, "shift_h": round(1.5 + 2.3 * i, 1)} for i in range(5)]


def _score(det_z: AnomalyDetector, det_if: AnomalyDetector, df, events) -> dict:
    return {
        "zscore_ecarts": evaluate(df, events, det_z.predict(df)["alert"].to_numpy()),
        "isolation_forest": evaluate(df, events, det_if.predict(df)["alert"].to_numpy()),
        "reference_seuil_global": evaluate(df, events, baseline_alerts(df)),
    }


def main() -> dict:
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    df, events = simulate()
    df.to_csv(ROOT / "data" / "capteurs.csv", index=False)
    events.to_csv(ROOT / "data" / "incidents.csv", index=False)
    vdf, vevents = simulate(**VALIDATION)
    vdf.to_csv(ROOT / "data" / "capteurs_validation.csv", index=False)
    vevents.to_csv(ROOT / "data" / "incidents_validation.csv", index=False)

    det_z = AnomalyDetector.fit(train_slice(df), "zscore")
    det_if = AnomalyDetector.fit(train_slice(df), "iforest")
    det_z.save(ROOT / "models" / "detector.joblib")

    metrics = {
        "threshold": round(det_z.threshold, 3),
        "developpement": _score(det_z, det_if, df, events),
        "validation": _score(det_z, det_if, vdf, vevents),
        "robustesse": [],
    }
    for kw in ROBUSTNESS:
        d, e = simulate(**kw)
        r = _score(det_z, det_if, d, e)
        metrics["robustesse"].append({"params": kw, **{k: {x: v[x] for x in v if x != "details"} for k, v in r.items()}})
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


def _line(r: dict) -> str:
    return (f"{r['events_detected']}/{r['events_total']} incidents, {r['false_alert_episodes']} fausses alertes "
            f"({r['false_alerts_per_day']}/jour), délai médian {r['median_delay_min']} min")


if __name__ == "__main__":
    m = main()
    for jeu in ("developpement", "validation"):
        for name, r in m[jeu].items():
            print(f"[{jeu}] {name}: {_line(r)}")
    for item in m["robustesse"]:
        print(f"[robustesse {item['params']}] zscore_ecarts: {_line(item['zscore_ecarts'])}")
