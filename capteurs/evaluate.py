"""Évaluation par incident : un incident est « trouvé » si une alerte tombe pendant sa durée."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detector import consecutive_alerts
from .features import WINDOW
from .simulate import CHANNELS, STEP_MIN, TRAIN_DAYS, SAMPLES_PER_DAY, train_slice

MARGIN = WINDOW  # 1 h de tolérance après un incident : les variables regardent 1 h en arrière


def baseline_alerts(df: pd.DataFrame, z: float = 3.0) -> np.ndarray:
    """Référence simple : z-score de chaque capteur calculé sur la période saine, seuil fixe."""
    normal = train_slice(df)
    zs = (df[CHANNELS] - normal[CHANNELS].mean()) / normal[CHANNELS].std()
    return consecutive_alerts((zs.abs() > z).any(axis=1).to_numpy())


def _episodes(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def evaluate(df: pd.DataFrame, events: pd.DataFrame, alerts: np.ndarray) -> dict:
    """Mesure sur la période de test (après les jours d'apprentissage)."""
    n_train = TRAIN_DAYS * SAMPLES_PER_DAY
    alerts = np.asarray(alerts, dtype=bool)
    details = []
    covered = np.zeros(len(df), dtype=bool)  # fenêtres d'incident + marge
    for _, e in events.iterrows():
        a, b = int(e.start_idx), int(e.end_idx)
        covered[a : b + 1 + MARGIN] = True
        hits = np.flatnonzero(alerts[a : b + 1])
        details.append(
            {
                "event_id": int(e.event_id),
                "type": e["type"],
                "start": str(e.start),
                "end": str(e.end),
                "detected": bool(len(hits)),
                "delay_min": int(hits[0] * STEP_MIN) if len(hits) else None,
            }
        )
    test_alerts = alerts.copy()
    test_alerts[:n_train] = False
    false_eps = [ep for ep in _episodes(test_alerts & ~covered)]
    test_days = (len(df) - n_train) / SAMPLES_PER_DAY
    found = [d for d in details if d["detected"]]
    return {
        "events_total": len(details),
        "events_detected": len(found),
        "recall_events": round(len(found) / len(details), 3),
        "false_alert_episodes": len(false_eps),
        "false_alerts_per_day": round(len(false_eps) / test_days, 2),
        "median_delay_min": float(np.median([d["delay_min"] for d in found])) if found else None,
        "details": details,
    }
