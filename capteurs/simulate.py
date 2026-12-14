"""Simulation d'une pompe industrielle : 4 capteurs, un cycle jour/nuit et des pannes étiquetées.

Toutes les données sont FICTIVES. Les pannes sont insérées à des moments connus,
ce qui permet de mesurer honnêtement ce que le détecteur trouve ou rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STEP_MIN = 5  # une mesure toutes les 5 minutes
SAMPLES_PER_DAY = 24 * 60 // STEP_MIN
CHANNELS = ["temperature_c", "vibration_mm_s", "pressure_bar", "current_a"]
START = "2026-10-01 00:00"


@dataclass(frozen=True)
class Incident:
    kind: str
    day: float  # jour de début (0 = premier jour)
    hour: float  # heure de début
    duration_h: float


# Les 7 premiers jours sont sains (mise en service) : le modèle n'apprend que sur eux.
INCIDENTS = [
    Incident("surchauffe", 9, 14, 3),
    Incident("usure_roulement", 11, 2, 12),
    Incident("pic_pression", 13, 10, 0.5),
    Incident("capteur_bloque", 15, 8, 4),
    Incident("fuite", 17, 20, 8),
    Incident("surchauffe", 20, 15, 4),
    Incident("usure_roulement", 22, 6, 18),
    Incident("pic_pression", 25, 12, 0.67),
    Incident("capteur_bloque", 27, 3, 5),
]
TRAIN_DAYS = 7


def _load(index: pd.DatetimeIndex) -> np.ndarray:
    """Charge machine : ~0,8 en journée (6 h-22 h), ~0,35 la nuit, transitions douces."""
    h = index.hour.to_numpy() + index.minute.to_numpy() / 60
    day = 1 / (1 + np.exp(-(h - 6) * 2)) - 1 / (1 + np.exp(-(h - 22) * 2))
    return 0.35 + 0.45 * day


def simulate(days: int = 30, seed: int = 42, shift_h: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (mesures, incidents). Mesures : timestamp, 4 capteurs, is_anomaly, event_id, event_type.

    `seed` change le bruit ; `shift_h` décale tous les incidents (jeu de validation indépendant).
    """
    rng = np.random.default_rng(seed)
    n = days * SAMPLES_PER_DAY
    idx = pd.date_range(START, periods=n, freq=f"{STEP_MIN}min")
    load = _load(idx)
    ambient = 2.0 * np.sin(2 * np.pi * np.arange(n) / (SAMPLES_PER_DAY * 7))  # lente variation

    df = pd.DataFrame(
        {
            "temperature_c": 55 + 12 * load + ambient + rng.normal(0, 0.8, n),
            "vibration_mm_s": 2.0 + 1.5 * load + rng.normal(0, 0.15, n),
            "pressure_bar": 6.0 + 0.8 * load + rng.normal(0, 0.10, n),
            "current_a": 12 + 10 * load + rng.normal(0, 0.4, n),
        },
        index=idx,
    )
    df["is_anomaly"] = 0
    df["event_id"] = -1
    df["event_type"] = ""

    rows = []
    for eid, inc in enumerate(INCIDENTS):
        a = int((inc.day * 24 + inc.hour + shift_h) * 60 / STEP_MIN)
        b = min(n, a + int(round(inc.duration_h * 60 / STEP_MIN)))
        m = b - a
        ramp = np.linspace(0, 1, m)  # montée progressive
        if inc.kind == "surchauffe":
            df.iloc[a:b, df.columns.get_loc("temperature_c")] += 16 * np.minimum(1, ramp * 1.6)
            df.iloc[a:b, df.columns.get_loc("current_a")] += 2.0 * ramp
        elif inc.kind == "usure_roulement":
            df.iloc[a:b, df.columns.get_loc("vibration_mm_s")] += 3.5 * ramp
            df.iloc[a:b, df.columns.get_loc("temperature_c")] += 2.0 * ramp
        elif inc.kind == "pic_pression":
            df.iloc[a:b, df.columns.get_loc("pressure_bar")] += 3.0 + rng.normal(0, 0.2, m)
        elif inc.kind == "capteur_bloque":
            col = df.columns.get_loc("temperature_c")
            df.iloc[a:b, col] = df.iloc[a, col]  # valeur figée
        elif inc.kind == "fuite":
            df.iloc[a:b, df.columns.get_loc("pressure_bar")] -= 1.8 * ramp
            df.iloc[a:b, df.columns.get_loc("current_a")] -= 1.5 * ramp
        df.iloc[a:b, df.columns.get_loc("is_anomaly")] = 1
        df.iloc[a:b, df.columns.get_loc("event_id")] = eid
        df.iloc[a:b, df.columns.get_loc("event_type")] = inc.kind
        rows.append(
            {"event_id": eid, "type": inc.kind, "start": idx[a], "end": idx[b - 1], "start_idx": a, "end_idx": b - 1}
        )

    df = df.round(3).rename_axis("timestamp").reset_index()
    return df, pd.DataFrame(rows)


def train_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Période saine utilisée pour l'apprentissage."""
    return df.iloc[: TRAIN_DAYS * SAMPLES_PER_DAY]
