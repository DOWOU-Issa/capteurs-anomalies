"""API de détection d'anomalies : reçoit des mesures de capteurs, renvoie score et alertes.

Lancer : uvicorn api.main:app --reload   (depuis la racine du projet)
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from capteurs.detector import MIN_CONSECUTIVE, AnomalyDetector, cause_label, warmup
from capteurs.simulate import STEP_MIN

MODEL_PATH = Path(os.environ.get("MODEL_PATH", Path(__file__).resolve().parent.parent / "models" / "detector.joblib"))
MAX_READINGS = 5000

app = FastAPI(
    title="Détection d'anomalies sur capteurs industriels",
    description="Données fictives. Une mesure toutes les 5 minutes, heure locale de la machine.",
    version="1.0.0",
)


@lru_cache
def get_detector() -> AnomalyDetector:
    if not MODEL_PATH.exists():
        raise HTTPException(503, "Modèle absent : lancez `python -m capteurs.train` d'abord.")
    return AnomalyDetector.load(MODEL_PATH)


class Reading(BaseModel):
    timestamp: datetime
    temperature_c: float = Field(allow_inf_nan=False)
    vibration_mm_s: float = Field(allow_inf_nan=False)
    pressure_bar: float = Field(allow_inf_nan=False)
    current_a: float = Field(allow_inf_nan=False)


class DetectIn(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=MAX_READINGS)

    @field_validator("readings")
    @classmethod
    def regular_steps(cls, v: list[Reading]) -> list[Reading]:
        step = timedelta(minutes=STEP_MIN)
        for a, b in zip(v, v[1:]):
            if b.timestamp.replace(tzinfo=None) - a.timestamp.replace(tzinfo=None) != step:
                raise ValueError(
                    f"les mesures doivent être triées, sans trou, toutes les {STEP_MIN} minutes "
                    f"(problème entre {a.timestamp} et {b.timestamp})"
                )
        return v


class PointOut(BaseModel):
    timestamp: datetime
    score: float | None
    status: Literal["echauffement", "normal", "anomalie", "alerte"]
    main_cause: str | None = None


class SummaryOut(BaseModel):
    readings: int
    warmup_readings: int
    anomaly_points: int
    alert_points: int
    alert_episodes: int


class DetectOut(BaseModel):
    threshold: float
    results: list[PointOut]
    summary: SummaryOut


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model")
def model_info(det: AnomalyDetector = Depends(get_detector)) -> dict:
    return {
        "method": det.method,
        "threshold": round(det.threshold, 3),
        "warmup_readings": warmup,
        "min_consecutive_for_alert": MIN_CONSECUTIVE,
        "step_minutes": STEP_MIN,
    }


@app.post("/detect", response_model=DetectOut)
def detect(body: DetectIn, det: AnomalyDetector = Depends(get_detector)) -> DetectOut:
    df = pd.DataFrame([r.model_dump() for r in body.readings])
    df["timestamp"] = pd.to_datetime(df["timestamp"].map(lambda t: t.replace(tzinfo=None)))
    pred = det.predict(df)
    cause = det.explain(df)

    results, alert_episodes, prev_alert = [], 0, False
    for i, row in pred.iterrows():
        if math.isnan(row["score"]):
            status, score, main = "echauffement", None, None
        else:
            status = "alerte" if row["alert"] else "anomalie" if row["is_anomaly"] else "normal"
            score = round(float(row["score"]), 3)
            main = None
            if status != "normal":
                main = cause_label(cause[i])
        alert_episodes += int(row["alert"] and not prev_alert)
        prev_alert = bool(row["alert"])
        results.append(PointOut(timestamp=df["timestamp"][i], score=score, status=status, main_cause=main))

    return DetectOut(
        threshold=round(det.threshold, 3),
        results=results,
        summary=SummaryOut(
            readings=len(df),
            warmup_readings=int(sum(r.status == "echauffement" for r in results)),
            anomaly_points=int(pred["is_anomaly"].sum()),
            alert_points=int(pred["alert"].sum()),
            alert_episodes=alert_episodes,
        ),
    )
