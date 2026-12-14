"""Détecteurs d'anomalies entraînés uniquement sur une période saine.

- `zscore`  (détecteur final) : plus grand écart normalisé parmi les variables, lisible par un technicien ;
- `iforest` (comparaison)     : Isolation Forest sur les mêmes variables.

Les deux utilisent la même règle de seuil : 99,9 % des mesures saines restent sous le seuil.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import WINDOW, build_features, normal_profile

MIN_CONSECUTIVE = 3  # une alerte = au moins 3 mesures anormales de suite (15 min)
warmup = WINDOW - 1  # mesures nécessaires avant le premier score

CAUSES = {
    "temperature_c": "température",
    "vibration_mm_s": "vibration",
    "pressure_bar": "pression",
    "current_a": "courant",
}


def cause_label(feature: str | None) -> str | None:
    """« pressure_bar_ecart_moy » -> « pression »."""
    if not feature or feature == "nan":
        return None
    for suffix in ("_ecart_moy", "_ecart", "_std"):
        feature = feature.removesuffix(suffix)
    return CAUSES.get(feature)


def consecutive_alerts(flags: np.ndarray, k: int = MIN_CONSECUTIVE) -> np.ndarray:
    """Vrai à partir de la k-ième mesure anormale consécutive (évite les fausses alertes isolées)."""
    flags = np.asarray(flags, dtype=bool)
    run = np.zeros(len(flags), dtype=int)
    for i, f in enumerate(flags):
        run[i] = run[i - 1] + 1 if f and i > 0 else int(f)
    return run >= k


@dataclass
class AnomalyDetector:
    method: str
    threshold: float
    columns: list[str]
    profile: pd.DataFrame
    mean: pd.Series
    std: pd.Series
    model: IsolationForest | None = None

    @classmethod
    def fit(cls, normal: pd.DataFrame, method: str = "zscore", quantile: float = 0.999, seed: int = 0):
        if method not in ("zscore", "iforest"):
            raise ValueError("method doit être 'zscore' ou 'iforest'")
        profile = normal_profile(normal)
        feats = build_features(normal, profile).dropna()
        det = cls(method, 0.0, list(feats.columns), profile, feats.mean(), feats.std())
        if method == "iforest":
            det.model = IsolationForest(n_estimators=300, random_state=seed).fit(feats)
        det.threshold = float(np.quantile(det._raw_score(feats), quantile))
        return det

    def _raw_score(self, feats: pd.DataFrame) -> np.ndarray:
        if self.method == "iforest":
            return -self.model.score_samples(feats[self.columns])
        return ((feats[self.columns] - self.mean) / self.std).abs().max(axis=1).to_numpy()

    def explain(self, df: pd.DataFrame) -> pd.Series:
        """Nom de la variable la plus éloignée du normal pour chaque mesure (méthode zscore)."""
        z = ((build_features(df, self.profile)[self.columns] - self.mean) / self.std).abs()
        return z.idxmax(axis=1).where(z.notna().all(axis=1))

    def score(self, df: pd.DataFrame) -> pd.Series:
        """Score d'anomalie par mesure (plus haut = plus anormal). NaN pendant l'échauffement."""
        feats = build_features(df, self.profile)
        ok = feats.notna().all(axis=1)
        s = pd.Series(np.nan, index=df.index)
        if ok.any():
            s[ok] = self._raw_score(feats[ok])
        return s

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        score = self.score(df)
        flag = (score > self.threshold).fillna(False).to_numpy()
        return pd.DataFrame(
            {"score": score, "is_anomaly": flag, "alert": consecutive_alerts(flag)}, index=df.index
        )

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "AnomalyDetector":
        return joblib.load(path)
