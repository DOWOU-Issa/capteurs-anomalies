"""Variables : écart au comportement normal de l'heure, sur une fenêtre glissante d'une heure."""
from __future__ import annotations

import pandas as pd

from .simulate import CHANNELS

WINDOW = 12  # 12 mesures x 5 min = 1 heure


def slot_of(timestamp: pd.Series) -> pd.Series:
    """Demi-heure de la journée (0..47)."""
    ts = pd.to_datetime(timestamp)
    return ts.dt.hour * 2 + ts.dt.minute // 30


def normal_profile(normal: pd.DataFrame) -> pd.DataFrame:
    """Valeur moyenne de chaque capteur par demi-heure, sur la période saine."""
    return normal.groupby(slot_of(normal["timestamp"]))[CHANNELS].mean()


def build_features(df: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """df : colonne `timestamp` + 4 capteurs, triés, une mesure toutes les 5 min.

    Pour chaque capteur : écart au profil normal, moyenne glissante de cet écart, et écart-type
    glissant de la mesure brute (un capteur figé a un écart-type nul). Les (WINDOW - 1) premières
    lignes n'ont pas assez d'historique : NaN.
    """
    expected = profile.loc[slot_of(df["timestamp"])].to_numpy()
    res = pd.DataFrame(df[CHANNELS].to_numpy() - expected, columns=[f"{c}_ecart" for c in CHANNELS], index=df.index)
    out = res.copy()
    for c in CHANNELS:
        out[f"{c}_ecart_moy"] = res[f"{c}_ecart"].rolling(WINDOW).mean()
        out[f"{c}_std"] = df[c].rolling(WINDOW).std()
    return out
