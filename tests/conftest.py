import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import app, get_detector  # noqa: E402
from capteurs.detector import AnomalyDetector  # noqa: E402
from capteurs.simulate import simulate, train_slice  # noqa: E402


@pytest.fixture(scope="session")
def data():
    return simulate()


@pytest.fixture(scope="session")
def detector(data):
    return AnomalyDetector.fit(train_slice(data[0]), "zscore")


@pytest.fixture()
def client(detector):
    app.dependency_overrides[get_detector] = lambda: detector
    yield TestClient(app)
    app.dependency_overrides.clear()


def payload(df, a, b):
    rows = df.iloc[a:b]
    return {
        "readings": [
            {
                "timestamp": t.isoformat(),
                "temperature_c": r.temperature_c,
                "vibration_mm_s": r.vibration_mm_s,
                "pressure_bar": r.pressure_bar,
                "current_a": r.current_a,
            }
            for t, r in zip(rows.timestamp, rows.itertuples())
        ]
    }
