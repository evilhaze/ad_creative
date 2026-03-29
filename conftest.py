"""
Root conftest — session-scoped fixtures shared across all test files.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("API_KEY", "test-key-123")


# ── Data & model fixtures ──────────────────────────────────────────────────
@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    from src.creative.dataset import generate_dataset

    return generate_dataset(520)


@pytest.fixture(scope="session")
def clf(df):
    from src.creative.classifier import CreativeClassifier, get_classifier

    CreativeClassifier._instance = None
    return get_classifier(df)


@pytest.fixture(scope="session")
def analyzer(clf):
    from src.creative.analyzer import CreativeAnalyzer

    return CreativeAnalyzer(clf)


@pytest.fixture(scope="session")
def generator(clf, df):
    from src.creative.generator import CreativeGenerator

    return CreativeGenerator(clf, df)


# ── Sample texts ───────────────────────────────────────────────────────────
@pytest.fixture
def sample_strong_text() -> str:
    return "Только сегодня! Забери бонус 500%! Уже 10000 игроков выиграли! Жми!"


@pytest.fixture
def sample_weak_text() -> str:
    return "Онлайн-казино с лицензией. Широкий выбор игр."


# ── FastAPI TestClient ─────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def test_app(analyzer, generator):
    from fastapi.testclient import TestClient

    from src.api.main import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client
