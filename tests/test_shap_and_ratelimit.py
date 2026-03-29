"""Tests for SHAP explainer, classifier persistence, token-bucket rate
limiter, and drift monitor thread safety."""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from src.api.routes.v1.creatives import DriftMonitor, TokenBucketRateLimiter
from src.creative.classifier import (
    ALL_FEATURES,
    CreativeClassifier,
    training_df_to_X,
)
from src.creative.shap_explainer import ShapExplanation, build_explainer


# ── Fixtures ───────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def X(df):
    return training_df_to_X(df)


@pytest.fixture(scope="module")
def explainer(clf, X):
    return build_explainer(clf._pipeline, X, ALL_FEATURES, n_samples=30)


@pytest.fixture(scope="module")
def expl(explainer, X):
    return explainer.explain(X.iloc[[0]])


# ═══════════════════════════════════════════════════════════════════════════
# SHAP explainer
# ═══════════════════════════════════════════════════════════════════════════
class TestShapExplainer:
    @pytest.mark.slow
    def test_efficiency_error_small(self, expl):
        assert expl.efficiency_error() < 0.10

    def test_base_value_in_range(self, explainer):
        assert 0.0 < explainer._base_value < 1.0

    def test_shap_values_shape(self, expl):
        assert expl.shap_values.shape == (len(ALL_FEATURES),)

    def test_predicted_prob_in_range(self, expl):
        assert 0.0 <= expl.predicted_prob <= 1.0

    def test_top_positive_sorted_desc(self, expl):
        vals = [v for _, v in expl.top_positive]
        assert vals == sorted(vals, reverse=True)

    def test_top_negative_sorted_asc(self, expl):
        vals = [v for _, v in expl.top_negative]
        assert vals == sorted(vals)

    def test_all_positive_values_positive(self, expl):
        assert all(v > 0 for _, v in expl.top_positive)

    def test_all_negative_values_negative(self, expl):
        assert all(v < 0 for _, v in expl.top_negative)

    def test_summary_contains_features(self, expl):
        text = expl.summary()
        assert "Prediction" in text and "Efficiency" in text

    @pytest.mark.slow
    def test_global_importance_normalized(self, explainer, X):
        gi = explainer.global_importance(X, n_instances=5)
        assert sum(gi.values()) == pytest.approx(1.0, abs=0.1)

    @pytest.mark.slow
    def test_global_importance_keys(self, explainer, X):
        gi = explainer.global_importance(X, n_instances=5)
        for feat in ALL_FEATURES:
            assert feat in gi


# ═══════════════════════════════════════════════════════════════════════════
# Classifier persistence
# ═══════════════════════════════════════════════════════════════════════════
class TestClassifierPersistence:
    def test_save_load_roundtrip(self, clf):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clf.joblib"
            clf.save(path)
            CreativeClassifier._instance = None
            loaded = CreativeClassifier.load(path)
            assert loaded._initialized
            assert loaded.train_auc == pytest.approx(clf.train_auc, abs=1e-6)

    def test_loaded_predictions_match(self, clf):
        from src.creative.analyzer import _rule_based_extract

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clf.joblib"
            clf.save(path)
            CreativeClassifier._instance = None
            loaded = CreativeClassifier.load(path)
            feat = _rule_based_extract("Забери бонус 200%! Жми сейчас!")
            assert clf.predict(feat).label == loaded.predict(feat).label


# ═══════════════════════════════════════════════════════════════════════════
# Token bucket rate limiter
# ═══════════════════════════════════════════════════════════════════════════
class TestTokenBucketRateLimiter:
    @pytest.mark.unit
    def test_initial_capacity(self):
        rl = TokenBucketRateLimiter(rate=10.0, capacity=5.0)
        for _ in range(5):
            ok, _ = rl.consume()
            assert ok is True

    @pytest.mark.unit
    def test_burst_exhaustion(self):
        rl = TokenBucketRateLimiter(rate=10.0, capacity=3.0)
        for _ in range(3):
            rl.consume()
        ok, _ = rl.consume()
        assert ok is False

    @pytest.mark.unit
    def test_refill_after_wait(self):
        rl = TokenBucketRateLimiter(rate=100.0, capacity=1.0)
        rl.consume()
        time.sleep(0.02)
        ok, _ = rl.consume()
        assert ok is True

    @pytest.mark.unit
    def test_retry_after_positive(self):
        rl = TokenBucketRateLimiter(rate=1.0, capacity=1.0)
        rl.consume()
        ok, retry = rl.consume()
        assert ok is False and retry > 0.0

    @pytest.mark.unit
    def test_thread_safety(self):
        rl = TokenBucketRateLimiter(rate=10000.0, capacity=200.0)
        results, errors = [], []

        def worker():
            try:
                for _ in range(50):
                    results.append(rl.consume())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(results) == 500


# ═══════════════════════════════════════════════════════════════════════════
# Drift monitor thread safety
# ═══════════════════════════════════════════════════════════════════════════
class TestDriftMonitorThreadSafety:
    @pytest.mark.unit
    def test_concurrent_no_crash(self):
        dm = DriftMonitor()
        errors = []

        def worker():
            try:
                for i in range(100):
                    dm.record(float(i))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert dm.stats["total_observations"] == 1000
