"""Integration tests — full pipeline (analyzer, generator, classifier)
without HTTP, plus schema contracts and drift monitoring."""

from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi import HTTPException

from src.api.routes.v1.creatives import DriftMonitor, verify_api_key
from src.creative.analyzer import _rule_based_extract, extract_batch_claude
from src.creative.schemas import (
    AnalyzeRequest,
    ClassifierPrediction,
    CreativeFeatures,
    CreativeLabel,
    Emotion,
    ImprovementTip,
    LengthCategory,
    TrainingRow,
    Vertical,
)


# ═══════════════════════════════════════════════════════════════════════════
# Analyze endpoint (no HTTP)
# ═══════════════════════════════════════════════════════════════════════════
class TestAnalyzeEndpoint:
    @pytest.mark.asyncio
    async def test_has_features(self, analyzer):
        resp = await analyzer.analyze(AnalyzeRequest(text="Забери бонус 200%! Жми сейчас!", vertical=Vertical.gambling))
        assert isinstance(resp.features, CreativeFeatures)

    @pytest.mark.asyncio
    async def test_has_prediction(self, analyzer):
        resp = await analyzer.analyze(AnalyzeRequest(text="Забери бонус 200%! Жми сейчас!", vertical=Vertical.gambling))
        assert isinstance(resp.prediction, ClassifierPrediction)

    @pytest.mark.asyncio
    async def test_exactly_3_tips(self, analyzer):
        resp = await analyzer.analyze(AnalyzeRequest(text="Забери бонус 200%! Жми сейчас!", vertical=Vertical.gambling))
        assert len(resp.improvement_tips) == 3

    @pytest.mark.asyncio
    async def test_tips_have_valid_impacts(self, analyzer):
        resp = await analyzer.analyze(AnalyzeRequest(text="Забери бонус 200%! Жми сейчас!", vertical=Vertical.gambling))
        for tip in resp.improvement_tips:
            assert isinstance(tip, ImprovementTip)
            assert len(tip.impact) > 0

    @pytest.mark.asyncio
    async def test_sla_under_5s(self, analyzer):
        t0 = time.perf_counter()
        await analyzer.analyze(AnalyzeRequest(text="Бонус 300%! Регистрируйся и выигрывай!", vertical=Vertical.gambling))
        assert time.perf_counter() - t0 < 5.0

    @pytest.mark.asyncio
    async def test_weak_creative_classified_bad(self, analyzer, sample_weak_text):
        resp = await analyzer.analyze(AnalyzeRequest(text=sample_weak_text, vertical=Vertical.casino))
        assert resp.prediction.label == CreativeLabel.bad

    @pytest.mark.asyncio
    async def test_strong_creative_classified_good(self, analyzer, sample_strong_text):
        resp = await analyzer.analyze(AnalyzeRequest(text=sample_strong_text, vertical=Vertical.gambling))
        assert resp.prediction.label == CreativeLabel.good

    @pytest.mark.asyncio
    async def test_geo_and_vertical_accepted(self, analyzer):
        req = AnalyzeRequest(text="Бонус 200% на депозит! Успей забрать!", geo="DE", vertical=Vertical.betting)
        resp = await analyzer.analyze(req)
        assert resp.features is not None

    @pytest.mark.asyncio
    async def test_urgency_tip_for_neutral(self, analyzer, sample_weak_text):
        resp = await analyzer.analyze(AnalyzeRequest(text=sample_weak_text, vertical=Vertical.casino))
        assert "has_urgency" in [t.feature for t in resp.improvement_tips]


# ═══════════════════════════════════════════════════════════════════════════
# Generate endpoint (no HTTP)
# ═══════════════════════════════════════════════════════════════════════════
class TestGenerateEndpoint:
    def _req(self, n: int = 5):
        from src.creative.schemas import GenerateRequest
        return GenerateRequest(original_text="Old boring ad", offer="Bonus 300%", geo="RU", vertical=Vertical.gambling, n_variants=n)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("n", [1, 4, 5])
    async def test_returns_n_variants(self, generator, n):
        resp = await generator.generate(self._req(n))
        assert len(resp.variants) == n

    @pytest.mark.asyncio
    async def test_variants_scored(self, generator):
        resp = await generator.generate(self._req(3))
        for v in resp.variants:
            assert 0 <= v.predicted_ctr_percentile <= 100

    @pytest.mark.asyncio
    async def test_sorted_desc(self, generator):
        resp = await generator.generate(self._req(5))
        pcts = [v.predicted_ctr_percentile for v in resp.variants]
        assert pcts == sorted(pcts, reverse=True)

    @pytest.mark.asyncio
    async def test_top_performers_used(self, generator):
        resp = await generator.generate(self._req(3))
        assert resp.top_performers_used == 10

    @pytest.mark.asyncio
    async def test_variants_have_text(self, generator):
        for v in (await generator.generate(self._req(3))).variants:
            assert len(v.text) > 5

    @pytest.mark.asyncio
    async def test_variants_unique(self, generator):
        resp = await generator.generate(self._req(5))
        texts = [v.text for v in resp.variants]
        assert len(texts) == len(set(texts))

    @pytest.mark.asyncio
    async def test_upgrades_weak_creative(self, generator, clf):
        resp = await generator.generate(self._req(5))
        labels = [clf.predict(_rule_based_extract(v.text)).label for v in resp.variants]
        assert CreativeLabel.good in labels


# ═══════════════════════════════════════════════════════════════════════════
# Authentication
# ═══════════════════════════════════════════════════════════════════════════
class TestAuthentication:
    @pytest.mark.unit
    def test_valid_key(self):
        assert verify_api_key("test-key-123") == "test-key-123"

    @pytest.mark.unit
    @pytest.mark.parametrize("key", ["wrong-key", ""])
    def test_invalid_key_raises_401(self, key):
        with pytest.raises(HTTPException) as exc_info:
            verify_api_key(key)
        assert exc_info.value.status_code == 401


# ═══════════════════════════════════════════════════════════════════════════
# Batch benchmark
# ═══════════════════════════════════════════════════════════════════════════
class TestBatchBenchmark:
    @pytest.mark.asyncio
    @pytest.mark.slow
    async def test_100_ads_under_60s(self):
        texts = [f"Бонус {i}%! Жми и забирай сейчас!" for i in range(100)]
        t0 = time.perf_counter()
        results = await extract_batch_claude(texts)
        assert len(results) == 100
        assert time.perf_counter() - t0 < 60.0

    @pytest.mark.asyncio
    async def test_all_features_valid(self):
        results = await extract_batch_claude(["Бонус 200%!", "Играй сейчас!", "Уже 1000 игроков!"])
        for feat in results:
            assert isinstance(feat, CreativeFeatures)
            assert feat.emotion in list(Emotion)
            assert 1 <= feat.cta_strength <= 5


# ═══════════════════════════════════════════════════════════════════════════
# Contract schemas
# ═══════════════════════════════════════════════════════════════════════════
class TestContractSchemas:
    @pytest.mark.unit
    def test_creative_features_valid(self):
        f = CreativeFeatures(
            has_number=True, has_urgency=False, has_social_proof=True,
            emotion=Emotion.greed, cta_strength=3,
            length_category=LengthCategory.medium, key_benefit="bonus",
        )
        assert f.cta_strength == 3

    @pytest.mark.unit
    @pytest.mark.parametrize("cta", [0, 6])
    def test_cta_strength_out_of_bounds(self, cta):
        with pytest.raises(Exception):
            CreativeFeatures(
                has_number=True, has_urgency=False, has_social_proof=False,
                emotion=Emotion.neutral, cta_strength=cta,
                length_category=LengthCategory.short, key_benefit="x",
            )

    @pytest.mark.unit
    def test_classifier_prediction_bounds(self):
        with pytest.raises(Exception):
            ClassifierPrediction(label=CreativeLabel.good, predicted_ctr_percentile=101, confidence=0.5, top_feature="x")

    @pytest.mark.unit
    def test_confidence_bounds(self):
        with pytest.raises(Exception):
            ClassifierPrediction(label=CreativeLabel.good, predicted_ctr_percentile=50, confidence=1.5, top_feature="x")

    @pytest.mark.unit
    def test_analyze_request_strips_whitespace(self):
        req = AnalyzeRequest(text="   Hello world test   ", vertical=Vertical.gambling)
        assert req.text == "Hello world test"

    @pytest.mark.unit
    def test_training_row_cr_le_ctr(self):
        with pytest.raises(Exception):
            TrainingRow(ad_id=1, text="test", geo="RU", vertical=Vertical.gambling, ctr=0.01, cr=0.05)

    @pytest.mark.unit
    def test_improvement_tip_fields(self):
        tip = ImprovementTip(feature="urgency", suggestion="add it", impact="high")
        assert tip.feature == "urgency"


# ═══════════════════════════════════════════════════════════════════════════
# Drift monitor
# ═══════════════════════════════════════════════════════════════════════════
class TestDriftMonitor:
    @pytest.mark.unit
    def test_records_observations(self):
        dm = DriftMonitor()
        dm.record(50.0)
        dm.record(60.0)
        assert dm.stats["total_observations"] == 2

    @pytest.mark.unit
    def test_no_alert_on_stable_data(self):
        dm = DriftMonitor()
        rng = np.random.default_rng(42)
        for v in rng.normal(50, 10, size=200):
            dm.record(float(v))
        for v in rng.normal(50, 10, size=50):
            dm.record(float(v))
        assert dm.stats["drift_detected"] is False

    @pytest.mark.unit
    def test_alerts_on_distribution_shift(self):
        dm = DriftMonitor()
        rng = np.random.default_rng(42)
        for v in rng.normal(50, 10, size=200):
            dm.record(float(v))
        for _ in range(100):
            dm.record(90.0)
        assert dm.stats["drift_detected"] is True
