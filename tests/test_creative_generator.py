"""Tests for src.creative.generator — feature matching, rule-based
generation, and classifier-scored variant generation."""

from __future__ import annotations

import numpy as np
import pytest

from src.creative.analyzer import _rule_based_extract
from src.creative.generator import (
    _cosine_similarity,
    _feat_to_vector,
    _feature_match_score,
    _generate_rule_based,
)
from src.creative.schemas import GenerateRequest, Vertical


# ═══════════════════════════════════════════════════════════════════════════
# Feature match score
# ═══════════════════════════════════════════════════════════════════════════
class TestFeatureMatchScore:
    @pytest.mark.unit
    def test_identical_vectors_score_1(self):
        feat = _rule_based_extract("Забери бонус 200%! Жми сейчас!")
        vec = _feat_to_vector(feat)
        assert _cosine_similarity(vec, vec) == pytest.approx(1.0, abs=1e-5)

    @pytest.mark.unit
    def test_opposite_vectors_below_085(self):
        a = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        b = np.array([0.0, 0.0, 0.0, 3.0, 0.2, 0.0])
        assert _cosine_similarity(a, b) < 0.85

    @pytest.mark.unit
    def test_match_score_range(self):
        feat = _rule_based_extract("Бонус 200%!")
        profiles = [_feat_to_vector(_rule_based_extract("Забери 100%! Жми!"))]
        score = _feature_match_score(feat, profiles)
        assert 0.0 <= score <= 1.0

    @pytest.mark.unit
    def test_good_creative_matches_better_than_poor(self, df):
        top10 = df.nlargest(10, "ctr")
        profiles = [_feat_to_vector(_rule_based_extract(r["text"])) for _, r in top10.iterrows()]
        good = _rule_based_extract("Только сегодня! Забери бонус 300%! Жми и выигрывай!")
        poor = _rule_based_extract("Ставки на спорт.")
        assert _feature_match_score(good, profiles) > _feature_match_score(poor, profiles)


# ═══════════════════════════════════════════════════════════════════════════
# Rule-based generator
# ═══════════════════════════════════════════════════════════════════════════
class TestRuleBasedGenerator:
    @pytest.fixture
    def top_perf(self, df):
        return df.nlargest(10, "ctr")[["text", "ctr"]].to_dict("records")

    @pytest.mark.unit
    @pytest.mark.parametrize("n", [1, 3, 7])
    def test_returns_n_variants(self, top_perf, n):
        variants = _generate_rule_based("Bonus", "RU", Vertical.gambling, top_perf, n)
        assert len(variants) == n

    @pytest.mark.unit
    def test_each_has_text_and_rationale(self, top_perf):
        for v in _generate_rule_based("Bonus", "RU", Vertical.betting, top_perf, 5):
            assert len(v["text"]) > 10
            assert len(v["rationale"]) > 10

    @pytest.mark.unit
    def test_offer_injected(self, top_perf):
        texts = " ".join(v["text"] for v in _generate_rule_based("SuperOffer", "DE", Vertical.casino, top_perf, 5))
        assert "SuperOffer" in texts

    @pytest.mark.unit
    def test_variants_unique(self, top_perf):
        texts = [v["text"] for v in _generate_rule_based("Bonus", "RU", Vertical.gambling, top_perf, 5)]
        assert len(texts) == len(set(texts))


# ═══════════════════════════════════════════════════════════════════════════
# Generator with classifier
# ═══════════════════════════════════════════════════════════════════════════
class TestGeneratorWithClassifier:
    @pytest.mark.asyncio
    async def test_scored_variants(self, generator):
        req = GenerateRequest(
            original_text="Old ad", offer="Bonus 300%",
            geo="RU", vertical=Vertical.gambling, n_variants=5,
        )
        resp = await generator.generate(req)
        assert len(resp.variants) == 5
        for v in resp.variants:
            assert 0 <= v.predicted_ctr_percentile <= 100
            assert 0 <= v.feature_match_score <= 1
            assert v.features is not None

    @pytest.mark.asyncio
    async def test_sorted_desc_by_percentile(self, generator):
        req = GenerateRequest(
            original_text="Old", offer="Bonus",
            geo="RU", vertical=Vertical.betting, n_variants=5,
        )
        resp = await generator.generate(req)
        pcts = [v.predicted_ctr_percentile for v in resp.variants]
        assert pcts == sorted(pcts, reverse=True)
