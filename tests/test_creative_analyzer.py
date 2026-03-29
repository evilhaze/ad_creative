"""Tests for src.creative.analyzer — rule-based extraction, Claude response
parsing, pattern analysis, schema contracts, and data-leakage checks."""

from __future__ import annotations

import pytest
import numpy as np

from src.creative.analyzer import (
    PatternAnalyzer,
    _parse_claude_response,
    _rule_based_extract,
    extract_batch_claude,
)
from src.creative.schemas import (
    AnalyzeRequest,
    CreativeFeatures,
    CreativeLabel,
    Emotion,
    LengthCategory,
    TrainingRow,
    Vertical,
)


# ═══════════════════════════════════════════════════════════════════════════
# Rule-based extraction
# ═══════════════════════════════════════════════════════════════════════════
class TestRuleBasedExtraction:
    """10 tests covering keyword / regex feature extraction."""

    @pytest.mark.unit
    def test_urgency_detected(self):
        feat = _rule_based_extract("Только сегодня! Успей забрать бонус!")
        assert feat.has_urgency is True

    @pytest.mark.unit
    def test_no_urgency_in_neutral(self):
        feat = _rule_based_extract("Онлайн-казино с лицензией. Широкий выбор игр.")
        assert feat.has_urgency is False

    @pytest.mark.unit
    def test_number_detected(self):
        feat = _rule_based_extract("Бонус 200% на первый депозит")
        assert feat.has_number is True

    @pytest.mark.unit
    def test_no_number(self):
        feat = _rule_based_extract("Играй и выигрывай каждый день!")
        assert feat.has_number is False

    @pytest.mark.unit
    def test_social_proof_detected(self):
        feat = _rule_based_extract("Уже 5000 игроков выиграли на этой неделе!")
        assert feat.has_social_proof is True

    @pytest.mark.unit
    @pytest.mark.parametrize("text,expected", [
        ("Забери свой бонус! Получи деньги без риска!", Emotion.greed),
        ("Почувствуй адреналин и азарт!", Emotion.excitement),
        ("Ты теряешь деньги! Не упусти шанс!", Emotion.fear),
    ])
    def test_emotion_detection(self, text, expected):
        feat = _rule_based_extract(text)
        assert feat.emotion == expected

    @pytest.mark.unit
    def test_length_short(self):
        feat = _rule_based_extract("Бонус ждёт тебя!")
        assert feat.length_category == LengthCategory.short

    @pytest.mark.unit
    def test_cta_scaling(self):
        weak = _rule_based_extract("Ставки на спорт.")
        strong = _rule_based_extract("Жми! Забери! Начни выигрывать прямо сейчас!")
        assert strong.cta_strength > weak.cta_strength


# ═══════════════════════════════════════════════════════════════════════════
# Claude response parser
# ═══════════════════════════════════════════════════════════════════════════
class TestClaudeResponseParser:
    _text = "Забери бонус 200%! Жми сейчас!"

    @pytest.mark.unit
    def test_valid_full_response(self):
        raw = {
            "has_number": True, "has_urgency": False, "has_social_proof": True,
            "emotion": "excitement", "cta_strength": 4,
            "length_category": "medium", "key_benefit": "freespins",
        }
        feat = _parse_claude_response(raw, self._text)
        assert feat.emotion == Emotion.excitement
        assert feat.cta_strength == 4
        assert feat.key_benefit == "freespins"

    @pytest.mark.unit
    @pytest.mark.parametrize("cta_val", [99, -1])
    def test_cta_clamped(self, cta_val):
        feat = _parse_claude_response({"cta_strength": cta_val}, self._text)
        assert 1 <= feat.cta_strength <= 5

    @pytest.mark.unit
    def test_invalid_emotion_fallback(self):
        feat = _parse_claude_response({"emotion": "RAGE"}, self._text)
        assert feat.emotion in list(Emotion)

    @pytest.mark.unit
    def test_bool_coercion(self):
        feat = _parse_claude_response({"has_number": 1, "has_urgency": 0}, self._text)
        assert feat.has_number is True
        assert feat.has_urgency is False

    @pytest.mark.unit
    def test_missing_length_fallback(self):
        feat = _parse_claude_response({"length_category": None}, self._text)
        assert feat.length_category in list(LengthCategory)


# ═══════════════════════════════════════════════════════════════════════════
# Batch extraction
# ═══════════════════════════════════════════════════════════════════════════
class TestBatchExtraction:
    @pytest.mark.asyncio
    async def test_batch_returns_correct_count(self):
        texts = ["Бонус 100%!", "Играй сейчас!", "Уже 5000 игроков!"]
        results = await extract_batch_claude(texts)
        assert len(results) == 3
        assert all(isinstance(f, CreativeFeatures) for f in results)


# ═══════════════════════════════════════════════════════════════════════════
# Pattern analyzer
# ═══════════════════════════════════════════════════════════════════════════
class TestPatternAnalyzer:
    def test_at_least_3_significant(self, df):
        pa = PatternAnalyzer(df)
        sig = pa.significant_patterns(alpha=0.05)
        assert len(sig) >= 3

    def test_urgency_significant(self, df):
        pa = PatternAnalyzer(df)
        results = pa.analyze()
        urg = [r for r in results if r["feature"] == "has_urgency"]
        assert len(urg) == 1
        assert urg[0]["p_value"] < 0.05

    def test_p_values_in_range(self, df):
        pa = PatternAnalyzer(df)
        for r in pa.analyze():
            assert 0.0 <= r["p_value"] <= 1.0


# ═══════════════════════════════════════════════════════════════════════════
# Data leakage
# ═══════════════════════════════════════════════════════════════════════════
class TestNoDataLeakage:
    def test_cv_and_train_auc_sanity(self, clf):
        best_type = clf._best_model_type
        cv_auc = clf._cv_results[best_type]
        assert cv_auc > 0.55, "CV AUC too low"
        assert cv_auc < 1.0, "CV AUC = 1.0 — likely data leakage"
        gap = clf.train_auc - cv_auc
        assert gap < 0.30, f"Train-CV gap {gap:.3f} too large"


# ═══════════════════════════════════════════════════════════════════════════
# Schema contracts
# ═══════════════════════════════════════════════════════════════════════════
class TestSchemaContracts:
    @pytest.mark.unit
    @pytest.mark.parametrize("text", ["     ", "ab"])
    def test_invalid_text_rejected(self, text):
        with pytest.raises(Exception):
            AnalyzeRequest(text=text, vertical=Vertical.gambling)

    @pytest.mark.unit
    def test_n_variants_clamped(self):
        from src.creative.schemas import GenerateRequest
        with pytest.raises(Exception):
            GenerateRequest(
                original_text="x", offer="y", geo="RU",
                vertical=Vertical.gambling, n_variants=99,
            )

    @pytest.mark.unit
    def test_cr_greater_than_ctr_rejected(self):
        with pytest.raises(Exception):
            TrainingRow(ad_id=1, text="t", geo="US", vertical=Vertical.casino, ctr=0.01, cr=0.05)

    @pytest.mark.unit
    def test_valid_training_row(self):
        row = TrainingRow(ad_id=1, text="t", geo="US", vertical=Vertical.casino, ctr=0.05, cr=0.01)
        assert row.cr <= row.ctr
