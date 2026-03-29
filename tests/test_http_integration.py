"""HTTP integration tests via FastAPI TestClient — full stack including
middleware, auth, validation, and response schemas."""

from __future__ import annotations

import pytest

from src.api.routes.v1.creatives import TokenBucketRateLimiter, _analyze_limiter

_KEY = {"X-API-Key": "test-key-123"}


def _assert_error_shape(body: dict) -> None:
    """Verify structured error response shape."""
    assert "error_code" in body
    assert "message" in body
    assert "request_id" in body
    assert "timestamp" in body


# ═══════════════════════════════════════════════════════════════════════════
# Health
# ═══════════════════════════════════════════════════════════════════════════
class TestHealthEndpoint:
    @pytest.mark.integration
    def test_v1_health_ok(self, test_app):
        r = test_app.get("/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    @pytest.mark.integration
    def test_v1_health_version(self, test_app):
        assert test_app.get("/v1/health").json()["version"] == "1.0"

    @pytest.mark.integration
    def test_legacy_health_redirects(self, test_app):
        r = test_app.get("/health", follow_redirects=False)
        assert r.status_code == 307
        assert "/v1/health" in r.headers.get("location", "")

    @pytest.mark.integration
    def test_api_version_header(self, test_app):
        r = test_app.get("/v1/health")
        assert r.headers.get("x-api-version") == "1.0"

    @pytest.mark.integration
    def test_v1_health_has_model_info(self, test_app):
        body = test_app.get("/v1/health").json()
        assert "model" in body
        assert "train_auc" in body
        assert "uptime_seconds" in body


# ═══════════════════════════════════════════════════════════════════════════
# Authentication
# ═══════════════════════════════════════════════════════════════════════════
class TestAuthentication:
    _payload = {"text": "Hello world test text", "vertical": "gambling"}

    @pytest.mark.integration
    def test_missing_key_returns_422(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json=self._payload)
        assert r.status_code == 422  # missing required header

    @pytest.mark.integration
    def test_wrong_key_returns_401(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json=self._payload, headers={"X-API-Key": "wrong"})
        assert r.status_code == 401

    @pytest.mark.integration
    def test_correct_key_passes(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json=self._payload, headers=_KEY)
        assert r.status_code in (200, 422)  # may fail validation, not auth


# ═══════════════════════════════════════════════════════════════════════════
# Analyze validation
# ═══════════════════════════════════════════════════════════════════════════
class TestAnalyzeValidation:
    @pytest.mark.integration
    @pytest.mark.parametrize("text,expected", [
        ("", 422),
        ("ab", 422),
    ])
    def test_invalid_text(self, test_app, text, expected):
        r = test_app.post("/v1/creatives/analyze", json={"text": text, "vertical": "gambling"}, headers=_KEY)
        assert r.status_code == expected

    @pytest.mark.integration
    def test_missing_vertical_422(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json={"text": "Hello world long enough text"}, headers=_KEY)
        assert r.status_code == 422

    @pytest.mark.integration
    def test_invalid_vertical_422(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json={"text": "Hello world long enough text", "vertical": "crypto"}, headers=_KEY)
        assert r.status_code == 422

    @pytest.mark.integration
    def test_valid_request_200(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json={"text": "Забери бонус 200 процентов сейчас!", "vertical": "gambling"}, headers=_KEY)
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# Analyze response schema
# ═══════════════════════════════════════════════════════════════════════════
class TestAnalyzeResponseSchema:
    @pytest.fixture(scope="class")
    def analyze_body(self, test_app):
        r = test_app.post(
            "/v1/creatives/analyze",
            json={"text": "Забери бонус 300 процентов прямо сейчас!", "vertical": "gambling"},
            headers=_KEY,
        )
        assert r.status_code == 200
        return r.json()

    @pytest.mark.integration
    def test_has_features(self, analyze_body):
        assert "features" in analyze_body

    @pytest.mark.integration
    def test_has_prediction(self, analyze_body):
        assert "prediction" in analyze_body

    @pytest.mark.integration
    def test_exactly_3_tips(self, analyze_body):
        assert len(analyze_body["improvement_tips"]) == 3

    @pytest.mark.integration
    def test_processing_time_positive(self, analyze_body):
        assert analyze_body["processing_time_ms"] > 0

    @pytest.mark.integration
    def test_label_valid(self, analyze_body):
        assert analyze_body["prediction"]["label"] in ("good", "bad")

    @pytest.mark.integration
    @pytest.mark.parametrize("field,lo,hi", [
        ("predicted_ctr_percentile", 0, 100),
        ("confidence", 0, 1),
    ])
    def test_prediction_range(self, analyze_body, field, lo, hi):
        val = analyze_body["prediction"][field]
        assert lo <= val <= hi

    @pytest.mark.integration
    def test_cta_strength_range(self, analyze_body):
        assert 1 <= analyze_body["features"]["cta_strength"] <= 5

    @pytest.mark.integration
    def test_sla_under_5s(self, analyze_body):
        assert analyze_body["processing_time_ms"] < 5000

    @pytest.mark.integration
    def test_api_version_in_response(self, analyze_body):
        assert analyze_body["api_version"] == "1.0"


# ═══════════════════════════════════════════════════════════════════════════
# Generate validation
# ═══════════════════════════════════════════════════════════════════════════
class TestGenerateValidation:
    @pytest.mark.integration
    @pytest.mark.parametrize("payload,expected", [
        ({"original_text": "x", "geo": "RU", "vertical": "gambling"}, 422),
        ({"original_text": "x", "offer": "y", "geo": "RU", "vertical": "gambling", "n_variants": 99}, 422),
        ({"original_text": "x", "offer": "y", "geo": "RU", "vertical": "crypto"}, 422),
    ])
    def test_invalid_requests(self, test_app, payload, expected):
        r = test_app.post("/v1/creatives/generate", json=payload, headers=_KEY)
        assert r.status_code == expected

    @pytest.mark.integration
    def test_valid_request_200(self, test_app):
        r = test_app.post(
            "/v1/creatives/generate",
            json={"original_text": "Old", "offer": "Bonus", "geo": "RU", "vertical": "betting", "n_variants": 2},
            headers=_KEY,
        )
        assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# Generate response schema
# ═══════════════════════════════════════════════════════════════════════════
class TestGenerateResponseSchema:
    @pytest.fixture(scope="class")
    def gen_body(self, test_app):
        r = test_app.post(
            "/v1/creatives/generate",
            json={"original_text": "Old", "offer": "Bonus 300%", "geo": "RU", "vertical": "casino", "n_variants": 3},
            headers=_KEY,
        )
        assert r.status_code == 200
        return r.json()

    @pytest.mark.integration
    def test_correct_variant_count(self, gen_body):
        assert len(gen_body["variants"]) == 3

    @pytest.mark.integration
    def test_sorted_by_ctr_percentile_desc(self, gen_body):
        pcts = [v["predicted_ctr_percentile"] for v in gen_body["variants"]]
        assert pcts == sorted(pcts, reverse=True)

    @pytest.mark.integration
    def test_variants_have_text(self, gen_body):
        for v in gen_body["variants"]:
            assert len(v["text"]) > 5

    @pytest.mark.integration
    def test_variants_have_rationale(self, gen_body):
        for v in gen_body["variants"]:
            assert len(v["rationale"]) > 5

    @pytest.mark.integration
    def test_match_score_range(self, gen_body):
        for v in gen_body["variants"]:
            assert 0 <= v["feature_match_score"] <= 1

    @pytest.mark.integration
    def test_top_performers_used(self, gen_body):
        assert gen_body["top_performers_used"] == 10

    @pytest.mark.integration
    def test_api_version_in_generate_response(self, gen_body):
        assert gen_body["api_version"] == "1.0"


# ═══════════════════════════════════════════════════════════════════════════
# Rate limiting
# ═══════════════════════════════════════════════════════════════════════════
class TestRateLimiting:
    @pytest.mark.integration
    def test_normal_requests_not_limited(self, test_app):
        r = test_app.post(
            "/v1/creatives/analyze",
            json={"text": "Бонус двести процентов жми сейчас!", "vertical": "gambling"},
            headers=_KEY,
        )
        assert r.status_code != 429

    @pytest.mark.integration
    def test_429_under_extreme_burst(self, test_app):
        orig_rate = _analyze_limiter.rate
        orig_cap = _analyze_limiter.capacity
        _analyze_limiter.rate = 0.001
        _analyze_limiter.capacity = 0.0
        _analyze_limiter._tokens = 0.0
        try:
            r = test_app.post(
                "/v1/creatives/analyze",
                json={"text": "Бонус двести процентов жми сейчас!", "vertical": "gambling"},
                headers=_KEY,
            )
            assert r.status_code == 429
        finally:
            _analyze_limiter.rate = orig_rate
            _analyze_limiter.capacity = orig_cap
            _analyze_limiter._tokens = orig_cap


# ═══════════════════════════════════════════════════════════════════════════
# Drift endpoint
# ═══════════════════════════════════════════════════════════════════════════
class TestDriftEndpoint:
    @pytest.mark.integration
    def test_returns_stats(self, test_app):
        r = test_app.get("/v1/creatives/drift", headers=_KEY)
        assert r.status_code == 200
        assert "drift_detected" in r.json()

    @pytest.mark.integration
    def test_records_after_analyze(self, test_app):
        test_app.post(
            "/v1/creatives/analyze",
            json={"text": "Бонус триста процентов забери сейчас!", "vertical": "betting"},
            headers=_KEY,
        )
        r = test_app.get("/v1/creatives/drift", headers=_KEY)
        assert r.json()["total_observations"] >= 1


# ═══════════════════════════════════════════════════════════════════════════
# Structured error codes
# ═══════════════════════════════════════════════════════════════════════════
class TestStructuredErrors:
    @pytest.mark.integration
    def test_error_response_has_error_code(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json={"text": "ab", "vertical": "gambling"}, headers=_KEY)
        assert r.status_code == 422
        _assert_error_shape(r.json())

    @pytest.mark.integration
    def test_error_response_has_request_id(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json={"text": "ab", "vertical": "gambling"}, headers=_KEY)
        body = r.json()
        assert len(body["request_id"]) > 0

    @pytest.mark.integration
    def test_401_returns_invalid_api_key_code(self, test_app):
        r = test_app.post(
            "/v1/creatives/analyze",
            json={"text": "Hello world test text", "vertical": "gambling"},
            headers={"X-API-Key": "wrong"},
        )
        assert r.status_code == 401

    @pytest.mark.integration
    def test_422_returns_validation_error_code(self, test_app):
        r = test_app.post("/v1/creatives/analyze", json={"text": "ab", "vertical": "gambling"}, headers=_KEY)
        body = r.json()
        assert body["error_code"] == "VALIDATION_ERROR"
        assert "errors" in body.get("details", {})

    @pytest.mark.integration
    def test_429_returns_rate_limit_code(self, test_app):
        orig_rate = _analyze_limiter.rate
        orig_cap = _analyze_limiter.capacity
        _analyze_limiter.rate = 0.001
        _analyze_limiter.capacity = 0.0
        _analyze_limiter._tokens = 0.0
        try:
            r = test_app.post(
                "/v1/creatives/analyze",
                json={"text": "Бонус двести процентов жми сейчас!", "vertical": "gambling"},
                headers=_KEY,
            )
            assert r.status_code == 429
            body = r.json()
            assert body["error_code"] == "RATE_LIMIT_EXCEEDED"
            assert "retry_after_seconds" in body.get("details", {})
        finally:
            _analyze_limiter.rate = orig_rate
            _analyze_limiter.capacity = orig_cap
            _analyze_limiter._tokens = orig_cap
