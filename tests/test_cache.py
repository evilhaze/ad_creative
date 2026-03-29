"""Tests for src.creative.cache — LRU cache with TTL and thread safety."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from src.creative.cache import FeatureCache, get_cache
from src.creative.schemas import CreativeFeatures, Emotion, LengthCategory


@pytest.fixture
def feat():
    return CreativeFeatures(
        has_number=True, has_urgency=False, has_social_proof=False,
        emotion=Emotion.greed, cta_strength=3,
        length_category=LengthCategory.medium, key_benefit="bonus",
        text="test",
    )


@pytest.fixture
def cache():
    return FeatureCache(max_size=10)


# ═══════════════════════════════════════════════════════════════════════════
# Basic operations
# ═══════════════════════════════════════════════════════════════════════════
class TestCacheBasics:
    @pytest.mark.unit
    def test_cache_hit(self, cache, feat):
        cache.set("Забери бонус 200%!", feat)
        result = cache.get("Забери бонус 200%!")
        assert result is not None
        assert result.emotion == Emotion.greed
        assert cache.stats["hits"] == 1 and cache.stats["misses"] == 0

    @pytest.mark.unit
    def test_cache_miss(self, cache):
        assert cache.get("never seen before text") is None
        assert cache.stats["misses"] == 1

    @pytest.mark.unit
    def test_clear(self, cache, feat):
        cache.set("a", feat)
        cache.clear()
        assert cache.stats["size"] == 0 and cache.stats["hits"] == 0

    @pytest.mark.unit
    def test_invalidate(self, cache, feat):
        cache.set("a", feat)
        cache.invalidate("a")
        assert cache.get("a") is None


# ═══════════════════════════════════════════════════════════════════════════
# LRU eviction
# ═══════════════════════════════════════════════════════════════════════════
class TestLRUEviction:
    @pytest.mark.unit
    def test_lru_eviction(self, feat):
        cache = FeatureCache(max_size=3)
        for i in range(3):
            cache.set(f"text_{i}", feat)
        cache.set("text_3", feat)
        assert cache.stats["size"] == 3
        assert cache.get("text_0") is None  # evicted

    @pytest.mark.unit
    def test_lru_access_refreshes(self, feat):
        cache = FeatureCache(max_size=3)
        cache.set("a", feat)
        cache.set("b", feat)
        cache.set("c", feat)
        cache.get("a")  # refresh "a"
        cache.set("d", feat)  # evicts "b"
        assert cache.get("a") is not None
        assert cache.get("b") is None


# ═══════════════════════════════════════════════════════════════════════════
# TTL expiry
# ═══════════════════════════════════════════════════════════════════════════
class TestTTLExpiry:
    @pytest.mark.unit
    def test_ttl_expiry(self, feat):
        cache = FeatureCache(max_size=10, ttl_seconds=0.1)
        cache.set("short-lived", feat)
        assert cache.get("short-lived") is not None
        time.sleep(0.15)
        assert cache.get("short-lived") is None
        assert cache.stats["misses"] > 0


# ═══════════════════════════════════════════════════════════════════════════
# Thread safety
# ═══════════════════════════════════════════════════════════════════════════
class TestThreadSafety:
    @pytest.mark.unit
    def test_thread_safety(self, feat):
        cache = FeatureCache(max_size=200)
        errors: list[Exception] = []

        def worker(tid: int):
            try:
                for i in range(50):
                    cache.set(f"t{tid}_i{i}", feat)
                    cache.get(f"t{tid}_i{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert cache.stats["size"] <= 200


# ═══════════════════════════════════════════════════════════════════════════
# Hit rate tracking
# ═══════════════════════════════════════════════════════════════════════════
class TestHitRateTracked:
    @pytest.mark.unit
    def test_hit_rate_tracked(self, cache, feat):
        cache.set("tracked", feat)
        for _ in range(3):
            cache.get("tracked")  # 3 hits
        cache.get("miss_1")
        cache.get("miss_2")  # 2 misses
        stats = cache.stats
        assert stats["hits"] == 3
        assert stats["misses"] == 2
        assert stats["hit_rate"] == pytest.approx(0.6, abs=0.01)


# ═══════════════════════════════════════════════════════════════════════════
# Integration with extract_batch_claude
# ═══════════════════════════════════════════════════════════════════════════
class TestCacheIntegration:
    @pytest.mark.asyncio
    async def test_second_call_uses_cache(self):
        import src.creative.cache as cache_mod
        cache_mod._cache_instance = None
        cache = get_cache()
        cache.clear()

        from src.creative.analyzer import extract_batch_claude

        texts = ["Бонус 100%!", "Играй сейчас!"]
        results1 = await extract_batch_claude(texts)
        assert cache.stats["misses"] == 2

        results2 = await extract_batch_claude(texts)
        assert cache.stats["hits"] == 2

        for r1, r2 in zip(results1, results2):
            assert r1.has_number == r2.has_number
            assert r1.emotion == r2.emotion


# ═══════════════════════════════════════════════════════════════════════════
# Singleton
# ═══════════════════════════════════════════════════════════════════════════
class TestGetCacheSingleton:
    @pytest.mark.unit
    def test_singleton(self):
        import src.creative.cache as cache_mod
        cache_mod._cache_instance = None
        assert get_cache() is get_cache()
