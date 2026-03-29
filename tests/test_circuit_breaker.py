"""Tests for src.creative.circuit_breaker."""

from __future__ import annotations

import threading
import time

import pytest

from src.creative.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    get_claude_circuit_breaker,
)


@pytest.fixture
def cb():
    return CircuitBreaker(failure_threshold=3, recovery_timeout=0.3, half_open_max_calls=2)


class TestClosedState:
    @pytest.mark.unit
    def test_closed_state_allows_calls(self, cb):
        result = cb.call(lambda: 42)
        assert result == 42
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.unit
    def test_stays_closed_on_occasional_failure(self, cb):
        """One failure shouldn't open the circuit."""
        with pytest.raises(ValueError):
            cb.call(lambda: (_ for _ in ()).throw(ValueError("boom")))
        assert cb.state == CircuitState.CLOSED


class TestOpenTransition:
    @pytest.mark.unit
    def test_opens_after_threshold_failures(self, cb):
        for _ in range(3):
            with pytest.raises(ValueError):
                cb.call(lambda: (_ for _ in ()).throw(ValueError("fail")))
        assert cb.state == CircuitState.OPEN

    @pytest.mark.unit
    def test_rejects_calls_when_open(self, cb):
        # Trip the breaker
        for _ in range(3):
            try:
                cb.call(lambda: (_ for _ in ()).throw(ValueError))
            except (ValueError, CircuitBreakerOpenError):
                pass

        assert cb.state == CircuitState.OPEN
        with pytest.raises(CircuitBreakerOpenError) as exc_info:
            cb.call(lambda: "should not execute")
        assert exc_info.value.retry_after >= 0


class TestHalfOpen:
    @pytest.mark.unit
    def test_transitions_to_half_open_after_timeout(self, cb):
        for _ in range(3):
            try:
                cb.call(lambda: (_ for _ in ()).throw(ValueError))
            except (ValueError, CircuitBreakerOpenError):
                pass
        assert cb.state == CircuitState.OPEN

        time.sleep(0.35)  # recovery_timeout = 0.3
        assert cb.state == CircuitState.HALF_OPEN

    @pytest.mark.unit
    def test_closes_after_successful_half_open(self, cb):
        # Open the circuit
        for _ in range(3):
            try:
                cb.call(lambda: (_ for _ in ()).throw(ValueError))
            except (ValueError, CircuitBreakerOpenError):
                pass

        time.sleep(0.35)

        # Successful probe calls (half_open_max_calls=2)
        assert cb.call(lambda: "ok1") == "ok1"
        assert cb.call(lambda: "ok2") == "ok2"
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.unit
    def test_reopens_on_half_open_failure(self, cb):
        for _ in range(3):
            try:
                cb.call(lambda: (_ for _ in ()).throw(ValueError))
            except (ValueError, CircuitBreakerOpenError):
                pass

        time.sleep(0.35)
        assert cb.state == CircuitState.HALF_OPEN

        with pytest.raises(RuntimeError):
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("probe failed")))
        assert cb.state == CircuitState.OPEN


class TestAsyncCall:
    @pytest.mark.asyncio
    async def test_async_call_success(self, cb):
        async def coro():
            return "async_ok"

        result = await cb.async_call(coro())
        assert result == "async_ok"
        assert cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_async_call_failure_opens(self, cb):
        async def failing():
            raise ConnectionError("timeout")

        for _ in range(3):
            with pytest.raises(ConnectionError):
                await cb.async_call(failing())

        assert cb.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_async_rejects_when_open(self, cb):
        async def failing():
            raise ConnectionError

        for _ in range(3):
            try:
                await cb.async_call(failing())
            except (ConnectionError, CircuitBreakerOpenError):
                pass

        with pytest.raises(CircuitBreakerOpenError):
            await cb.async_call(failing())


class TestThreadSafety:
    @pytest.mark.unit
    def test_thread_safety(self):
        cb = CircuitBreaker(failure_threshold=100, recovery_timeout=1.0)
        errors: list[Exception] = []

        def worker():
            try:
                for i in range(50):
                    try:
                        if i % 3 == 0:
                            cb.call(lambda: (_ for _ in ()).throw(ValueError))
                        else:
                            cb.call(lambda: "ok")
                    except (ValueError, CircuitBreakerOpenError):
                        pass
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        stats = cb.stats
        assert stats["total_calls"] == 1000
        assert stats["failures"] >= 0


class TestStatsTracking:
    @pytest.mark.unit
    def test_stats_tracking(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=0.2)

        # 2 successes
        cb.call(lambda: "a")
        cb.call(lambda: "b")

        # 3 failures → OPEN
        for _ in range(3):
            try:
                cb.call(lambda: (_ for _ in ()).throw(ValueError))
            except (ValueError, CircuitBreakerOpenError):
                pass

        # 1 rejected
        try:
            cb.call(lambda: "should fail")
        except CircuitBreakerOpenError:
            pass

        stats = cb.stats
        assert stats["state"] == "open"
        assert stats["failures"] == 3
        assert stats["total_calls"] == 6  # 2 ok + 3 fail + 1 rejected
        assert stats["rejected_calls"] == 1
        assert stats["last_failure_time"] is not None


class TestSingleton:
    @pytest.mark.unit
    def test_get_claude_circuit_breaker_singleton(self):
        import src.creative.circuit_breaker as mod
        mod._cb_instance = None
        a = get_claude_circuit_breaker()
        b = get_claude_circuit_breaker()
        assert a is b


class TestHealthIntegration:
    @pytest.mark.integration
    def test_health_includes_circuit_breaker(self, test_app):
        r = test_app.get("/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert "circuit_breaker" in body
        cb = body["circuit_breaker"]
        assert "state" in cb
        assert "failures" in cb
        assert "total_calls" in cb
        assert "rejected_calls" in cb
