import pytest

from api import limits
from api.limits import QuerySlots, RateLimiter, Slot


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_window_slides(monkeypatch):
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "2")
    clock = Clock()
    limiter = RateLimiter("QUERY_RATE_LIMIT_PER_MINUTE", clock=clock)
    assert limiter.check("a") is None
    clock.now += 10
    assert limiter.check("a") is None
    assert limiter.check("a") == pytest.approx(50)  # first hit leaves the window in 50 s
    clock.now += 50
    assert limiter.check("a") is None


def test_clients_are_limited_separately(monkeypatch):
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "1")
    limiter = RateLimiter("QUERY_RATE_LIMIT_PER_MINUTE", clock=Clock())
    assert limiter.check("a") is None
    assert limiter.check("b") is None
    assert limiter.check("a") is not None


def test_zero_turns_the_limit_off(monkeypatch):
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "0")
    limiter = RateLimiter("QUERY_RATE_LIMIT_PER_MINUTE", clock=Clock())
    assert all(limiter.check("a") is None for _ in range(1000))


def test_tracked_clients_are_bounded(monkeypatch):
    monkeypatch.setenv("QUERY_RATE_LIMIT_PER_MINUTE", "5")
    monkeypatch.setattr(limits, "MAX_TRACKED_CLIENTS", 3)
    clock = Clock()
    limiter = RateLimiter("QUERY_RATE_LIMIT_PER_MINUTE", clock=clock)
    for i in range(10):
        clock.now += 1
        limiter.check(f"client-{i}")
    assert len(limiter._hits) <= 3
    assert "client-9" in limiter._hits


@pytest.mark.parametrize("value", ["-1", "1.5", "many"])
def test_bad_settings_are_rejected(monkeypatch, value):
    monkeypatch.setenv("MAX_CONCURRENT_QUERIES", value)
    with pytest.raises(ValueError, match="MAX_CONCURRENT_QUERIES"):
        limits.validate_settings()


def test_slot_releases_once(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_QUERIES", "2")
    slots = QuerySlots()
    assert slots.try_acquire() and slots.try_acquire()
    assert not slots.try_acquire()
    slot = Slot(slots)
    slot.release()
    slot.release()  # a second path ending the same request must not free another slot
    assert slots.running == 1
