"""
Unit tests for the in-memory exact-match answer cache.
"""

from service.cache import AnswerCache, make_cache_key, normalize_question
from service.schemas import AnswerResponse


def _response(text: str = "Jawaban", audio: str = "YmFzZTY0") -> AnswerResponse:
    return AnswerResponse(
        confidence="confident",
        text_answer=text,
        duration=1.0,
        audio_base64=audio,
        cached=False,
    )


def test_normalize_question_collapses_case_and_whitespace():
    """
    Normalize equivalent questions to the same cache key input.
    """
    assert normalize_question("  Di   Mana  Podcast? ") == "di mana podcast?"
    assert make_cache_key("Di mana podcast?") == make_cache_key(
        "  di   mana   podcast?  "
    )


def test_cache_returns_none_on_miss():
    """
    Return None when no entry exists.
    """
    cache = AnswerCache(maxsize=10, ttl_seconds=60)

    assert cache.get("Di mana podcast?") is None


def test_cache_stores_and_returns_copy():
    """
    Return a cached copy without exposing internal mutation.
    """
    cache = AnswerCache(maxsize=10, ttl_seconds=60)
    original = _response()

    cache.set("Di mana podcast?", original)
    cached = cache.get("Di mana podcast?")

    assert cached is not None
    assert cached.text_answer == original.text_answer
    assert cached.cached is False

    cached.text_answer = "changed"
    cached_again = cache.get("Di mana podcast?")
    assert cached_again is not None
    assert cached_again.text_answer == "Jawaban"


def test_cache_expires_entries(monkeypatch):
    """
    Drop entries after the configured TTL.
    """
    now = [100.0]
    monkeypatch.setattr("service.cache.time.monotonic", lambda: now[0])

    cache = AnswerCache(maxsize=10, ttl_seconds=10)
    cache.set("Di mana podcast?", _response())
    assert cache.get("Di mana podcast?") is not None

    now[0] = 111.0
    assert cache.get("Di mana podcast?") is None


def test_cache_evicts_least_recently_used_entry():
    """
    Evict the oldest unused entry when maxsize is exceeded.
    """
    cache = AnswerCache(maxsize=2, ttl_seconds=60)
    cache.set("q1", _response("a1"))
    cache.set("q2", _response("a2"))
    cache.get("q1")  # mark q1 as recently used
    cache.set("q3", _response("a3"))

    assert cache.get("q1") is not None
    assert cache.get("q2") is None
    assert cache.get("q3") is not None


def test_cache_delete_removes_only_target():
    """
    Delete a specific question entry and report whether it existed.
    """
    cache = AnswerCache(maxsize=10, ttl_seconds=60)
    cache.set("q1", _response("a1"))
    cache.set("q2", _response("a2"))

    assert cache.delete("q1") is True
    assert cache.delete("q1") is False
    assert cache.get("q1") is None
    assert cache.get("q2") is not None


def test_cache_does_not_store_tts_fallback_response():
    """
    Skip caching responses that have no synthesized audio.
    """
    cache = AnswerCache(maxsize=10, ttl_seconds=60)
    cache.set(
        "q1",
        AnswerResponse(
            confidence="confident",
            text_answer="Jawaban",
            duration=0.0,
            audio_base64="",
        ),
    )

    assert cache.get("q1") is None


def test_cache_disabled_when_maxsize_or_ttl_non_positive():
    """
    Treat non-positive size/ttl as disabled cache.
    """
    disabled_size = AnswerCache(maxsize=0, ttl_seconds=60)
    disabled_ttl = AnswerCache(maxsize=10, ttl_seconds=0)

    disabled_size.set("q", _response())
    disabled_ttl.set("q", _response())

    assert disabled_size.get("q") is None
    assert disabled_ttl.get("q") is None


def test_cache_begin_wait_finish_coalesces_inflight_miss():
    """
    Let one owner compute while other callers wait for the cached result.
    """
    cache = AnswerCache(maxsize=10, ttl_seconds=60)

    cached, owner = cache.begin("Di mana podcast?")
    assert cached is None
    assert owner is True

    cached2, owner2 = cache.begin("Di mana podcast?")
    assert cached2 is None
    assert owner2 is False

    cache.set("Di mana podcast?", _response("A"))
    cache.finish("Di mana podcast?")

    waited = cache.wait("Di mana podcast?", timeout_seconds=0.1)
    assert waited is not None
    assert waited.text_answer == "A"
