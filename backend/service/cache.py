"""
In-memory response cache for repeated /api/answer questions.

The cache stores normalized-question hits for a bounded time to avoid repeating
retrieval, LLM generation, and TTS synthesis for identical user requests.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from service.schemas import AnswerResponse


def normalize_question(question: str) -> str:
    """
    Normalize a question for stable exact-match cache keys.
    """
    return " ".join(question.casefold().split())


def make_cache_key(question: str) -> str:
    """
    Build a deterministic hash key from a normalized question.
    """
    normalized = normalize_question(question)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class _CacheEntry:
    value: AnswerResponse
    expires_at: float


class AnswerCache:
    """
    Thread-safe in-memory TTL+LRU cache for answer responses.
    """

    def __init__(self, maxsize: int = 128, ttl_seconds: int = 3600):
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._inflight: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """
        Report whether caching is active for the current configuration.
        """
        return self.maxsize > 0 and self.ttl_seconds > 0

    def _is_expired(self, entry: _CacheEntry, now: float) -> bool:
        return entry.expires_at <= now

    def _prune_expired(self, now: float) -> None:
        expired_keys = [
            key
            for key, entry in self._entries.items()
            if self._is_expired(entry, now)
        ]
        for key in expired_keys:
            self._entries.pop(key, None)

    def _get_locked(self, key: str, now: float) -> AnswerResponse | None:
        entry = self._entries.get(key)
        if entry is None:
            return None

        if self._is_expired(entry, now):
            self._entries.pop(key, None)
            return None

        self._entries.move_to_end(key)
        return entry.value.model_copy(deep=True)

    def get(self, question: str) -> AnswerResponse | None:
        """
        Return a cached response for a question, or None on miss/expiry.
        """
        if not self.enabled:
            return None

        key = make_cache_key(question)
        now = time.monotonic()

        with self._lock:
            return self._get_locked(key, now)

    def begin(self, question: str) -> tuple[AnswerResponse | None, bool]:
        """
        Return a cached hit, or claim miss ownership for a single worker.

        The second value is True when the caller owns generation and must call
        ``finish``. Other callers get (None, False) and should ``wait``.
        """
        if not self.enabled:
            return None, True

        key = make_cache_key(question)
        now = time.monotonic()

        with self._lock:
            cached = self._get_locked(key, now)
            if cached is not None:
                return cached, False

            if key in self._inflight:
                return None, False

            self._inflight[key] = threading.Event()
            return None, True

    def wait(self, question: str, timeout_seconds: float = 30.0) -> AnswerResponse | None:
        """
        Wait for an in-flight generation and return its cached result if any.
        """
        if not self.enabled:
            return None

        key = make_cache_key(question)

        with self._lock:
            event = self._inflight.get(key)
            if event is None:
                return self._get_locked(key, time.monotonic())

        event.wait(timeout=timeout_seconds)

        with self._lock:
            return self._get_locked(key, time.monotonic())

    def finish(self, question: str) -> None:
        """
        Release waiters for an in-flight generation.
        """
        key = make_cache_key(question)

        with self._lock:
            event = self._inflight.pop(key, None)

        if event is not None:
            event.set()

    def set(self, question: str, response: AnswerResponse) -> None:
        """
        Store a cacheable response for a normalized question.
        """
        if not self.enabled:
            return
        if not self._is_cacheable(response):
            return

        key = make_cache_key(question)
        now = time.monotonic()

        with self._lock:
            self._prune_expired(now)
            self._entries[key] = _CacheEntry(
                value=response.model_copy(deep=True, update={"cached": False}),
                expires_at=now + self.ttl_seconds,
            )
            self._entries.move_to_end(key)

            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def delete(self, question: str) -> bool:
        """
        Remove one cached question entry. Return True when an entry existed.
        """
        key = make_cache_key(question)

        with self._lock:
            return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        """
        Remove all cached entries.
        """
        with self._lock:
            self._entries.clear()
            events = list(self._inflight.values())
            self._inflight.clear()

        for event in events:
            event.set()

    @staticmethod
    def _is_cacheable(response: AnswerResponse) -> bool:
        # Do not cache TTS-failure fallbacks; they should be retried.
        return not (response.audio_base64 == "" and response.duration == 0.0)
