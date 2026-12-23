"""HTTP client for TopDeck.gg API v2 with strict dual-bucket rate limiting."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Iterator

import httpx

from . import TOPDECK_BASE_URL, USER_AGENT

log = logging.getLogger(__name__)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised after 5 consecutive HTTP 429 responses following waits."""


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, dt.timestamp() - time.time())
    except Exception:
        return None


class SlidingWindowLimiter:
    """Thread-safe request limiter combining a sliding window, min spacing, and concurrency cap."""

    def __init__(
        self,
        name: str,
        max_requests: int,
        window_seconds: float,
        min_interval: float,
        max_concurrency: int,
    ) -> None:
        self.name = name
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()
        self._next_allowed = 0.0
        self._sem = threading.BoundedSemaphore(max_concurrency)

    def _wait_for_slot(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                # Drop timestamps outside the sliding window.
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                wait_until = self._next_allowed
                if len(self._timestamps) >= self.max_requests:
                    wait_until = max(wait_until, self._timestamps[0] + self.window_seconds)
                if wait_until <= now:
                    self._timestamps.append(now)
                    self._next_allowed = now + self.min_interval
                    return
                sleep_for = wait_until - now
            if sleep_for > 0:
                time.sleep(min(sleep_for, 5.0))

    @contextmanager
    def slot(self) -> Iterator[None]:
        self._sem.acquire()
        try:
            self._wait_for_slot()
            yield
        finally:
            self._sem.release()


class TopDeckClient:
    """TopDeck.gg v2 client.

    POST tier: 5 req/min -> strict 13.0 s spacing, concurrency 1.
    GET tier: 50 req/min server-side -> 40 req/min token bucket, 1.5 s spacing,
              max concurrency 2.
    """

    def __init__(
        self,
        api_key: str,
        *,
        post_interval: float = 13.0,
        get_rpm: int = 40,
        get_concurrency: int = 2,
        timeout: float = 90.0,
        sleep_fn=time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("api_key required")
        self._api_key = api_key
        self._sleep = sleep_fn
        # 5 requests per 65 s with 13 s spacing == ~4.6 RPM, safely under the 5 RPM cap.
        self._post_limiter = SlidingWindowLimiter(
            "POST", max_requests=5, window_seconds=65.0,
            min_interval=post_interval, max_concurrency=1,
        )
        # Sliding window of get_rpm + min spacing spreads requests smoothly.
        self._get_limiter = SlidingWindowLimiter(
            "GET", max_requests=get_rpm, window_seconds=60.0,
            min_interval=60.0 / get_rpm, max_concurrency=get_concurrency,
        )
        self._client = httpx.Client(
            base_url=TOPDECK_BASE_URL,
            headers={
                # CRITICAL: raw key only, no "Bearer " prefix.
                "Authorization": self._api_key,
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            },
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
            follow_redirects=True,
        )
        self.get_calls = 0
        self.post_calls = 0
        self.get_429s = 0
        self.post_429s = 0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "TopDeckClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, *, json_body: dict | None = None) -> Any:
        limiter = self._post_limiter if method == "POST" else self._get_limiter
        consecutive_429 = 0
        transient_attempts = 0
        backoff_429 = [15.0, 30.0, 60.0, 120.0]
        while True:
            with limiter.slot():
                if method == "POST":
                    self.post_calls += 1
                else:
                    self.get_calls += 1
                try:
                    resp = self._client.request(method, path, json=json_body)
                except httpx.HTTPError as exc:
                    transient_attempts += 1
                    if transient_attempts >= 6:
                        raise RuntimeError(f"{method} {path} transport failure: {type(exc).__name__}") from exc
                    wait = min(60.0, 2.0 ** transient_attempts)
                    log.warning("%s %s transport error (%s); retrying in %.1fs",
                                method, path, type(exc).__name__, wait)
                    self._sleep(wait)
                    continue

            if resp.status_code == 429:
                consecutive_429 += 1
                if method == "POST":
                    self.post_429s += 1
                else:
                    self.get_429s += 1
                if consecutive_429 >= 5:
                    raise DailyQuotaExhaustedError(
                        f"5 consecutive HTTP 429 responses on {method} {path}; "
                        "checkpoint saved; potential UTC daily quota exhaustion."
                    )
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                wait = retry_after if retry_after is not None else backoff_429[min(consecutive_429 - 1, len(backoff_429) - 1)]
                log.warning("%s %s -> 429 (%d/5); sleeping %.1fs%s", method, path, consecutive_429,
                            wait, " (Retry-After)" if retry_after is not None else "")
                self._sleep(wait)
                continue

            if resp.status_code >= 500:
                transient_attempts += 1
                if transient_attempts >= 6:
                    raise RuntimeError(f"{method} {path} failed after retries: HTTP {resp.status_code}")
                wait = min(60.0, 2.0 ** transient_attempts)
                log.warning("%s %s -> HTTP %d; retrying in %.1fs", method, path, resp.status_code, wait)
                self._sleep(wait)
                continue

            if resp.status_code != 200:
                body_preview = resp.text[:300] if resp.text else ""
                raise RuntimeError(f"{method} {path} -> HTTP {resp.status_code}: {body_preview}")

            try:
                return resp.json()
            except ValueError as exc:
                raise RuntimeError(f"{method} {path} returned invalid JSON") from exc

    def post_tournaments(self, payload: dict) -> list[dict]:
        data = self._request("POST", "/v2/tournaments", json_body=payload)
        if not isinstance(data, list):
            raise RuntimeError(f"POST /v2/tournaments expected list, got {type(data).__name__}")
        return data

    def get_tournament(self, tid: str) -> dict:
        data = self._request("GET", f"/v2/tournaments/{tid}")
        if not isinstance(data, dict):
            raise RuntimeError(f"GET /v2/tournaments/{tid} expected object, got {type(data).__name__}")
        return data
