"""Versioned, request-only retry extension for the frozen VEST judge."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import time

from openai import APIStatusError, APITimeoutError

POLICY = {
    "version": "vest-503-timeout-retry-v1",
    "max_retries": 3,
    "backoff_seconds": [5, 15, 30],
    "max_server_wait_seconds": 300,
    "retry_http_statuses": [503],
    "retry_exception": "APITimeoutError",
    "sdk_max_retries": 0,
}


def retry_delay(exc, retry_index, now=None):
    """Return a bounded delay, respecting server hints without using any RNG."""
    if not (isinstance(exc, APITimeoutError)
            or isinstance(exc, APIStatusError) and exc.status_code == 503):
        return None
    if retry_index >= POLICY["max_retries"]:
        return None
    headers = getattr(getattr(exc, "response", None), "headers", {})
    if headers.get("x-should-retry", "").lower() == "false":
        return None
    hints = []
    for header, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
        raw = headers.get(header)
        if raw is None:
            continue
        try:
            delay = float(raw) * scale
        except (TypeError, ValueError):
            if header != "retry-after":
                continue
            try:
                date = parsedate_to_datetime(raw)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                delay = (date - (now or datetime.now(timezone.utc))).total_seconds()
            except (TypeError, ValueError, OverflowError):
                continue
        if not math.isfinite(delay) or delay > POLICY["max_server_wait_seconds"]:
            return None
        hints.append(max(0, delay))
    return max([POLICY["backoff_seconds"][retry_index], *hints])


def call_with_retry(call, payload, emit, sleep=time.sleep):
    """Retry only transport failures; never replace an error with a reward."""
    for index in range(POLICY["max_retries"] + 1):
        try:
            result = call(payload)
        except Exception as exc:
            delay = retry_delay(exc, index)
            # Never log provider bodies, exception messages, headers or input text.
            emit("judge_transport_error", attempt=index + 1,
                 error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None),
                 retry_scheduled=delay is not None, wait_seconds=delay)
            if delay is None:
                raise
            sleep(delay)
        else:
            if index:
                emit("judge_transport_recovered", attempts=index + 1)
            return result
    raise AssertionError("Unreachable retry loop")


def install(protocol, extension_key):
    """Wrap only CachedJudge._api; payload, rubric and cache validation stay intact."""
    cls = protocol.CachedJudge
    if getattr(cls, "_retry_extension_key", None) is not None:
        raise RuntimeError("Retry extension already installed")
    original = cls._api

    def retry_api(self, payload):
        """Associate every attempt with the same existing request hash."""
        request_hash = protocol.digest({"identity": self.identity_key, "request": payload})

        def emit(name, **fields):
            """Append sanitized retry provenance to the existing judge event log."""
            protocol.event(self.cache / "events.jsonl", name, request_hash=request_hash,
                           extension_key=extension_key, **fields)

        return call_with_retry(lambda value: original(self, value), payload, emit)

    cls._api = retry_api
    cls._retry_extension_key = extension_key
