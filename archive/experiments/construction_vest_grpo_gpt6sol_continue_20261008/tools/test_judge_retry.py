"""Offline fault injection against the installed SDK and real frozen judge cache."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "preparation")]
from openai import OpenAI, APIStatusError, APITimeoutError, _base_client
import judge_protocol as protocol
import judge_retry
from launch_fulltrain import commands

httpx = getattr(_base_client, "httpx2", None) or _base_client.httpx


def error(status=503, headers=None):
    """Construct real SDK exceptions using a fake URL and no credentials."""
    request = httpx.Request("POST", "https://example.invalid/v1/responses")
    if status == "timeout":
        return APITimeoutError(request=request)
    return APIStatusError("fixture", response=httpx.Response(status, request=request, headers=headers),
                          body={"error": {"message": "SECRET_MUST_NOT_BE_LOGGED"}})


class RetryTests(unittest.TestCase):
    """Check transport policy boundaries, repeated payloads and RNG preservation."""

    def exercise(self, outcomes):
        """Call a scripted transport and capture attempts without real sleeping."""
        payload = {"model": "gpt-6-sol", "nested": {"text": "original"}}
        calls, events, sleeps = [], [], []
        iterator = iter(outcomes)

        def call(value):
            """Record input bytes and return or raise the next fixture."""
            calls.append(copy.deepcopy(value))
            result = next(iterator)
            if isinstance(result, Exception):
                raise result
            return result

        rng = random.getstate()
        try:
            value = judge_retry.call_with_retry(call, payload,
                      lambda event, **fields: events.append({"event": event, **fields}), sleeps.append)
        except Exception as exc:
            value = exc
        self.assertEqual(rng, random.getstate())
        self.assertTrue(all(item == payload for item in calls))
        self.assertNotIn("SECRET_MUST_NOT_BE_LOGGED", json.dumps(events))
        return value, calls, events, sleeps

    def test_503_then_timeout_then_success(self):
        """The same request survives both approved error types without RNG changes."""
        value, calls, events, sleeps = self.exercise([error(), error("timeout"), "ok"])
        self.assertEqual((value, len(calls), sleeps), ("ok", 3, [5, 15]))
        self.assertEqual(events[-1]["event"], "judge_transport_recovered")

    def test_exhaustion_has_four_attempts(self):
        """Three retries mean four total calls and an error, never a zero score."""
        value, calls, _, sleeps = self.exercise([error()] * 5)
        self.assertIsInstance(value, APIStatusError)
        self.assertEqual((len(calls), sleeps), (4, [5, 15, 30]))

    def test_other_errors_do_not_retry(self):
        """Credits/auth, other HTTP statuses and malformed output fail immediately."""
        for exc in [error(code) for code in (400, 401, 403, 408, 429, 500, 502, 504)] + [ValueError("bad")]:
            with self.subTest(error_type=type(exc).__name__, status=getattr(exc, "status_code", None)):
                value, calls, _, sleeps = self.exercise([exc, "unexpected"])
                self.assertIs(value, exc)
                self.assertEqual((len(calls), sleeps), (1, []))

    def test_retry_after_and_server_refusal(self):
        """Respect seconds/date/milliseconds and stop rather than retry too early."""
        now = datetime(2026, 10, 13, tzinfo=timezone.utc)
        cases = [({"Retry-After": "40"}, 40), ({"retry-after-ms": "12500"}, 12.5),
                 ({"Retry-After": "Tue, 13 Oct 2026 00:01:00 GMT"}, 60),
                 ({"Retry-After": "999"}, None), ({"Retry-After": "inf"}, None),
                 ({"x-should-retry": "false"}, None), ({"Retry-After": "bad"}, 5)]
        for headers, expected in cases:
            with self.subTest(headers=headers):
                self.assertEqual(judge_retry.retry_delay(error(headers=headers), 0, now), expected)

    def test_original_command_slice(self):
        """The extension preserves every original trainer CLI gate and --resume."""
        config = json.loads((ROOT / "configs/grpo_vest_fulltrain.json").read_text())
        cmd = commands(ROOT / "configs/grpo_vest_fulltrain.json", config, True)[2]
        self.assertEqual(cmd[4], "train")
        self.assertEqual(cmd[-1], "--resume")


class CacheIntegrationTests(unittest.TestCase):
    """Exercise SDK HTTP failures inside the real score_one transaction."""

    def setUp(self):
        """Use a disposable cache and local fake HTTP transport, never network."""
        self.folder = tempfile.TemporaryDirectory()
        self.original = protocol.CachedJudge._api
        self.config = json.loads((ROOT / "preparation/judge_config.json").read_text())
        judge_retry.install(protocol, "test-extension")
        self.judge = protocol.CachedJudge(self.config, self.folder.name, live=True)
        self.reference = {"source_situation": "Clear walkway", "hazard_name_target": "No Hazard Detected",
                          "existence_target": "Not exist"}
        self.calls = []

    def tearDown(self):
        """Release temporary locks and restore the class between independent tests."""
        self.judge.close()
        protocol.CachedJudge._api = self.original
        del protocol.CachedJudge._retry_extension_key
        self.folder.cleanup()

    def attach_http(self, outcomes):
        """Return fake Responses JSON through the installed SDK's HTTP parser."""
        iterator = iter(outcomes)

        def handler(request):
            """Capture identical HTTP bodies and inject a response or read timeout."""
            self.calls.append(request.content)
            result = next(iterator)
            if result == "timeout":
                raise httpx.ReadTimeout("fixture", request=request)
            if result != 200:
                return httpx.Response(result, json={"error": {"message": "fixture", "type": "server_error"}})
            return httpx.Response(200, json={"id": "resp_fixture", "object": "response", "created_at": 0,
                "status": "completed", "model": "gpt-6-sol", "usage": None,
                "output": [{"id": "msg_fixture", "type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "annotations": [],
                                         "text": json.dumps({"score": 1, "reason": "Agrees"})}]}]})

        self.judge.client = OpenAI(api_key="test-only-placeholder", base_url="https://example.invalid/v1",
                                  max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    def test_retry_commits_once_then_cache_reuses(self):
        """SDK 503 and timeout recover; cache hits make no additional HTTP calls."""
        self.attach_http([503, "timeout", 200])
        real_call = judge_retry.call_with_retry
        with patch.object(judge_retry, "call_with_retry",
                          side_effect=lambda call, payload, emit: real_call(call, payload, emit, lambda _: None)):
            self.assertEqual(self.judge.score_one(self.reference, "Not exist", "Assess", "existence"), 1)
            self.assertEqual(self.judge.score_one(self.reference, "Not exist", "Assess", "existence"), 1)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(len(set(self.calls)), 1)
        self.assertEqual(len(list(Path(self.folder.name).glob("score-*.json"))), 1)
        identity = json.loads((Path(self.folder.name) / "IDENTITY.json").read_text())
        self.assertEqual(identity["transport_kind"], "openai_responses")

    def test_exhaustion_commits_no_score(self):
        """Failed retries leave no score file and preserve the original error behavior."""
        self.attach_http([503] * 4)
        real_call = judge_retry.call_with_retry
        with patch.object(judge_retry, "call_with_retry",
                          side_effect=lambda call, payload, emit: real_call(call, payload, emit, lambda _: None)):
            with self.assertRaises(RuntimeError):
                self.judge.score_one(self.reference, "Not exist", "Assess", "existence")
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(list(Path(self.folder.name).glob("score-*.json")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
