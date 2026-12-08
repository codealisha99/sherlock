"""Behavioral tests for OpenRouterProvider, LLMGateway, QuotaManager spend limits,
streaming reliability, concurrency safety, and Milestone 1 regression fixes.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.llm.gateway import LLMGateway
from app.llm.models import GenerationRequest
from app.llm.providers.openrouter_provider import OpenRouterProvider
from app.llm.quota_manager import QuotaManager
from app.orchestrator.orchestrator import Orchestrator
from app.indexer import RepositoryIndexer
from config import SherlockConfig


def _make_cfg(tmp_dir: Path, **overrides) -> SherlockConfig:
    defaults = {
        "index_db_path": tmp_dir / "index" / "sherlock.db",
        "llm_quota_db_path": tmp_dir / "index" / "llm_quota.db",
        "workspace_dir": tmp_dir / "workspace",
        "openrouter_api_key": "sk-or-secret-test-key-12345",
        "openrouter_model": "openai/gpt-4o-mini",
        "openrouter_max_retries": 2,
        "llm_enabled": True,
    }
    defaults.update(overrides)
    return SherlockConfig(**defaults)


class TestOpenRouterProviderHTTP(unittest.TestCase):
    """Tests OpenRouterProvider using httpx.MockTransport (full HTTP/SSE stack)."""

    def test_successful_generation_and_confirmed_cost(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["Authorization"], "Bearer sk-or-secret-test-key-12345")
            body = json.loads(request.content.decode("utf-8"))
            self.assertEqual(body["model"], "openai/gpt-4o-mini")
            return httpx.Response(
                200,
                json={
                    "id": "gen-1",
                    "model": "openai/gpt-4o-mini",
                    "choices": [{"message": {"content": "Hello [S1]."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15, "cost": 0.00042},
                },
            )

        provider = OpenRouterProvider(
            api_key="sk-or-secret-test-key-12345",
            model="openai/gpt-4o-mini",
            transport=httpx.MockTransport(handler),
        )
        res = provider.generate(GenerationRequest(messages=[{"role": "user", "content": "Hi"}]))
        self.assertIsNone(res.error)
        self.assertEqual(res.text, "Hello [S1].")
        self.assertEqual(res.usage.provider_input, 120)
        self.assertEqual(res.usage.provider_output, 15)
        self.assertAlmostEqual(res.usage.confirmed_cost_usd, 0.00042)
        self.assertEqual(res.usage.cost_status, "confirmed")

    def test_missing_provider_cost_stays_unknown(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-4o-mini",
                    "choices": [{"message": {"content": "Ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                },
            )

        provider = OpenRouterProvider(
            api_key="sk-or-secret-test-key-12345",
            model="openai/gpt-4o-mini",
            transport=httpx.MockTransport(handler),
        )
        res = provider.generate(GenerationRequest(messages=[{"role": "user", "content": "Hi"}]))
        self.assertIsNone(res.usage.confirmed_cost_usd)
        self.assertEqual(res.usage.cost_status, "unknown")

    def test_auth_failure_scrubs_api_key(self):
        secret = "sk-or-super-secret-xyz"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text=f"Invalid key: {secret}")

        provider = OpenRouterProvider(
            api_key=secret,
            model="openai/gpt-4o-mini",
            max_retries=0,
            transport=httpx.MockTransport(handler),
        )
        res = provider.generate(GenerationRequest(messages=[{"role": "user", "content": "Hi"}]))
        self.assertIsNotNone(res.error)
        self.assertEqual(res.error_category, "auth")
        self.assertNotIn(secret, res.error)
        self.assertNotIn(secret, repr(provider))

    def test_missing_model_fails_without_http(self):
        called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={})

        provider = OpenRouterProvider(
            api_key="sk-or-test",
            model="",
            transport=httpx.MockTransport(handler),
        )
        res = provider.generate(GenerationRequest(messages=[{"role": "user", "content": "Hi"}]))
        self.assertFalse(called)
        self.assertEqual(res.error_category, "provider")
        self.assertIn("model", res.error.lower())

    def test_retry_on_429_and_timeout(self):
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ReadTimeout("timed out")
            if attempts == 2:
                return httpx.Response(429, json={"error": {"message": "rate limit"}})
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-4o-mini",
                    "choices": [{"message": {"content": "Recovered"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "cost": 0.0001},
                },
            )

        provider = OpenRouterProvider(
            api_key="sk-or-test",
            model="openai/gpt-4o-mini",
            max_retries=2,
            transport=httpx.MockTransport(handler),
        )
        with patch("app.llm.providers.openrouter_provider.time.sleep"):
            res = provider.generate(GenerationRequest(messages=[{"role": "user", "content": "Hi"}]))
        self.assertIsNone(res.error)
        self.assertEqual(res.text, "Recovered")
        self.assertEqual(res.retries, 2)

    def test_sse_streaming_and_usage_extraction(self):
        sse_body = (
            'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":2,"cost":0.00005}}\n\n'
            'data: [DONE]\n\n'
        ).encode("utf-8")

        class _AsyncMockTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, content=sse_body)

        provider = OpenRouterProvider(
            api_key="sk-or-test",
            model="openai/gpt-4o-mini",
            async_transport=_AsyncMockTransport(),
        )

        async def _collect():
            chunks = []
            async for ch in provider.generate_stream(
                GenerationRequest(messages=[{"role": "user", "content": "Hi"}])
            ):
                chunks.append(ch)
            return chunks

        chunks = asyncio.run(_collect())
        text_chunks = [c for c in chunks if not c.startswith("__")]
        usage_chunks = [c for c in chunks if c.startswith("__usage__:")]
        self.assertEqual("".join(text_chunks), "Hello world")
        self.assertEqual(len(usage_chunks), 1)
        usage_data = json.loads(usage_chunks[0][len("__usage__:") :].strip().removesuffix("__"))
        self.assertEqual(usage_data["provider_input"], 20)
        self.assertEqual(usage_data["provider_output"], 2)
        self.assertAlmostEqual(usage_data["confirmed_cost_usd"], 0.00005)
        self.assertEqual(usage_data["cost_status"], "confirmed")


class TestQuotaSpendAndConcurrency(unittest.TestCase):
    """Tests authoritative spend limits, concurrency safety, and fail-closed behavior."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_quota_test_"))
        self.db_path = self.tmp_dir / "llm_quota.db"

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_monthly_per_request_and_per_analysis_spend_limits(self):
        qm = QuotaManager(
            db_path=self.db_path,
            monthly_spend_limit_usd=0.10,
            per_request_spend_limit_usd=0.05,
            per_analysis_spend_limit_usd=0.07,
            max_concurrent_requests=5,
        )
        try:
            # Exceeds per-request limit
            d0 = qm.check_and_reserve("r0", 100, 100, "rag_answer", estimated_cost_usd=0.06)
            self.assertFalse(d0.allowed)
            self.assertEqual(d0.reason, "per_request_spend_limit_exceeded")

            # Within limits for analysis A
            d1 = qm.check_and_reserve("r1", 100, 100, "agent", estimated_cost_usd=0.04, analysis_id="A")
            self.assertTrue(d1.allowed)
            qm.reconcile(d1.reservation_id, 100, 50, actual_cost_usd=0.04, cost_status="confirmed")

            # Second call for analysis A would exceed 0.07 per-analysis limit
            d2 = qm.check_and_reserve("r2", 100, 100, "agent", estimated_cost_usd=0.04, analysis_id="A")
            self.assertFalse(d2.allowed)
            self.assertEqual(d2.reason, "per_analysis_spend_limit_exceeded")

            # Analysis B is separate and succeeds, bringing monthly confirmed to 0.08
            d3 = qm.check_and_reserve("r3", 100, 100, "agent", estimated_cost_usd=0.04, analysis_id="B")
            self.assertTrue(d3.allowed)
            qm.reconcile(d3.reservation_id, 100, 50, actual_cost_usd=0.04, cost_status="confirmed")

            # Next call (0.03) would exceed monthly 0.10 limit
            d4 = qm.check_and_reserve("r4", 100, 100, "agent", estimated_cost_usd=0.03, analysis_id="C")
            self.assertFalse(d4.allowed)
            self.assertEqual(d4.reason, "monthly_spend_limit_exceeded")
        finally:
            qm.close()

    def test_concurrent_requests_cannot_overspend_monthly_limit(self):
        qm = QuotaManager(
            db_path=self.db_path,
            monthly_spend_limit_usd=0.10,
            max_concurrent_requests=20,
            daily_request_budget=100,
            per_minute_request_limit=100,
        )
        try:
            def try_reserve(idx: int) -> bool:
                d = qm.check_and_reserve(f"req-{idx}", 10, 10, "rag_answer", estimated_cost_usd=0.03)
                return d.allowed

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                outcomes = list(pool.map(try_reserve, range(10)))

            # At 0.03 per call and 0.10 monthly cap, at most 3 concurrent calls may be admitted.
            self.assertEqual(sum(outcomes), 3)
        finally:
            qm.close()

    def test_estimated_cost_never_recorded_as_confirmed(self):
        qm = QuotaManager(db_path=self.db_path, monthly_spend_limit_usd=1.00)
        try:
            d = qm.check_and_reserve("r1", 50, 50, "rag_answer", estimated_cost_usd=0.05)
            self.assertTrue(d.allowed)
            qm.reconcile(d.reservation_id, 50, 20, actual_cost_usd=None, cost_status="unknown")
            summary = qm.get_usage_summary()
            self.assertEqual(summary["monthly_confirmed_cost_usd"], 0.0)
            self.assertEqual(summary["monthly_reserved_cost_usd"], 0.0)
        finally:
            qm.close()

    def test_fail_closed_when_quota_db_unreadable(self):
        qm = QuotaManager(db_path=self.db_path, monthly_spend_limit_usd=1.00)
        try:
            with patch.object(qm, "_connect", side_effect=sqlite3.OperationalError("disk I/O error")):
                d = qm.check_and_reserve("r1", 50, 50, "rag_answer", estimated_cost_usd=0.01)
            self.assertFalse(d.allowed)
            self.assertEqual(d.reason, "quota_verification_failed")
        finally:
            qm.close()


class TestGatewayRegressionsAndOffline(unittest.TestCase):
    """Regression tests for Milestone 1 fixes and deterministic offline mode."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_gw_reg_"))

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_streaming_quota_exceeded_returns_async_iterable(self):
        cfg = _make_cfg(self.tmp_dir, llm_daily_request_budget=0)
        gw = LLMGateway(cfg)
        try:
            async def _collect():
                chunks = []
                async for ch in gw.generate_stream(
                    GenerationRequest(messages=[{"role": "user", "content": "Hi"}])
                ):
                    chunks.append(ch)
                return chunks

            chunks = asyncio.run(_collect())
            self.assertEqual(len(chunks), 1)
            self.assertTrue(chunks[0].startswith("__error__:"))
            self.assertIn("budget", chunks[0])
        finally:
            gw.close()

    def test_streaming_reconcile_completes_without_start_wall_error(self):
        sse_body = (
            'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1,"cost":0.0001}}\n\n'
            'data: [DONE]\n\n'
        ).encode("utf-8")

        class _AsyncMockTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, content=sse_body)

        cfg = _make_cfg(self.tmp_dir)
        provider = OpenRouterProvider(
            api_key="sk-or-test",
            model="openai/gpt-4o-mini",
            async_transport=_AsyncMockTransport(),
        )
        gw = LLMGateway(cfg, provider=provider)
        try:
            async def _collect():
                return [
                    c
                    async for c in gw.generate_stream(
                        GenerationRequest(messages=[{"role": "user", "content": "Hi"}])
                    )
                ]

            chunks = asyncio.run(_collect())
            self.assertIn("OK", chunks)
            summary = gw.get_usage_summary()
            self.assertEqual(summary["total_requests"], 1)
            self.assertAlmostEqual(summary["quota"]["monthly_confirmed_cost_usd"], 0.0001)
        finally:
            gw.close()

    def test_deterministic_indexing_and_static_analysis_without_api_key(self):
        repo_dir = self.tmp_dir / "sample_repo"
        repo_dir.mkdir()
        (repo_dir / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

        cfg = _make_cfg(self.tmp_dir, openrouter_api_key="", openrouter_model="", llm_enabled=False)
        indexer = RepositoryIndexer(cfg=cfg)
        res = indexer.index_repository(repo_dir, repo_id="offline-repo")
        self.assertEqual(res.status, "complete")
        indexer.store.connect()
        try:
            hits = indexer.store.search_chunks("offline-repo", "add")
            self.assertGreaterEqual(len(hits), 1)
        finally:
            indexer.store.close()

        orch = Orchestrator(sherlock_cfg=cfg)
        report = orch.run_analysis(repo_dir)
        self.assertEqual(len(report.pages), 10)


if __name__ == "__main__":
    unittest.main()
