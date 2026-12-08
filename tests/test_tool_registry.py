"""Comprehensive tests for Milestone 3A: Centralized Read-Only Tool Registry."""

from __future__ import annotations

import os
import shutil
import statistics
import tempfile
import time
import unittest
from pathlib import Path

from pydantic import BaseModel

from app.agents.base import AGENT_ALLOWED_TOOLS
from app.analysis.context import AnalysisContext
from app.indexer import RepositoryIndexer
from app.orchestrator.orchestrator import Orchestrator
from app.tools.exceptions import DuplicateToolError, ToolNotFoundError, ToolSecurityError
from app.tools.registry import RegisteredTool, SherlockToolRegistry
from app.tools.repository_tools import RepositoryToolBackend, register_repository_tools
from config import SherlockConfig


def _build_test_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text(
        "import os\nfrom utils import helper\n\n"
        "class Service:\n"
        "    def run(self, x):\n"
        "        return helper(x)\n\n"
        "def main():\n"
        "    return Service().run(1)\n",
        encoding="utf-8",
    )
    (repo / "utils.py").write_text(
        "def helper(val):\n    return val + 1\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("SECRET_KEY=supersecret\n", encoding="utf-8")
    return repo


class TestToolRegistryCore(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_reg_test_"))
        self.repo = _build_test_repo(self.tmp_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_registration_duplicate_discovery_and_unknown_tool(self):
        class _DummyIn(BaseModel):
            x: int

        reg = SherlockToolRegistry()
        try:
            tool = RegisteredTool(
                name="dummy",
                description="Dummy tool",
                input_schema=_DummyIn,
                handler=lambda p: {"items": [p.x]},
                read_only=True,
            )
            reg.register(tool)
            with self.assertRaises(DuplicateToolError):
                reg.register(tool)

            discovered = reg.discover()
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0]["name"], "dummy")
            self.assertIn("properties", reg.get_schema("dummy"))
            with self.assertRaises(ToolNotFoundError):
                reg.get_schema("missing")

            ok = reg.execute("dummy", {"x": 5})
            self.assertTrue(ok.success)
            self.assertEqual(ok.data["items"], [5])
            self.assertEqual(ok.metadata.result_count, 1)

            bad = reg.execute("unknown_tool", {})
            self.assertFalse(bad.success)
            self.assertEqual(bad.metadata.error_category, "not_found")
        finally:
            reg.close()

    def test_read_only_enforcement_rejects_writable_tool(self):
        class _DummyIn(BaseModel):
            x: int = 1

        reg = SherlockToolRegistry()
        try:
            with self.assertRaises(ToolSecurityError):
                reg.register(
                    RegisteredTool(
                        name="writer",
                        description="Unsafe",
                        input_schema=_DummyIn,
                        handler=lambda p: {},
                        read_only=False,
                    )
                )
        finally:
            reg.close()

    def test_timeout_output_truncation_and_limits(self):
        class _SlowIn(BaseModel):
            text: str = "a"

        reg = SherlockToolRegistry(max_calls_per_analysis=3, max_calls_per_agent=2)
        try:
            reg.register(
                RegisteredTool(
                    name="slow",
                    description="Sleeps",
                    input_schema=_SlowIn,
                    handler=lambda p: (time.sleep(0.25), {"ok": True})[1],
                    timeout_seconds=0.05,
                )
            )
            reg.register(
                RegisteredTool(
                    name="big",
                    description="Big output",
                    input_schema=_SlowIn,
                    handler=lambda p: {"items": ["x" * 200 for _ in range(10)]},
                    max_output_bytes=300,
                )
            )

            t_res = reg.execute("slow", {}, analysis_id="a1", agent_name="ag1")
            self.assertFalse(t_res.success)
            self.assertEqual(t_res.metadata.error_category, "timeout")

            b_res = reg.execute("big", {}, analysis_id="a1", agent_name="ag1")
            self.assertTrue(b_res.success)
            self.assertTrue(b_res.metadata.truncated)

            # 3rd call for ag1 hits max_calls_per_agent=2
            lim_res = reg.execute("big", {}, analysis_id="a1", agent_name="ag1")
            self.assertFalse(lim_res.success)
            self.assertEqual(lim_res.metadata.error_category, "limit_exceeded")
        finally:
            reg.close()


class TestRepositoryToolsAndSecurity(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_repotools_"))
        self.repo = _build_test_repo(self.tmp_dir)
        self.outside = self.tmp_dir / "outside_secret.txt"
        self.outside.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
        self.has_symlink = False

        self.cfg = SherlockConfig(
            index_db_path=self.tmp_dir / "index" / "sherlock.db",
            llm_quota_db_path=self.tmp_dir / "index" / "llm_quota.db",
            checkpoint_db_path=self.tmp_dir / "index" / "checkpoints.db",
            workspace_dir=self.tmp_dir / "workspace",
        )
        self.indexer = RepositoryIndexer(cfg=self.cfg)
        self.indexer.index_repository(self.repo, repo_id="test-repo")

        self.ctx = AnalysisContext(project_path=self.repo, analysis_id="ctx-1")
        self.ctx.initialize_index()
        self.reg = SherlockToolRegistry()
        backend = RepositoryToolBackend(
            repo_root=self.repo,
            fs=self.ctx.fs,
            repo_index=self.ctx.index,
            code_search=self.ctx.search,
            sherlock_cfg=self.cfg,
            default_repo_id="test-repo",
        )
        register_repository_tools(self.reg, backend)

    def tearDown(self):
        self.reg.close()
        self.indexer.store.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_all_six_repository_tools_work(self):
        sym = self.reg.execute("symbol_lookup", {"symbol_name": "Service"})
        self.assertTrue(sym.success)
        self.assertGreaterEqual(len(sym.data["symbols"]), 1)

        cs = self.reg.execute("code_search", {"query": "helper"})
        self.assertTrue(cs.success)
        self.assertGreaterEqual(len(cs.data["results"]), 1)

        deps = self.reg.execute("dependency_lookup", {"file_path": "app.py"})
        self.assertTrue(deps.success)
        self.assertGreaterEqual(len(deps.data["dependencies"]), 1)

        cg = self.reg.execute("call_graph_lookup", {"symbol_name": "helper"})
        self.assertTrue(cg.success)
        self.assertGreaterEqual(len(cg.data["edges"]), 1)

        fi = self.reg.execute("file_inspection", {"file_path": "app.py", "start_line": 1, "end_line": 5})
        self.assertTrue(fi.success)
        self.assertEqual(len(fi.data["lines"]), 5)

        ast_r = self.reg.execute("ast_info", {"file_path": "app.py"})
        self.assertTrue(ast_r.success)
        self.assertEqual(len(ast_r.data["files"]), 1)
        self.assertEqual(ast_r.data["files"][0]["classes"][0]["name"], "Service")

    def test_security_traversal_absolute_symlink_secret_and_sqli(self):
        # ../ traversal
        r1 = self.reg.execute("file_inspection", {"file_path": "../outside_secret.txt"})
        self.assertFalse(r1.success)
        self.assertEqual(r1.metadata.error_category, "security_violation")

        # Absolute path escape
        r2 = self.reg.execute("file_inspection", {"file_path": str(self.outside)})
        self.assertFalse(r2.success)
        self.assertEqual(r2.metadata.error_category, "security_violation")

        # Symlink escape
        try:
            os.symlink(self.outside, self.repo / "escape_link.txt")
            r3 = self.reg.execute("file_inspection", {"file_path": "escape_link.txt"})
            self.assertFalse(r3.success)
            self.assertEqual(r3.metadata.error_category, "security_violation")
        except OSError:
            pass

        # Secret file redaction
        r4 = self.reg.execute("file_inspection", {"file_path": ".env"})
        self.assertTrue(r4.success)
        self.assertIn("REDACTED", r4.data["lines"][0])

        # SQL injection attempt in symbol_lookup (parameterized queries)
        r5 = self.reg.execute("symbol_lookup", {"symbol_name": "'; DROP TABLE definitions; --"})
        self.assertTrue(r5.success)
        self.assertEqual(r5.data["symbols"], [])


class TestAgentRegistryAndPerformance(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_ag_reg_"))
        self.repo = _build_test_repo(self.tmp_dir)
        self.cfg = SherlockConfig(
            index_db_path=self.tmp_dir / "index" / "sherlock.db",
            llm_quota_db_path=self.tmp_dir / "index" / "llm_quota.db",
            checkpoint_db_path=self.tmp_dir / "index" / "checkpoints.db",
            workspace_dir=self.tmp_dir / "workspace",
            openrouter_api_key="",
            llm_enabled=False,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_scoped_agent_tool_access_and_langgraph_offline_execution(self):
        orch = Orchestrator(sherlock_cfg=self.cfg)
        try:
            report = orch.run_analysis(self.repo, analysis_id="reg-e2e")
            self.assertEqual(len(report.pages), 10)
            ctx = orch.get_analysis("reg-e2e")
            self.assertIsNotNone(ctx)
            self.assertIsNotNone(ctx.tool_registry)

            # Verify every agent has a scoped view and unauthorized tools are blocked
            for agent_name, allowed in AGENT_ALLOWED_TOOLS.items():
                view = ctx.get_tools_for_agent(agent_name, allowed)
                self.assertIsNotNone(view)
                discovered_names = {t["name"] for t in view.discover()}
                self.assertEqual(discovered_names, set(allowed))

            # Repository Mapper is not allowed to call call_graph_lookup
            mapper_view = ctx.get_tools_for_agent("Repository Mapper", AGENT_ALLOWED_TOOLS["Repository Mapper"])
            denied = mapper_view.execute("call_graph_lookup", {"symbol_name": "helper"})
            self.assertFalse(denied.success)
            self.assertEqual(denied.metadata.error_category, "unauthorized_tool")
        finally:
            orch.graph_orchestrator.checkpointer.close()
            orch.gateway.close()

    def test_registry_overhead_benchmark(self):
        ctx = AnalysisContext(project_path=self.repo, analysis_id="bench-1")
        ctx.initialize_index()
        try:
            latencies_ms = []
            for _ in range(30):
                t0 = time.perf_counter()
                res = ctx.tool_registry.execute(
                    "file_inspection", {"file_path": "app.py", "start_line": 1, "end_line": 10}
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertTrue(res.success)
            p50 = statistics.median(latencies_ms)
            p95 = sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]
            self.assertLess(p50, 20.0)
            self.assertLess(p95, 50.0)
        finally:
            ctx.tool_registry.close()


if __name__ == "__main__":
    unittest.main()
