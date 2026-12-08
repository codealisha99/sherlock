"""Comprehensive tests for Milestone 2: LangGraph StateGraph, Supervisor routing,
bounded re-planning, budget exhaustion, and local SQLite checkpoint recovery.
"""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import httpx

from app.analysis.context import AnalysisContext
from app.llm.gateway import LLMGateway
from app.llm.providers.openrouter_provider import OpenRouterProvider
from app.orchestrator.checkpointer import SherlockCheckpointer
from app.orchestrator.graph import SherlockGraphOrchestrator
from app.orchestrator.orchestrator import Orchestrator
from app.orchestrator.state import AGENT_NAMES, create_initial_state
from config import SherlockConfig


def _make_sample_repo(base: Path) -> Path:
    repo = base / "sample_repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "main.py").write_text(
        "from fastapi import FastAPI\napp = FastAPI()\n\n"
        "@app.get('/health')\ndef health():\n    return {'ok': True}\n",
        encoding="utf-8",
    )
    (repo / "db.py").write_text(
        "import sqlite3\n\ndef get_conn():\n    return sqlite3.connect('app.db')\n",
        encoding="utf-8",
    )
    (repo / "requirements.txt").write_text("fastapi\npydantic\n", encoding="utf-8")
    return repo


def _make_cfg(tmp_dir: Path, **overrides) -> SherlockConfig:
    defaults = {
        "index_db_path": tmp_dir / "index" / "sherlock.db",
        "llm_quota_db_path": tmp_dir / "index" / "llm_quota.db",
        "checkpoint_db_path": tmp_dir / "index" / "checkpoints.db",
        "workspace_dir": tmp_dir / "workspace",
        "openrouter_api_key": "",
        "openrouter_model": "",
        "llm_enabled": False,
        "max_agent_rounds": 3,
    }
    defaults.update(overrides)
    return SherlockConfig(**defaults)


class TestLangGraphOrchestrator(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_lg_test_"))
        self.repo = _make_sample_repo(self.tmp_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_state_and_graph_construction(self):
        cfg = _make_cfg(self.tmp_dir)
        state = create_initial_state(
            analysis_id="a1",
            repository_id="sample_repo",
            repo_path=str(self.repo),
            user_question="How do routes work?",
            mode="question_answering",
        )
        self.assertEqual(state["max_investigation_rounds"], 3)
        self.assertEqual(state["final_status"], "initialized")

        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg)
        try:
            node_names = set(orch.graph.get_graph().nodes.keys())
            for expected in ("supervisor_planner", "evidence_evaluator", "synthesizer", *AGENT_NAMES):
                self.assertIn(expected, node_names)
        finally:
            orch.checkpointer.close()
            orch.gateway.close()

    def test_selective_agent_routing_avoids_running_all_six(self):
        cfg = _make_cfg(self.tmp_dir)
        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg)
        try:
            ctx = AnalysisContext(project_path=self.repo, analysis_id="q-flow")
            final_state = orch.run(
                ctx=ctx,
                user_question="How does the API route and endpoint flow work?",
                mode="question_answering",
            )
            self.assertEqual(final_state["final_status"], "completed")
            executed = final_state["executed_agents"]
            self.assertIn("flow_tracer", executed)
            self.assertIn("teacher", executed)
            # Selective routing must NOT run all 6 agents for a focused flow question
            self.assertLess(len(executed), 6)
        finally:
            orch.checkpointer.close()
            orch.gateway.close()

    def test_openrouter_supervisor_plan_validated_and_budgeted(self):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "Select the minimal subset" in body["messages"][1]["content"]:
                return httpx.Response(
                    200,
                    json={
                        "model": "openai/gpt-4o-mini",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "task_type": "component_lookup",
                                            "selected_agents": [
                                                "component_analyst",
                                                "invalid_shell_agent",
                                                "teacher",
                                            ],
                                            "selected_tools": ["code_search"],
                                            "rationale": "Focused component question",
                                        }
                                    )
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "cost": 0.0001},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-4o-mini",
                    "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.00005},
                },
            )

        cfg = _make_cfg(
            self.tmp_dir,
            openrouter_api_key="sk-or-test",
            openrouter_model="openai/gpt-4o-mini",
            llm_enabled=True,
        )
        provider = OpenRouterProvider(
            api_key="sk-or-test",
            model="openai/gpt-4o-mini",
            transport=httpx.MockTransport(handler),
        )
        gw = LLMGateway(cfg, provider=provider)
        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg, gateway=gw)
        try:
            ctx = AnalysisContext(project_path=self.repo, analysis_id="q-or-plan")
            final_state = orch.run(
                ctx=ctx,
                user_question="Explain the health function",
                mode="question_answering",
            )
            self.assertNotIn("invalid_shell_agent", final_state["executed_agents"])
            self.assertIn("component_analyst", final_state["executed_agents"])
            self.assertGreater(final_state["token_usage"]["total"], 0)
        finally:
            orch.checkpointer.close()
            gw.close()

    def test_bounded_replanning_enforces_max_rounds(self):
        cfg = _make_cfg(self.tmp_dir, max_agent_rounds=2)
        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg)
        try:
            # Force evidence_evaluator to always say insufficient to test hard round cap
            state = create_initial_state(
                analysis_id="replan-cap",
                repository_id="sample_repo",
                repo_path=str(self.repo),
                user_question="Complex question",
                mode="question_answering",
                max_investigation_rounds=2,
            )
            # Round 1 -> replan, Round 2 -> synthesize
            self.assertEqual(
                orch._route_after_evaluation({**state, "investigation_round": 1, "evidence_sufficient": False}),
                "replan",
            )
            self.assertEqual(
                orch._route_after_evaluation({**state, "investigation_round": 2, "evidence_sufficient": False}),
                "synthesize",
            )
        finally:
            orch.checkpointer.close()
            orch.gateway.close()

    def test_budget_exhaustion_routes_cleanly_to_synthesize(self):
        cfg = _make_cfg(self.tmp_dir, llm_daily_request_budget=0)
        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg)
        try:
            ctx = AnalysisContext(project_path=self.repo, analysis_id="budget-zero")
            final_state = orch.run(
                ctx=ctx,
                user_question="Analyze repository",
                mode="full_analysis",
            )
            self.assertTrue(final_state["budget_exhausted"])
            self.assertEqual(final_state["final_status"], "completed")
            self.assertIsNotNone(ctx.ten_page_report)
        finally:
            orch.checkpointer.close()
            orch.gateway.close()

    def test_checkpoint_creation_interruption_and_resume(self):
        cfg = _make_cfg(self.tmp_dir)
        cp = SherlockCheckpointer(cfg.checkpoint_db_path)
        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg, checkpointer=cp)
        try:
            # Compile an interruptible graph to simulate mid-workflow interruption before component_analyst
            from langgraph.graph import StateGraph, END
            from app.orchestrator.state import SherlockState

            builder = StateGraph(SherlockState)
            builder.add_node("supervisor_planner", orch._node_supervisor_planner)
            for name, disp, stg in [
                ("repository_mapper", "Repository Mapper", "running_mapper"),
                ("flow_tracer", "Flow Tracer", "running_flows"),
                ("component_analyst", "Component Analyst", "running_components"),
                ("data_integration_analyst", "Data Analyst", "running_data"),
                ("gap_analyst", "Gap Analyst", "running_gaps"),
                ("teacher", "Teacher", "running_teacher"),
            ]:
                builder.add_node(name, orch._make_agent_node(name, disp, stg))
            builder.add_node("evidence_evaluator", orch._node_evidence_evaluator)
            builder.add_node("synthesizer", orch._node_synthesizer)
            builder.set_entry_point("supervisor_planner")
            route_map = {n: n for n in AGENT_NAMES}
            route_map["evidence_evaluator"] = "evidence_evaluator"
            route_map["synthesizer"] = "synthesizer"
            builder.add_conditional_edges("supervisor_planner", orch._route_next_agent, route_map)
            for n in AGENT_NAMES:
                builder.add_conditional_edges(n, orch._route_next_agent, route_map)
            builder.add_conditional_edges(
                "evidence_evaluator",
                orch._route_after_evaluation,
                {"replan": "supervisor_planner", "synthesize": "synthesizer"},
            )
            builder.add_edge("synthesizer", END)

            interrupt_graph = builder.compile(
                checkpointer=cp.saver,
                interrupt_before=["component_analyst"],
            )

            analysis_id = "interrupt-resume-1"
            ctx = AnalysisContext(project_path=self.repo, analysis_id=analysis_id)
            ctx.initialize_index()
            orch._contexts[analysis_id] = ctx

            init_state = create_initial_state(
                analysis_id=analysis_id,
                repository_id="sample_repo",
                repo_path=str(self.repo),
                mode="full_analysis",
            )
            run_cfg = cp.get_config(analysis_id, recursion_limit=30)

            # First invoke pauses right before component_analyst
            interrupt_graph.invoke(init_state, config=run_cfg)
            self.assertTrue(cp.has_checkpoint(analysis_id))
            saved = cp.get_latest_state(analysis_id)
            self.assertEqual(saved["executed_agents"], ["repository_mapper", "flow_tracer"])
            self.assertGreater(len(cp.list_checkpoints(analysis_id)), 1)

            # Resume using a fresh orchestrator instance sharing the same SQLite checkpoint DB
            orch2 = SherlockGraphOrchestrator(sherlock_cfg=cfg, checkpointer=cp)
            resumed_state = orch2.resume(analysis_id)
            self.assertEqual(resumed_state["final_status"], "completed")
            self.assertEqual(set(resumed_state["executed_agents"]), set(AGENT_NAMES))
        finally:
            cp.close()
            orch.gateway.close()

    def test_invalid_or_missing_checkpoint_handling(self):
        cfg = _make_cfg(self.tmp_dir)
        orch = SherlockGraphOrchestrator(sherlock_cfg=cfg)
        try:
            self.assertFalse(orch.checkpointer.has_checkpoint(""))
            self.assertFalse(orch.checkpointer.has_checkpoint("does-not-exist"))
            self.assertIsNone(orch.checkpointer.get_latest_state("does-not-exist"))
            with self.assertRaises(ValueError):
                orch.resume("does-not-exist")
            with self.assertRaises(ValueError):
                orch.checkpointer.get_config("")
        finally:
            orch.checkpointer.close()
            orch.gateway.close()

    def test_concurrent_analysis_isolation(self):
        cfg = _make_cfg(self.tmp_dir)
        orch = Orchestrator(sherlock_cfg=cfg)
        try:
            def run_one(idx: int):
                aid = f"concurrent-{idx}"
                report = orch.run_analysis(self.repo, analysis_id=aid)
                return aid, len(report.pages)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(run_one, [1, 2]))

            self.assertEqual(results, [("concurrent-1", 10), ("concurrent-2", 10)])
            self.assertTrue(orch.graph_orchestrator.checkpointer.has_checkpoint("concurrent-1"))
            self.assertTrue(orch.graph_orchestrator.checkpointer.has_checkpoint("concurrent-2"))
        finally:
            orch.graph_orchestrator.checkpointer.close()
            orch.gateway.close()


if __name__ == "__main__":
    unittest.main()
