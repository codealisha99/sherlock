"""LangGraph StateGraph orchestrator for Sherlock's agentic workflow.

Coordinates:
  - Supervisor / Planner (deterministic + optional OpenRouter via LLMGateway)
  - 6 specialized agent nodes wrapping existing BaseAgent implementations
  - Evidence Evaluator & bounded re-planning (max 3 rounds by default)
  - Final Synthesizer
  - Local SQLite checkpointing for pause/resume and crash recovery
"""

from __future__ import annotations

import datetime
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, StateGraph

from app.agents.component_analyst import ComponentAnalystAgent
from app.agents.data_integration_analyst import DataIntegrationAnalystAgent
from app.agents.flow_tracer import FlowTracerAgent
from app.agents.gap_analyst import GapAnalystAgent
from app.agents.repository_mapper import RepositoryMapperAgent
from app.agents.teacher import TeacherAgent
from app.analysis.context import AnalysisContext
from app.analysis.models import TenPageReport
from app.llm.gateway import LLMGateway
from app.llm.models import GenerationRequest
from app.orchestrator.checkpointer import SherlockCheckpointer
from app.orchestrator.state import (
    AGENT_NAMES,
    EvidenceEvaluationResult,
    SherlockState,
    SupervisorPlan,
    create_initial_state,
)
from config import SherlockConfig, config

logger = logging.getLogger(__name__)


class SherlockGraphOrchestrator:
    """Stateful, checkpointed LangGraph workflow wrapping Sherlock's 6 agents."""

    def __init__(
        self,
        *,
        sherlock_cfg: Optional[SherlockConfig] = None,
        gateway: Optional[LLMGateway] = None,
        checkpointer: Optional[SherlockCheckpointer] = None,
    ):
        self.cfg = sherlock_cfg or config
        self.gateway = gateway or LLMGateway(self.cfg)
        self.checkpointer = checkpointer or SherlockCheckpointer(self.cfg.checkpoint_db_path)

        self.agents = {
            "repository_mapper": RepositoryMapperAgent(gateway=self.gateway, sherlock_cfg=self.cfg),
            "flow_tracer": FlowTracerAgent(gateway=self.gateway, sherlock_cfg=self.cfg),
            "component_analyst": ComponentAnalystAgent(gateway=self.gateway, sherlock_cfg=self.cfg),
            "data_integration_analyst": DataIntegrationAnalystAgent(gateway=self.gateway, sherlock_cfg=self.cfg),
            "gap_analyst": GapAnalystAgent(gateway=self.gateway, sherlock_cfg=self.cfg),
            "teacher": TeacherAgent(gateway=self.gateway, sherlock_cfg=self.cfg),
        }

        self._contexts: Dict[str, AnalysisContext] = {}
        self._callbacks: Dict[str, Optional[Callable[[AnalysisContext], None]]] = {}
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ #
    # Graph Construction
    # ------------------------------------------------------------------ #
    def _build_graph(self):
        builder = StateGraph(SherlockState)

        builder.add_node("supervisor_planner", self._node_supervisor_planner)
        builder.add_node("repository_mapper", self._make_agent_node("repository_mapper", "Repository Mapper", "running_mapper"))
        builder.add_node("flow_tracer", self._make_agent_node("flow_tracer", "Flow Tracer", "running_flows"))
        builder.add_node("component_analyst", self._make_agent_node("component_analyst", "Component Analyst", "running_components"))
        builder.add_node("data_integration_analyst", self._make_agent_node("data_integration_analyst", "Data Analyst", "running_data"))
        builder.add_node("gap_analyst", self._make_agent_node("gap_analyst", "Gap Analyst", "running_gaps"))
        builder.add_node("teacher", self._make_agent_node("teacher", "Teacher", "running_teacher"))
        builder.add_node("evidence_evaluator", self._node_evidence_evaluator)
        builder.add_node("synthesizer", self._node_synthesizer)

        builder.set_entry_point("supervisor_planner")

        route_map = {name: name for name in AGENT_NAMES}
        route_map["evidence_evaluator"] = "evidence_evaluator"
        route_map["synthesizer"] = "synthesizer"

        builder.add_conditional_edges("supervisor_planner", self._route_next_agent, route_map)
        for name in AGENT_NAMES:
            builder.add_conditional_edges(name, self._route_next_agent, route_map)

        builder.add_conditional_edges(
            "evidence_evaluator",
            self._route_after_evaluation,
            {
                "replan": "supervisor_planner",
                "synthesize": "synthesizer",
            },
        )
        builder.add_edge("synthesizer", END)

        return builder.compile(checkpointer=self.checkpointer.saver)

    # ------------------------------------------------------------------ #
    # Context helpers
    # ------------------------------------------------------------------ #
    def _ensure_context(self, state: SherlockState) -> AnalysisContext:
        analysis_id = state["analysis_id"]
        ctx = self._contexts.get(analysis_id)
        if ctx is None:
            ctx = AnalysisContext(project_path=state["repo_path"], analysis_id=analysis_id)
            self._contexts[analysis_id] = ctx
        if ctx.index is None:
            ctx.initialize_index()
        return ctx

    def _notify(self, analysis_id: str, ctx: AnalysisContext, stage: str) -> None:
        ctx.status = stage
        cb = self._callbacks.get(analysis_id)
        if cb:
            try:
                cb(ctx)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Progress callback error: %s", exc)

    def _is_budget_exhausted(self) -> bool:
        try:
            summary = self.gateway.get_usage_summary().get("quota", {})
            if summary.get("remaining_requests", 1) <= 0:
                return True
            if summary.get("remaining_tokens", 1) <= 0:
                return True
            rem_spend = summary.get("remaining_monthly_spend_usd")
            if rem_spend is not None and rem_spend <= 0.0:
                return True
        except Exception:
            return False
        return False

    # ------------------------------------------------------------------ #
    # Nodes
    # ------------------------------------------------------------------ #
    def _node_supervisor_planner(self, state: SherlockState) -> Dict[str, Any]:
        round_num = state.get("investigation_round", 0)
        executed = list(state.get("executed_agents", []))
        budget_exhausted = state.get("budget_exhausted", False) or self._is_budget_exhausted()

        if state.get("mode") == "full_analysis" and round_num == 0:
            selected = [a for a in AGENT_NAMES if a not in executed]
            plan = SupervisorPlan(
                task_type="full_architecture_audit",
                selected_agents=selected,
                selected_tools=["repository_scanner", "code_search"],
                rationale="Full repository analysis schedules all 6 specialized agents.",
            )
        else:
            plan = self._plan_question_investigation(state, executed, budget_exhausted)

        # Ensure only valid, unexecuted agents are scheduled (prevents duplicate work).
        valid_selected = [a for a in plan.selected_agents if a in AGENT_NAMES and a not in executed]
        if not valid_selected and "teacher" not in executed:
            valid_selected = ["teacher"]

        return {
            "task_type": plan.task_type,
            "investigation_plan": plan.model_dump(),
            "selected_agents": valid_selected,
            "selected_tools": plan.selected_tools,
            "budget_exhausted": budget_exhausted,
            "final_status": "planning",
        }

    def _plan_question_investigation(
        self,
        state: SherlockState,
        executed: List[str],
        budget_exhausted: bool,
    ) -> SupervisorPlan:
        question = (state.get("user_question") or "").lower()
        missing = state.get("missing_information") or []

        # Deterministic baseline routing
        selected: List[str] = []
        task_type = "general_question"
        if any(k in question for k in ("route", "endpoint", "api", "flow", "request", "cli")):
            task_type = "execution_flow"
            selected = ["flow_tracer", "data_integration_analyst", "teacher"]
        elif any(k in question for k in ("database", "sqlite", "sql", "schema", "external", "openrouter")):
            task_type = "data_and_integration"
            selected = ["data_integration_analyst", "teacher"]
        elif any(k in question for k in ("gap", "bug", "issue", "security", "todo", "fixme", "weakness")):
            task_type = "gap_audit"
            selected = ["gap_analyst", "teacher"]
        elif any(k in question for k in ("function", "class", "method", "component", "module")):
            task_type = "component_lookup"
            selected = ["component_analyst", "teacher"]
        else:
            task_type = "architecture_overview"
            selected = ["repository_mapper", "teacher"]

        # Re-planning: add complementary unexecuted agents for missing info
        if missing:
            for candidate in ("flow_tracer", "component_analyst", "data_integration_analyst", "gap_analyst", "repository_mapper"):
                if candidate not in executed and candidate not in selected:
                    selected.insert(0, candidate)
                    break

        # Optional OpenRouter refinement when available and within budget
        if not budget_exhausted and self.gateway.is_provider_available("openrouter") and not missing:
            try:
                prompt = (
                    f"Question: {state.get('user_question')}\n"
                    f"Available agents: {list(AGENT_NAMES)}\n"
                    f"Already executed: {executed}\n"
                    "Select the minimal subset of agents needed. Return JSON matching SupervisorPlan."
                )
                resp = self.gateway.generate(
                    GenerationRequest(
                        messages=[
                            {"role": "system", "content": "You are Sherlock's Supervisor Planner. Output valid JSON only."},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.0,
                        max_output_tokens=300,
                        inference_operation="supervisor_planner",
                        analysis_id=state["analysis_id"],
                        repo_id=state["repository_id"],
                    )
                )
                if resp.error_category == "budget":
                    return SupervisorPlan(task_type=task_type, selected_agents=selected)
                if not resp.error and resp.text:
                    cleaned = self._extract_json_dict(resp.text)
                    if cleaned:
                        llm_plan = SupervisorPlan.model_validate(cleaned)
                        filtered = [a for a in llm_plan.selected_agents if a in AGENT_NAMES and a not in executed]
                        if filtered:
                            return SupervisorPlan(
                                task_type=llm_plan.task_type or task_type,
                                selected_agents=filtered,
                                selected_tools=llm_plan.selected_tools,
                                rationale=llm_plan.rationale,
                            )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Supervisor LLM planning skipped, using deterministic plan: %s", exc)

        return SupervisorPlan(
            task_type=task_type,
            selected_agents=[a for a in selected if a not in executed],
            selected_tools=["repository_scanner", "code_search"],
            rationale="Deterministic supervisor routing.",
        )

    def _make_agent_node(self, agent_key: str, display_name: str, stage_name: str):
        def _node(state: SherlockState) -> Dict[str, Any]:
            t0 = time.monotonic()
            analysis_id = state["analysis_id"]
            ctx = self._ensure_context(state)
            ctx.update_agent_status(display_name, "running")
            self._notify(analysis_id, ctx, stage_name)

            executed = list(state.get("executed_agents", []))
            agent_results = dict(state.get("agent_results", {}))
            evidence = list(state.get("evidence", []))
            errors = list(state.get("errors", []))
            latency_metrics = dict(state.get("latency_metrics", {}))

            try:
                agent = self.agents[agent_key]
                output = agent.run(ctx)
                ctx.update_agent_status(display_name, "completed")
                dumped = output.model_dump() if hasattr(output, "model_dump") else {"result": str(output)}
                agent_results[agent_key] = dumped
                evidence.append(
                    {
                        "source": agent_key,
                        "summary": dumped.get("summary") or dumped.get("project_summary") or f"{agent_key} completed",
                    }
                )
                if agent_key not in executed:
                    executed.append(agent_key)
                latency_metrics[f"{agent_key}_ms"] = round((time.monotonic() - t0) * 1000, 2)
                return {
                    "executed_agents": executed,
                    "agent_results": agent_results,
                    "evidence": evidence,
                    "tool_results": {
                        **dict(state.get("tool_results", {})),
                        agent_key: [
                            t for t in ctx.tool_invocations if t.get("agent_name") == display_name or t.get("agent_name") == agent.name
                        ],
                    },
                    "latency_metrics": latency_metrics,
                }
            except Exception as exc:  # noqa: BLE001
                logger.error("[%s] Agent %s failed: %s", analysis_id, agent_key, exc)
                ctx.update_agent_status(display_name, "failed")
                errors.append(f"{agent_key}: {exc}")
                if agent_key not in executed:
                    executed.append(agent_key)
                return {
                    "executed_agents": executed,
                    "errors": errors,
                    "fatal_error": True,
                    "final_status": "failed",
                }

        return _node

    def _node_evidence_evaluator(self, state: SherlockState) -> Dict[str, Any]:
        round_num = state.get("investigation_round", 0) + 1
        executed = state.get("executed_agents", [])
        agent_results = state.get("agent_results", {})
        mode = state.get("mode", "full_analysis")

        missing: List[str] = []
        sufficient = True

        if mode == "full_analysis":
            missing_agents = [a for a in AGENT_NAMES if a not in executed]
            if missing_agents:
                sufficient = False
                missing = [f"Missing agent analysis: {', '.join(missing_agents)}"]
        else:
            if not agent_results:
                sufficient = False
                missing = ["No agent findings collected yet."]
            elif "teacher" not in executed and len(executed) < len(AGENT_NAMES):
                sufficient = False
                missing = ["Teacher synthesis not yet executed."]

        return {
            "investigation_round": round_num,
            "evidence_sufficient": sufficient,
            "missing_information": missing,
        }

    def _node_synthesizer(self, state: SherlockState) -> Dict[str, Any]:
        analysis_id = state["analysis_id"]
        ctx = self._ensure_context(state)

        if state.get("fatal_error"):
            ctx.status = "failed"
            return {"final_status": "failed", "final_answer": "Analysis failed due to a fatal error."}

        # Ensure TeacherAgent has produced TenPageReport for full_analysis
        executed = list(state.get("executed_agents", []))
        agent_results = dict(state.get("agent_results", {}))
        if ctx.ten_page_report is None:
            teaching_report = self.agents["teacher"].run(ctx)
            agent_results["teacher"] = teaching_report.model_dump()
            if "teacher" not in executed:
                executed.append("teacher")

        ctx.status = "completed"
        ctx.completed_at = datetime.datetime.now().isoformat()

        final_answer = ""
        if ctx.teaching_report is not None:
            final_answer = ctx.teaching_report.interview_explanation or ctx.teaching_report.project_purpose

        usage = self.gateway.get_usage_summary()
        quota = usage.get("quota", {})
        return {
            "executed_agents": executed,
            "agent_results": agent_results,
            "final_answer": final_answer,
            "final_status": "completed",
            "token_usage": {
                "input": usage.get("total_input_tokens", 0),
                "output": usage.get("total_output_tokens", 0),
                "total": usage.get("total_tokens", 0),
            },
            "cost_usage": {
                "confirmed_cost_usd": quota.get("monthly_confirmed_cost_usd", 0.0),
                "cost_status": "confirmed" if quota.get("monthly_confirmed_cost_usd", 0.0) > 0 else "unknown",
            },
        }

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _route_next_agent(state: SherlockState) -> str:
        if state.get("fatal_error") or state.get("budget_exhausted"):
            if state.get("mode") == "full_analysis" and "teacher" not in state.get("executed_agents", []):
                return "synthesizer"
            return "synthesizer"
        executed = set(state.get("executed_agents", []))
        for agent_name in state.get("selected_agents", []):
            if agent_name in AGENT_NAMES and agent_name not in executed:
                return agent_name
        return "evidence_evaluator"

    @staticmethod
    def _route_after_evaluation(state: SherlockState) -> str:
        if state.get("fatal_error") or state.get("budget_exhausted"):
            return "synthesize"
        if state.get("evidence_sufficient"):
            return "synthesize"
        if state.get("investigation_round", 0) >= state.get("max_investigation_rounds", 3):
            return "synthesize"
        if len(state.get("executed_agents", [])) >= len(AGENT_NAMES):
            return "synthesize"
        return "replan"

    @staticmethod
    def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except Exception:
                return None
        return None

    # ------------------------------------------------------------------ #
    # Execution & Recovery
    # ------------------------------------------------------------------ #
    def run(
        self,
        *,
        ctx: AnalysisContext,
        user_question: str = "Analyze repository architecture",
        mode: str = "full_analysis",
        progress_callback: Optional[Callable[[AnalysisContext], None]] = None,
    ) -> Dict[str, Any]:
        self._contexts[ctx.analysis_id] = ctx
        self._callbacks[ctx.analysis_id] = progress_callback

        if ctx.index is None:
            self._notify(ctx.analysis_id, ctx, "indexing")
            ctx.initialize_index()

        initial_state = create_initial_state(
            analysis_id=ctx.analysis_id,
            repository_id=ctx.project_path.name,
            repo_path=str(ctx.project_path),
            user_question=user_question,
            mode=mode,  # type: ignore[arg-type]
            max_investigation_rounds=int(self.cfg.max_agent_rounds),
        )
        run_cfg = self.checkpointer.get_config(ctx.analysis_id, recursion_limit=30)
        final_state = self.graph.invoke(initial_state, config=run_cfg)
        self._notify(ctx.analysis_id, ctx, final_state.get("final_status", "completed"))
        return final_state

    def resume(
        self,
        analysis_id: str,
        *,
        progress_callback: Optional[Callable[[AnalysisContext], None]] = None,
    ) -> Dict[str, Any]:
        """Resume an interrupted workflow from its latest SQLite checkpoint."""
        saved = self.checkpointer.get_latest_state(analysis_id)
        if not saved:
            raise ValueError(f"No saved checkpoint found for analysis_id={analysis_id!r}")

        repo_path = saved.get("repo_path")
        if not repo_path:
            raise ValueError(f"Checkpoint for {analysis_id!r} is missing repo_path")

        ctx = self._contexts.get(analysis_id) or AnalysisContext(
            project_path=repo_path, analysis_id=analysis_id
        )
        if ctx.index is None:
            ctx.initialize_index()
        self._contexts[analysis_id] = ctx
        self._callbacks[analysis_id] = progress_callback

        run_cfg = self.checkpointer.get_config(analysis_id, recursion_limit=30)
        final_state = self.graph.invoke(None, config=run_cfg)
        self._notify(analysis_id, ctx, final_state.get("final_status", "completed"))
        return final_state
