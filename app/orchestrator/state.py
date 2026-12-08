"""Typed LangGraph state model for Sherlock agentic workflows."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field


AGENT_NAMES = (
    "repository_mapper",
    "flow_tracer",
    "component_analyst",
    "data_integration_analyst",
    "gap_analyst",
    "teacher",
)


class SupervisorPlan(BaseModel):
    """Structured plan emitted by the Supervisor/Planner node."""

    task_type: str = "general_investigation"
    selected_agents: List[str] = Field(default_factory=list)
    selected_tools: List[str] = Field(default_factory=list)
    rationale: str = ""


class EvidenceEvaluationResult(BaseModel):
    """Structured outcome from the Evidence Evaluator node."""

    evidence_sufficient: bool = False
    missing_information: List[str] = Field(default_factory=list)
    notes: str = ""


class SherlockState(TypedDict):
    """Shared state persisted across LangGraph nodes and SQLite checkpoints.

    Large raw source files are never stored directly in state; instead, nodes
    store compact structured summaries, file/line references, and artifact keys.
    """

    analysis_id: str
    repository_id: str
    repo_path: str
    user_question: str
    mode: Literal["full_analysis", "question_answering"]

    task_type: str
    investigation_plan: Dict[str, Any]

    selected_agents: List[str]
    selected_tools: List[str]
    executed_agents: List[str]

    evidence: List[Dict[str, Any]]
    retrieved_context: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]

    agent_results: Dict[str, Any]
    tool_results: Dict[str, Any]

    missing_information: List[str]
    evidence_sufficient: bool

    investigation_round: int
    max_investigation_rounds: int

    token_usage: Dict[str, int]
    cost_usage: Dict[str, Any]
    latency_metrics: Dict[str, float]

    errors: List[str]
    budget_exhausted: bool
    fatal_error: bool

    final_answer: str
    final_status: str


def create_initial_state(
    *,
    analysis_id: str,
    repository_id: str,
    repo_path: str,
    user_question: str = "Analyze repository architecture",
    mode: Literal["full_analysis", "question_answering"] = "full_analysis",
    max_investigation_rounds: int = 3,
) -> SherlockState:
    """Construct a validated initial SherlockState."""
    return SherlockState(
        analysis_id=analysis_id,
        repository_id=repository_id,
        repo_path=repo_path,
        user_question=user_question,
        mode=mode,
        task_type="",
        investigation_plan={},
        selected_agents=[],
        selected_tools=[],
        executed_agents=[],
        evidence=[],
        retrieved_context=[],
        citations=[],
        agent_results={},
        tool_results={},
        missing_information=[],
        evidence_sufficient=False,
        investigation_round=0,
        max_investigation_rounds=max(1, int(max_investigation_rounds)),
        token_usage={"input": 0, "output": 0, "total": 0},
        cost_usage={"confirmed_cost_usd": 0.0, "cost_status": "unknown"},
        latency_metrics={},
        errors=[],
        budget_exhausted=False,
        fatal_error=False,
        final_answer="",
        final_status="initialized",
    )
