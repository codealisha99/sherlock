# Sherlock: LangGraph + OpenRouter Agentic RAG Architecture

> **Scope:** Architectural design specification based on `/Users/alisha/Desktop/Sherlock`. Investigation and design only—no source code or packages were modified.

---

## 1. Architectural Principles & Responsibility Boundaries

To avoid duplicated abstractions or conflicting control planes, responsibilities are strictly partitioned across four layers:

| Layer | Component | Owns | Does NOT Own |
|---|---|---|---|
| **Orchestration & State** | **LangGraph** (`app/orchestrator/graph.py`) | Graph topology, `SherlockAgentState`, planning, dynamic delegation, parallel fan-out (`Send`), evidence evaluation, bounded re-planning, `recursion_limit` | Direct HTTP calls to OpenRouter, token/budget accounting, SQLite queries, citation regex logic |
| **LLM Gateway & Budgets** | **`LLMGateway` + `QuotaManager` + `UsageTracker`** (`app/llm/gateway.py`, `app/llm/quota_manager.py`) | Sole OpenRouter client (`OpenRouterProvider`), per-operation model routing, pre-call token/request reservation, retries, error normalization, cost/token telemetry | Graph routing, prompt planning, retrieval, or business logic |
| **Retrieval & Security** | **Existing Sherlock Engine** (`app/indexer.py`, `app/storage.py`, `app/tools/filesys.py`, `app/tools/code_search.py`, `app/rag/context_builder.py`, `app/rag/citation_validator.py`) | SQLite FTS5 BM25, `sqlite-vec` cosine search, RRF fusion, Python AST symbols/references, `SafeFilesystem` containment, `[S1..Sn]` packing, deterministic citation validation & abstention | LLM calls or agent orchestration |
| **Observability** | **Langfuse** (`app/observability/langfuse_tracer.py`) | End-to-end investigation traces, node spans, tool spans, OpenRouter generation telemetry, cost/token tracking, evaluation scores, source-code redaction | Blocking execution on network failure; replacing local `QuotaManager` SQLite state |

### Non-Negotiable Constraints Satisfied
1. **OpenRouter is the sole LLM provider:** `GroqProvider` and `OllamaProvider` are removed/disabled from `LLMGateway`; `OpenRouterProvider` is the only registered `LLMProvider`.
2. **No duplicate LLM gateways:** LangGraph nodes never instantiate `ChatOpenAI` or call OpenRouter directly. All LLM calls go through `LLMGateway.generate()` / `generate_stream()`.
3. **Deterministic offline mode preserved:** CLI `index`, `search`, `inspect`, `definitions`, `imports`, `symbols`, `references`, and `BaseAgent` static-AST fallbacks remain 100% functional with zero OpenRouter/LangGraph/Langfuse calls.
4. **No arbitrary shell execution or source modification:** The Tool Registry exposes strictly read-only tools backed by `SafeFilesystem` and `IndexStore`.

---

## 2. Mermaid Execution Architecture

```mermaid
flowchart TD
    Req["User Query / Analysis Request<br/>(API / CLI)"] --> Init["Initialize State & Langfuse Root Trace"]
    Init --> Sup["Supervisor Node<br/>(Classify intent, check budget/limits)"]

    Sup -->|Simple / Direct Lookup| RetFast["Direct Retrieval Tool<br/>(Hybrid Search + Context Builder)"]
    Sup -->|Complex / Multi-File / Architecture| Plan["Planner Node<br/>(Decompose into sub-tasks + select agents)"]

    Plan -->|Parallel Fan-Out via Send| FanOut{"Dynamic Agent Delegation"}

    FanOut --> A1["1. Repository Mapper"]
    FanOut --> A2["2. Flow Tracer"]
    FanOut --> A3["3. Component Analyst"]
    FanOut --> A4["4. Data & Integration Analyst"]
    FanOut --> A5["5. Gap Analyst"]
    FanOut --> A6["6. Teacher Agent"]

    A1 & A2 & A3 & A4 & A5 & A6 <-->|Autonomous Read-Only Tool Calls| Tools["Tool Registry<br/>(Hybrid Search, AST Symbols, Call Refs, Safe Read, Grep)"]
    Tools --> Store[("IndexStore (SQLite FTS5 + sqlite-vec)<br/>& SafeFilesystem")]

    A1 & A2 & A3 & A4 & A5 & A6 --> Eval["Evidence Evaluator Node<br/>(Check coverage, conflicts, token budget, iteration count)"]
    RetFast --> Eval

    Eval -->|Insufficient Evidence & replan_count < max_replans| Plan
    Eval -->|Budget Exceeded / No Evidence| Abstain["Abstain Node<br/>(Structured insufficiency reason)"]
    Eval -->|Sufficient Evidence| Synth["Final Synthesizer Node<br/>(Generate answer / 10-page report with S1..Sn)"]

    Synth --> CiteVal["Deterministic Citation Validator<br/>(app/rag/citation_validator.py)"]
    CiteVal -->|0 Valid Citations| Abstain
    CiteVal -->|Valid Citations >= 1| Out["Final Grounded Response + Langfuse Flush"]
    Abstain --> Out

    subgraph LLM["Single Inference Path"]
        GW["LLMGateway + QuotaManager"] --> OR["OpenRouter API"]
    end

    Sup -.-> GW
    Plan -.-> GW
    A1 & A2 & A3 & A4 & A5 & A6 -.-> GW
    Eval -.-> GW
    Synth -.-> GW
```

---

## 3. Node Responsibilities

1. **Supervisor Node:** Classifies the request (`simple_lookup`, `multi_file_reasoning`, `full_architecture_audit`), verifies `QuotaManager` has remaining daily/minute budget before starting, sets `max_replans` and `max_dispatches`, and routes either to fast direct retrieval or to the Planner.
2. **Planner Node:** Produces a structured `InvestigationPlan` (list of `AgentTask`s with target questions, suggested read-only tools, and which of the 6 specialized agents to invoke). On re-planning iterations, receives `evidence_gaps` from the Evidence Evaluator to target missing files/symbols.
3. **Six Specialized Agent Nodes:** Re-use Sherlock's existing agent domain logic and Pydantic schemas (`app/analysis/models.py`: `RepositoryMap`, `FlowAnalysis`, `ComponentAnalysis`, `DataIntegrationAnalysis`, `GapAnalysis`, `TeachingReport`):
   - Each agent runs an internal bounded tool-calling loop (`max_tool_calls_per_node = 4`) using OpenRouter tool/function calling via `LLMGateway`.
   - Multiple agents selected by the Planner execute **in parallel** using LangGraph's `Send()` API.
4. **Evidence Evaluator Node:** Deterministic + optional lightweight LLM check that scores whether retrieved chunks (`evidence_pool`) and agent findings cover the user's question. Checks:
   - Are there unresolved symbols or missing cross-file callers?
   - Is `replan_count < max_replans` (default `2`) and `total_tool_calls < max_tool_calls` (default `20`)?
   - If evidence is empty and no re-plan is possible, routes to **Abstain**.
5. **Final Synthesizer Node:** Packs deduplicated `evidence_pool` via `app/rag/context_builder.py` (`assemble_context` with `S1..Sn` IDs and `citation_map`) and synthesizes the final answer (or `TenPageReport`) via `LLMGateway` using a stronger reasoning model.
6. **Citation Validator Node (Deterministic):** Calls `validate_citations(answer, citation_map, repo_id)` (`app/rag/citation_validator.py`). If zero citations validate, overrides output to **Abstain**—guaranteeing zero ungrounded claims pass through.

---

## 4. Shared Agent State Schema (`SherlockAgentState`)

```python
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict
import operator


class AgentTask(TypedDict):
    task_id: str
    agent_name: Literal[
        "repository_mapper",
        "flow_tracer",
        "component_analyst",
        "data_integration_analyst",
        "gap_analyst",
        "teacher",
    ]
    objective: str
    suggested_tools: List[str]
    target_symbols: List[str]


class EvidenceChunk(TypedDict):
    chunk_id: int
    repo_id: str
    file_path: str
    start_line: int
    end_line: int
    content: str
    retrieval_method: str
    score: float


class AgentFinding(TypedDict):
    agent_name: str
    task_id: str
    summary: str
    structured_output: Dict[str, Any]  # Validated Pydantic dict from app/analysis/models.py
    cited_chunk_ids: List[int]
    tool_calls_used: int
    duration_ms: float
    error: Optional[str]


class SherlockAgentState(TypedDict):
    # Request identity & scope
    investigation_id: str
    repo_id: str
    repo_path: str
    question: str
    mode: Literal["rag_qa", "full_analysis"]

    # Planning & delegation
    route_decision: Literal["fast_rag", "planned_agents", "abstain"]
    plan_iteration: int
    max_plan_iterations: int  # Hard cap (default: 3)
    planned_tasks: List[AgentTask]
    active_agents: List[str]

    # Parallel fan-in reducers (safe for concurrent Send() nodes)
    evidence_pool: Annotated[List[EvidenceChunk], operator.add]
    agent_findings: Annotated[List[AgentFinding], operator.add]
    tool_call_log: Annotated[List[Dict[str, Any]], operator.add]
    errors: Annotated[List[str], operator.add]

    # Evidence evaluation & re-planning
    evidence_sufficient: bool
    evidence_gaps: List[str]
    total_tool_calls: int
    max_tool_calls: int  # Hard cap (default: 20)

    # Synthesis & deterministic citation validation
    context_bundle_tokens: int
    citation_map: Dict[str, Dict[str, Any]]
    draft_answer: str
    validated_citations: List[Dict[str, Any]]
    abstained: bool
    abstention_reason: Optional[str]

    # Telemetry & cost tracking
    langfuse_trace_id: Optional[str]
    total_tokens_used: int
    estimated_cost_usd: float
```

---

## 5. Read-Only Tool Registry Design

All tools are registered in a central `SherlockToolRegistry` (`app/tools/registry.py`) and bound to a single `repo_id` + `SafeFilesystem` root. **No shell, network, or write tools exist.**

| Tool Name | Underlying Sherlock Implementation | Parameters | Output Cap & Safety Guard |
|---|---|---|---|
| `hybrid_code_search` | `RepositoryIndexer.hybrid_search()` (`app/indexer.py:425`) | `query: str, limit: int = 10` | `limit` clamped to `1..20`; scoped to `repo_id` |
| `lexical_code_search` | `IndexStore.search_chunks()` (`app/storage.py:452`) | `query: str, limit: int = 10` | `limit` clamped to `1..20`; FTS5 BM25 |
| `lookup_symbol_definitions` | `IndexStore.search_definitions()` (`app/storage.py:853`) | `symbol_query: str, limit: int = 20` | Read-only SQLite query; scoped to `repo_id` |
| `trace_symbol_references` | `IndexStore.get_symbol_definitions_with_references()` (`app/storage.py:979`) | `symbol_name: str` | Returns provenance (`resolution_status`, `evidence_type`) |
| `get_file_imports` | `IndexStore.get_imports_by_file()` (`app/storage.py:869`) | `file_path: str` | Resolves `file_id` within `repo_id` |
| `read_repo_file` | `SafeFilesystem.read_file_lines()` (`app/tools/filesys.py:99`) | `file_path: str, start_line: int, end_line: int` | Traversal blocked; secrets redacted; max 150 lines/call |
| `regex_grep_repo` | `CodeSearch.search_pattern()` (`app/tools/code_search.py:30`) | `pattern: str, extensions: List[str]` | Skips secrets/binaries; `max_results=30` |
| `list_repo_files` | `IndexStore.get_files_by_repo()` (`app/storage.py:384`) | `prefix: Optional[str]` | Returns paths + language + line counts only (max 200) |

---

## 6. Cost-Control & Loop-Prevention Strategy

1. **Graph-Level Bounds:**
   - `max_plan_iterations = 3` (initial plan + at most 2 re-plans).
   - `max_tool_calls = 20` across the entire investigation; `max_tool_calls_per_node = 4`.
   - LangGraph `recursion_limit = 25` as a hard circuit breaker.
2. **Tiered OpenRouter Model Routing (via `LLMGateway`):**
   - `supervisor`, `planner`, `evidence_evaluator`, `repository_mapper`, `data_integration_analyst`: fast, low-cost OpenRouter model.
   - `flow_tracer`, `component_analyst`, `gap_analyst`, `teacher`, `final_synthesizer`: stronger reasoning OpenRouter model.
3. **Pre-Call `QuotaManager` Enforcement:**
   - `QuotaManager.check_and_reserve()` runs **before every OpenRouter request** inside `LLMGateway`.
   - If daily/per-minute request or token budget is exhausted, `LLMGateway` returns `error_category="budget"`, and LangGraph transitions cleanly to `Abstain` (or static AST fallback in `full_analysis` mode).
4. **Deduplicated Context & Response Caching:**
   - `evidence_pool` deduplicates chunks by `chunk_id` before `assemble_context(max_tokens=4000)`.
   - `GenerationRequest.context_hash` + `repo_content_version` enables SQLite response caching for identical sub-tasks.

---

## 7. Phased Implementation Roadmap

| Phase | Objective | Key Files Affected | Dependencies | Acceptance Criteria |
|---|---|---|---|---|
| **Phase 0** | Fix existing `cmd_ask` `NameError` (`app/main.py:457`) and `LLMGateway` streaming bugs (`app/llm/gateway.py:198,298`) | `app/main.py`, `app/llm/gateway.py`, `app/rag/pipeline.py` | None | 100% of existing 422 tests pass |
| **Phase 1** | Replace Groq/Ollama with `OpenRouterProvider` as sole `LLMProvider` in `LLMGateway` | `config.py`, `app/llm/gateway.py`, `app/llm/providers/openrouter_provider.py` | Phase 0 | Sync & streaming OpenRouter calls work; `QuotaManager` reconciles `provider_input/output` & cost |
| **Phase 2** | Implement `SherlockToolRegistry` wrapping `IndexStore`, `SafeFilesystem`, and `CodeSearch` | `app/tools/registry.py` | Phase 0 | All 8 read-only tools pass unit tests with traversal/secret-redaction guards |
| **Phase 3** | Build LangGraph `SherlockAgentState`, Supervisor, Planner, Parallel Agents, Evaluator, Synthesizer, and Citation Validator | `app/orchestrator/graph.py`, `app/agents/*`, `app/api/routes.py` | Phases 1–2 | Bounded parallel execution, re-planning, and deterministic abstention verified with mocked OpenRouter |
| **Phase 4** | Integrate Langfuse tracing & privacy redaction (see `SHERLOCK_LANGFUSE_OBSERVABILITY.md`) | `app/observability/langfuse_tracer.py`, `app/llm/gateway.py` | Phase 3 | Full traces + costs in Langfuse with zero raw source-code leakage by default |
| **Phase 5** | Run evaluation suite (see `SHERLOCK_AGENT_EVALUATION_PLAN.md`) & benchmark against baseline | `evaluation/*` | Phase 4 | Published scorecard for retrieval, groundedness, agent/tool accuracy, cost, and latency |
