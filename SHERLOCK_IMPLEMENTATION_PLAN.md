# Sherlock: LangGraph + Langfuse + OpenRouter Implementation Plan

> **Scope:** Milestone-by-milestone upgrade plan from Baseline (`483af52`) to a controlled, observable, OpenRouter-only Agentic RAG platform.

---

## 1. Proposed Target Architecture Summary

- **Sole LLM Provider:** `OpenRouterProvider` behind existing `LLMGateway` + `QuotaManager` (Groq and Ollama removed from active architecture).
- **Orchestration:** LangGraph `StateGraph` (`SherlockState`) with Supervisor/Planner, dynamic selective & parallel execution of the 6 specialized agents (`Send`), bounded read-only `SherlockToolRegistry`, Evidence Evaluator, conditional Re-planning (`SHERLOCK_MAX_AGENT_ROUNDS=3`), Teacher/Synthesizer, and deterministic `citation_validator`.
- **Checkpointing:** Local SQLite checkpointing (`langgraph-checkpoint-sqlite`) aligned with Sherlock's local-first architecture.
- **Observability:** Opt-in, non-blocking Langfuse tracing across workflow, agent, tool, and OpenRouter generation layers with strict source-code redaction (`LANGFUSE_CAPTURE_CODE=false` by default).
- **Deterministic Core:** Preserved completely for offline indexing, AST extraction, FTS5/vector/hybrid search, citation validation, and static-AST fallback reports.

---

## 2. Dependency Changes

| Action | Package | Purpose |
|---|---|---|
| **Add** | `langgraph` | `StateGraph`, `Send`, conditional routing, `recursion_limit` |
| **Add** | `langgraph-checkpoint-sqlite` | Local SQLite workflow checkpointing & recovery |
| **Add** | `langfuse` | Workflow, agent, tool, and OpenRouter generation observability |
| **Sync `requirements.txt`** | `sentence-transformers`, `sqlite-vec`, `numpy`, `tiktoken` | Align `requirements.txt` with packages already required in `.venv` |
| **Remove (Milestone 6)** | `groq`, `ollama` | Eliminate obsolete provider SDKs once OpenRouter is verified |
| **Deprecate/Optional** | `langsmith` | Replaced by Langfuse as primary observability platform |

---

## 3. Migration Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Breaking CLI/Web API contracts** | High | Keep `/api/index/*`, `/api/ask`, `/api/ask/stream`, `/api/analyze`, `/api/chat/*` payloads backward-compatible |
| **Unbounded agent loops / OpenRouter spend** | High | Hard `SHERLOCK_MAX_AGENT_ROUNDS=3`, `max_tool_calls`, LangGraph `recursion_limit`, and pre-call `QuotaManager` USD + token caps |
| **Proprietary code leakage to Langfuse** | High | Default `LANGFUSE_CAPTURE_CODE=false`; redact secrets and file paths; never log API keys |
| **Prompt injection from analyzed repos** | High | Read-only `SherlockToolRegistry` only; strict system-prompt data/instruction boundary; no shell/write tools |
| **Loss of offline functionality** | Medium | Gate OpenRouter behind `SHERLOCK_LLM_ENABLED` + `OPENROUTER_API_KEY`; preserve model-free CLI & static-AST fallback |

---

## 4. Milestone Plan & Acceptance Criteria

- **Milestone 0 (Baseline & Architecture):** Verify 7 known issues, record baseline tests (350/361 + 61/61) and retrieval metrics, produce baseline & plan docs. *(Completed)*
- **Milestone 1 (Provider Consolidation — OpenRouter):** Fix `cmd_ask` `NameError` and `LLMGateway` streaming bugs; implement `OpenRouterProvider` (`app/llm/providers/openrouter_provider.py`) with retries, timeouts, streaming, and `usage.cost` extraction; extend `QuotaManager` with monthly/per-request/per-analysis spend limits; update `config.py` / `.env.example`.
  - *Acceptance:* All OpenRouter unit/streaming/quota tests pass; 100% of existing tests pass; zero Groq/Ollama calls.
- **Milestone 2 (LangGraph Foundation):** Define `SherlockState` (`app/orchestrator/state.py`), local SQLite checkpointer, Supervisor/Planner, wrapped 6 agent nodes, conditional routing, and bounded rounds (`app/orchestrator/graph.py`).
  - *Acceptance:* Graph executes simple vs. complex queries with conditional routing, bounded rounds, and checkpoint recovery tests passing.
- **Milestone 3 (Tool Registry & Parallel Agent Delegation):** Implement `SherlockToolRegistry` (`app/tools/registry.py`) wrapping `IndexStore`, `RepositoryIndexer`, `SafeFilesystem`, and `CodeSearch`; enable selective + parallel (`Send`) agent execution.
  - *Acceptance:* Tool schema validation, path containment, secret redaction, and parallel fan-out tests pass.
- **Milestone 4 (Evidence Evaluation & Re-Planning):** Implement Evidence Evaluator node, missing-evidence detection, bounded re-planning loop, and deterministic `citation_validator` + abstention gate.
  - *Acceptance:* Multi-hop re-planning and 0-citation abstention verified in mocked e2e tests.
- **Milestone 5 (Langfuse Observability):** Implement `LangfuseTracer` (`app/observability/langfuse_tracer.py`), nested trace/span/generation hierarchy, OpenRouter cost/token logging, redaction, and outage resilience.
  - *Acceptance:* Traces, spans, generations, and redaction verified; disabled/offline Langfuse causes zero errors.
- **Milestone 6 (Obsolete Provider Cleanup, Hardening & Evaluation):** Remove Groq/Ollama code, configs, tests, and docs; run all 10 e2e scenarios + security/prompt-injection tests; run OpenRouter vs. baseline benchmarks; complete all 8 required docs.
  - *Acceptance:* Full regression + security + e2e suite passes; benchmark scorecard documented.
