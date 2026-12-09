# Sherlock: Langfuse Observability & Telemetry Architecture

> **Scope:** Observability design for LangGraph + OpenRouter + Sherlock. Replaces the optional LangSmith requirement with Langfuse while preserving proprietary source-code privacy and zero-overhead offline operation.

---

## 1. Integration Architecture (No Duplicated Responsibilities)

Langfuse is integrated as a **passive, non-blocking observer** at two exact boundaries—never duplicating `QuotaManager`'s durable budget enforcement:

1. **Orchestration Layer (`app/orchestrator/graph.py` via `LangfuseInvestigationTracer`):**
   - Creates one **Root Trace** per user investigation (`/api/ask`, `/api/ask/stream`, `/api/analyze`, CLI `ask`).
   - Wraps each LangGraph node (`supervisor`, `planner`, `agent_*`, `evidence_evaluator`, `synthesizer`, `citation_validator`) in a **Span**.
   - Wraps each `SherlockToolRegistry` invocation in a child **Tool Span** under the calling agent's span.
2. **Inference Layer (`app/llm/gateway.py`):**
   - Inside `LLMGateway._reconcile_and_record()` and `_stream_with_reconcile()`, emits a Langfuse **Generation** observation attached to the active trace/span context (`trace_id`, `parent_span_id` passed via `GenerationRequest.metadata`).
   - Captures OpenRouter's authoritative `model`, `usage.prompt_tokens`, `usage.completion_tokens`, `usage.cost` (when returned by OpenRouter), `ttft_ms`, `total_latency_ms`, retry count, and `error_category`.
   - `QuotaManager` (`index/llm_quota.db`) remains the **system of record for hard budget enforcement**; Langfuse is the **system of record for distributed tracing, cost analytics, and evaluation**.

---

## 2. Proprietary Source Code Protection Policy

Building on Sherlock's existing redaction philosophy (`app/langsmith_config.py`, `app/rag/tracing.py`), **proprietary source code must never leak to external observability servers by default**:

| Data Element | Default (`LANGFUSE_CAPTURE_CODE=false`) | Opt-In Self-Hosted (`LANGFUSE_CAPTURE_CODE=true`) |
|---|---|---|
| **User Question** | Redacted or length/hash only if `LANGFUSE_CAPTURE_IO=false`; included if `LANGFUSE_CAPTURE_IO=true` | Captured |
| **File Paths** | Pseudonymized/basename-only or SHA-256 prefix when `LANGFUSE_REDACT_PATHS=true` | Repo-relative path |
| **Chunk / File `content`** | **NEVER SENT** — replaced with `{chunk_id, line_range, char_len, sha256_prefix}` | Truncated snippet (max 500 chars), secrets still redacted |
| **LLM Prompts & Completions** | **NEVER SENT** — replaced with `{prompt_version, context_tokens, output_tokens, cited_source_ids}` | Captured (after secret-pattern scrubbing) |
| **API Keys / Env Vars** | **NEVER SENT** (scrubbed by `sanitize_for_trace()`) | **NEVER SENT** |
| **Repo Identifier** | Truncated SHA-256 hash (`safe_repo_id()`) | Truncated SHA-256 hash or `repo_name` |

---

## 3. Trace & Telemetry Schema

### 3.1 Hierarchy
```text
Trace: sherlock.investigation (trace_id = investigation_id)
 ├── Span: node.supervisor
 │    └── Generation: openrouter.call (op="supervisor")
 ├── Span: node.planner (iteration=1)
 │    └── Generation: openrouter.call (op="planner")
 ├── Span: node.agent.flow_tracer (parallel branch)
 │    ├── Span: tool.hybrid_code_search
 │    ├── Span: tool.trace_symbol_references
 │    └── Generation: openrouter.call (op="agent_flow_tracer")
 ├── Span: node.agent.component_analyst (parallel branch)
 │    ├── Span: tool.read_repo_file
 │    └── Generation: openrouter.call (op="agent_component_analyst")
 ├── Span: node.evidence_evaluator (iteration=1)
 │    └── Generation: openrouter.call (op="evidence_evaluator")
 ├── Span: node.synthesizer
 │    └── Generation: openrouter.call (op="final_synthesizer")
 └── Span: node.citation_validator (deterministic)
      └── Scores: citation_validity_rate, abstained, groundedness
```

### 3.2 Required Telemetry Fields Mapped to Langfuse Primitives

| Requirement | Langfuse Object | Field / Metadata Key | Source |
|---|---|---|---|
| Complete investigation traces | `Trace` | `id=investigation_id`, `session_id`, `tags=[mode, route_decision]` | `Orchestrator` / `graph.py` |
| Agent execution spans & duration | `Span` (`node.agent.<name>`) | `start_time`, `end_time`, `metadata.duration_ms`, `metadata.task_id` | LangGraph node wrapper |
| Model calls & identifiers | `Generation` | `model` (actual OpenRouter model ID), `model_parameters={temperature, max_tokens}` | `OpenRouterProvider` / `LLMGateway` |
| Input / output tokens | `Generation.usage_details` | `input`, `output`, `total` (from OpenRouter `usage`, fallback to estimator) | `GenerationResult.usage` |
| API latency & TTFT | `Generation.metadata` | `ttft_ms`, `total_latency_ms`, `tokens_per_second` | `GenerationResult.timing` |
| Actual API costs | `Generation.cost_details` | `total_cost_usd` (OpenRouter `usage.cost` or configured rate table) | `OpenRouterProvider` |
| Errors and retries | `Generation` / `Span` | `level="ERROR"`, `status_message`, `metadata.error_category`, `metadata.retry_count` | `LLMGateway` |
| Tool calls | `Span` (`tool.<name>`) | `input` (sanitized args), `output` (result count, latency_ms, truncated flag) | `SherlockToolRegistry` |
| Planning iterations | `Trace.metadata` + `Span` | `plan_iterations`, `replan_reasons`, `evidence_gaps` | `Planner` / `Evaluator` |
| Agent selection & delegation | `Span` (`node.planner`) | `metadata.selected_agents`, `metadata.route_decision` | `Supervisor` / `Planner` |
| Retrieval results | `Span` (`tool.*_search`) | `metadata.num_results`, `metadata.top_rrf_score`, `metadata.dedup_count` | `IndexStore` / `context_builder` |
| Citation validation outcomes | `Span` (`node.citation_validator`) + `Score` | `citations_total`, `citations_valid`, `abstained`, `abstention_reason` | `citation_validator.py` |

---

## 4. Configuration & Resilience

- **Environment Variables:** `LANGFUSE_ENABLED=false` (default), `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `LANGFUSE_CAPTURE_CODE=false`, `LANGFUSE_CAPTURE_IO=false`, `LANGFUSE_REDACT_PATHS=true`.
- **Failure Isolation:** All Langfuse SDK calls are wrapped in `try/except` with background async batching (`flush_at`, `flush_interval`). If Langfuse is offline, misconfigured, or disabled, `LangfuseInvestigationTracer` acts as a zero-cost no-op—never blocking or failing user queries.
- **Migration from LangSmith:** Existing `app/rag/langsmith_metrics.py` metric computation functions (retrieval Recall@K, MRR, nDCG@K, citation validity, abstention accuracy) remain pure Python and can emit their computed results directly as Langfuse `Score` objects.
