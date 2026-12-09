# Sherlock: OpenRouter Integration Readiness & Architecture Plan

> **Scope:** Architectural readiness assessment and phased integration plan based on direct inspection of `/Users/alisha/Desktop/Sherlock`. No code or configuration was modified.

---

## 1. Strategic Fit: Why OpenRouter Matters for Sherlock

Sherlock's deterministic foundation (SQLite FTS5, `sqlite-vec` embeddings, `SafeFilesystem`, AST symbol extraction, `context_builder`, and `citation_validator`) is already strong and fast (4–8 ms retrieval P50). Where Sherlock hits a wall today is **reasoning quality and model flexibility**:

1. **Local Ollama (`qwen3-coder:30b`)** is heavy for laptops, slow on complex multi-file synthesis (baseline total P50: 2.3s on tiny fixtures, much slower on large prompts), and frequently offline.
2. **GroqCloud (`GroqProvider`)** is already wired into `LLMGateway`, but locks Sherlock to Groq's model catalog and free-tier limits without multi-model routing or fallback.
3. **OpenRouter** exposes an OpenAI-compatible Chat Completions API across frontier reasoning models (e.g., Claude, GPT, Gemini, DeepSeek, Qwen) through a single key and endpoint—allowing Sherlock to route **simple tasks to fast/cheap models** and **complex architectural reasoning to stronger models**, while keeping its deterministic retrieval and citation-validation guardrails intact.

---

## 2. Capability-by-Capability Readiness Assessment

| Capability | What Sherlock Currently Does | What Is Missing | How OpenRouter Improves It | Calling Component | Deterministic vs. LLM | Worth API Cost? |
|---|---|---|---|---|---|---|
| **Architectural Q&A (`/api/ask`, `ask`)** | Hybrid search + 4,000-token context packing + `[S1]` citation validation + abstention (`app/rag/pipeline.py`) | Weak synthesis across >3–5 chunks when using small local models; high latency | Better synthesis, stricter `[S<n>]` instruction adherence, lower abstention on complex questions | `RAGPipeline` via `LLMGateway` (`inference_operation="rag_answer"`) | Retrieval & citation validation **stay deterministic**; synthesis uses LLM | **Yes** — high user value; bounded by 4k-token context |
| **Multi-File & Cross-File Dependency Reasoning** | Extracts Python `imports` and `symbol_references` deterministically (`app/indexer.py`), but RAG only sees isolated 60-line chunks | Cross-file call/data-flow reasoning across multiple retrieved modules | Frontier models synthesize interactions across 6–10 retrieved chunks without losing track of `[S<n>]` boundaries | `RAGPipeline` + `FlowTracerAgent` via `LLMGateway` | Symbol/import graph **stays deterministic**; narrative reasoning uses LLM | **Yes** — selectively for multi-file queries |
| **6-Agent Pipeline (`Mapper`, `Flow`, `Component`, `Data`, `Gap`, `Teacher`)** | Sequential Pydantic JSON generation via `BaseAgent._query_model_with_fallback` (`app/agents/base.py`), falling back to static AST | Static fallback is shallow (template-like); small local models often fail JSON schema validation or return empty fields | Higher schema compliance, deeper behavioral analysis (distinguishing what code *actually does* vs. naming), richer Gap & Teacher reports | `BaseAgent` via `LLMGateway` (`inference_operation="agent_<name>"`) | Static AST pre-pass **stays deterministic**; semantic synthesis uses LLM | **Yes** — once per repo analysis, cached on disk in `workspace/` |
| **Technical Report Generation (`TeacherAgent`)** | Synthesizes 10-page report + 25 architectural Q&As (`app/agents/teacher.py`) | Verbose or generic output when local model is offline/weak | Cohesive, first-principles architectural walkthroughs and accurate Mermaid diagrams | `TeacherAgent` via `LLMGateway` | JSON/Markdown serialization **stays deterministic**; prose/synthesis uses LLM | **Yes** — highest-impact user deliverable |
| **Root-Cause & Gap Analysis (`GapAnalystAgent`)** | Scans `TODO`/`FIXME` and prompts LLM for `Confirmed`/`Likely`/`Architectural` issues | Misses subtle architectural/security issues in static fallback | Stronger reasoning over error-handling gaps, concurrency bugs, and security assumptions | `GapAnalystAgent` via `LLMGateway` | `TODO`/regex/AST checks **stay deterministic**; risk synthesis uses LLM | **Yes** (if grounded in retrieved snippets) |
| **Structured JSON Output Generation** | `BaseAgent._query_gateway_structured()` (`app/agents/base.py:114-156`) strips markdown fences and runs `json.loads` + `model_validate` | No `response_format` / JSON-schema enforcement; brittle regex cleanup | OpenRouter supports OpenAI-style `response_format` (`json_object` / `json_schema`) on compatible models | `OpenRouterProvider` + `BaseAgent` | Pydantic validation **stays deterministic**; generation uses LLM | **Yes** — reduces retries & wasted tokens |
| **Code Indexing, Chunking, Search, Citation Validation** | `RepositoryIndexer`, `IndexStore`, `context_builder`, `citation_validator` | N/A (already deterministic) | **Do NOT use an LLM** — would destroy speed (4–8 ms), cost, and grounding guarantees | N/A | **100% Deterministic** | **No — Never use LLM** |

---

## 3. Proposed Architecture for OpenRouter Integration

### 3.1 Core Architectural Principle
**Do not replace deterministic retrieval, AST parsing, BM25, vector search, or citation validation with an LLM.** OpenRouter must plug in **strictly behind `LLMGateway` (`app/llm/gateway.py`) as an `LLMProvider` implementation**, alongside `OllamaProvider` and `GroqProvider`, preserving local Ollama and model-free modes.

### 3.2 Fitting Into the Existing `LLMProvider` Abstraction
Sherlock already defines `LLMProvider` in `app/llm/models.py:124-152`:
- `name: str`
- `generate(request: GenerationRequest) -> GenerationResult`
- `generate_stream(request: GenerationRequest) -> AsyncGenerator[str, None]`
- `check_health() -> Dict[str, Any]`
- `estimate_tokens(text: str) -> int`
- `close() -> None`

We should add `app/llm/providers/openrouter_provider.py` (`OpenRouterProvider`) implementing this exact protocol over `httpx` targeting `https://openrouter.ai/api/v1/chat/completions` (supporting `HTTP-Referer` and `X-Title` headers, `response_format`, and SSE `stream: true` parsing with `usage` extraction).

### 3.3 Necessary Fixes & Enhancements to `LLMGateway` (`app/llm/gateway.py`)
Before adding OpenRouter, several structural gaps in `LLMGateway` must be addressed:

1. **Fix Existing Gateway Bugs:**
   - Pass `start_wall` into `_stream_with_reconcile()` (`app/llm/gateway.py:198, 298`).
   - Return an async error generator (instead of a `GenerationResult`) when quota is exceeded during `generate_stream()` (`app/llm/gateway.py:189-190`).
   - Use `result.usage.provider_input` when available in `_reconcile_and_record()` (`app/llm/gateway.py:352`) instead of always overwriting with `estimated_input`.
2. **Explicit Provider Routing (Not `"/"` Heuristic):**
   - Currently `_provider_for_model()` (`app/llm/gateway.py:160-167`) assumes any model containing `"/"` is `"groq"`. OpenRouter models *also* use `"provider/model"` format (e.g., `anthropic/claude-3.5-sonnet`, `openai/gpt-4o-mini`).
   - Replace this heuristic with explicit provider prefixes or a **task-routing table** in `config.py` mapping `inference_operation` → `(provider, model, max_output_tokens, timeout)`.
3. **Per-Task Model Configuration:**
   - Allow `config.py` / env vars to assign different models per `inference_operation`:
     - `rag_answer` → fast, cost-efficient model
     - `agent_mapper` / `agent_data` → lightweight structured-JSON model
     - `agent_component` / `agent_flow` / `agent_gap` / `agent_teacher` → stronger reasoning model
4. **Retries, Timeouts & Provider Fallback Chain:**
   - Add bounded exponential backoff with jitter **only for transient non-streaming errors** (429, 502, 503, timeouts; never retry mid-stream).
   - Add configurable **fallback chain** (e.g., `openrouter` → `groq` → `ollama` → deterministic AST fallback in `BaseAgent`), ensuring Sherlock never hard-crashes when an external API is down or rate-limited.
5. **Token, Cost & Budget Enforcement (`QuotaManager`):**
   - Extend `QuotaManager` (`app/llm/quota_manager.py`) to record `provider_input`, `provider_output`, and optional `estimated_cost_usd` (or OpenRouter `usage.cost` if returned), alongside existing daily/per-minute request & token caps.
6. **Prompt Versioning & Structured Output Validation:**
   - Tag `GenerationRequest.metadata["prompt_version"]` on all RAG and agent prompts so evaluation regressions can be traced to prompt changes.
   - Support optional `response_format` on `GenerationRequest` for Pydantic-backed agents while retaining `BaseAgent`'s JSON repair + `model_validate()` as defense-in-depth.
7. **Observability & Privacy:**
   - Ensure `OpenRouterProvider` never logs `Authorization` headers or API keys.
   - Fix `RAGPipeline` (`app/rag/pipeline.py:270, 675`) so `metadata.model_name` records the *actual* gateway provider/model used, not `self.ollama_client.model`.
   - Note privacy boundary: when `LLM_PROVIDER=openrouter`, retrieved code chunks (`<= 4000` tokens) or agent summaries are sent off-machine. Surface an explicit UI indicator showing whether inference is **Local (Model-Free / Ollama)** vs **Cloud (OpenRouter / Groq)**.

---

## 4. Cost & Performance Considerations

*(Note: No pricing numbers are fabricated here. Exact per-1M-token input/output rates must be verified against OpenRouter's live `/api/v1/models` endpoint or pricing table before production rollout.)*

### 4.1 Token Consumption Profile by Operation
- **Highest Token Consumers:**
  1. **6-Agent Full Analysis (`Orchestrator`):** 6 sequential LLM calls per repository (`Mapper`, `Flow`, `Component`, `Data`, `Gap`, `Teacher`), where `TeacherAgent` consumes summaries from all 5 prior agents.
  2. **Multi-turn Chat (`POST /api/chat/sessions/.../messages`):** Accumulates conversation history + retrieved context per turn.
  3. **RAG Q&A (`RAGPipeline.ask`):** Bounded by `max_context_tokens=4000` + ~600 tokens system/question overhead + up to `llm_max_output_tokens=1500`.
- **Inexpensive-Model Candidates:** `rag_answer` (single-file/lookup queries), `agent_mapper`, `agent_data`.
- **Strong-Reasoning-Model Candidates:** `agent_teacher`, `agent_gap`, `agent_flow`, and complex multi-file architectural Q&A.
- **Never-LLM Operations:** Repository scanning, file filtering, AST parsing, chunking, FTS5 search, embedding generation (`all-MiniLM-L6-v2`), RRF fusion, context assembly, and `[S<n>]` citation validation.

### 4.2 Cost Reduction Levers Already Present or Easy to Add
1. **Response Caching:** `GenerationRequest` already has `repo_id` and `context_hash` fields (`app/llm/models.py:47-48`), and `config.py:83` has `llm_repo_content_version`, but **no response cache is implemented yet**. Caching `(provider, model, prompt_version, repo_content_version, context_hash, query_hash)` in SQLite would eliminate repeat costs for identical queries and re-runs.
2. **Context Selection Optimization:** Fixing RRF fusion (or using dense-only / tuned weights) and switching from 60-line fixed blocks to AST-boundary chunks reduces irrelevant tokens sent to the LLM.
3. **Existing Budget Guardrails:** `QuotaManager` (`llm_daily_request_budget=100`, `llm_daily_token_budget=50000`, `llm_per_minute_request_limit=20`, `llm_max_concurrent_requests=2`) already prevents runaway spend.

---

## 5. Recommended Implementation Roadmap

### Phase 0: Stabilize Baseline & Fix Existing Bugs
- **Objective:** Fix broken CLI `ask`, gateway streaming bugs, and establish a clean test + retrieval baseline before adding new providers.
- **Files Affected:** `app/main.py` (`cmd_ask` import & gateway wiring), `app/llm/gateway.py` (`start_wall`, streaming quota error, `provider_input` reconciliation), `app/rag/pipeline.py` (`metadata.model_name`).
- **Dependencies:** None.
- **Benefits:** Restores 100% passing test suite (fixing the 10 `NameError` test errors) and makes `LLMGateway` safe for streaming.
- **Risks:** Low.
- **Acceptance Criteria:** All 361 tests in `tests/` and 61 tests in `evaluation/tests/` pass; CLI `ask --stream` works with `LLMGateway`.
- **Tests Required:** Re-run `test_cli_ask.py`, `test_cli_stream.py`, plus new unit tests for `LLMGateway.generate_stream` quota-exceeded and reconciliation paths.

### Phase 1: Provider Abstraction Hardening & `OpenRouterProvider`
- **Objective:** Implement `OpenRouterProvider` behind `LLMProvider` and replace the `"/"` model-routing heuristic in `LLMGateway`.
- **Files Affected:** `config.py`, `.env.example`, `app/llm/models.py`, `app/llm/gateway.py`, new `app/llm/providers/openrouter_provider.py`, `app/api/routes.py` (`/api/health`).
- **Dependencies:** Phase 0.
- **Benefits:** Provider-independent routing across OpenRouter, Groq, and Ollama; accurate provider token usage tracking.
- **Risks:** Misrouted model IDs if backward compatibility with `GROQ_MODEL="openai/gpt-oss-120b"` isn't preserved.
- **Acceptance Criteria:** `LLM_PROVIDER=openrouter` works for both sync and streaming `RAGPipeline` calls; API keys are never logged; `/api/health` reports active provider status.
- **Tests Required:** Mocked `httpx` unit tests for `OpenRouterProvider` (sync, SSE streaming, 429/timeout error normalization, key redaction) and `LLMGateway` provider selection.

### Phase 2: Per-Task Routing, Structured Outputs & Fallback Chain
- **Objective:** Enable per-operation model selection, JSON-schema/`response_format` support for the 6 agents, and automatic fallback (`openrouter` → `ollama` → static AST).
- **Files Affected:** `config.py`, `app/llm/models.py`, `app/llm/gateway.py`, `app/agents/base.py`.
- **Dependencies:** Phase 1.
- **Benefits:** Higher-quality 10-page reports and fewer Pydantic validation failures; zero-crash resilience when OpenRouter is unreachable.
- **Risks:** Higher token spend if all 6 agents default to expensive frontier models.
- **Acceptance Criteria:** Each agent passes `inference_operation="agent_<name>"`; structured output parses cleanly; simulated OpenRouter outage falls back cleanly to Ollama or static AST.
- **Tests Required:** Agent fallback tests, structured output parsing tests, per-operation model routing tests.

### Phase 3: Response Caching, Cost Controls & Observability
- **Objective:** Implement SQLite response caching keyed by `repo_content_version` + `context_hash`, prompt versioning, USD cost tracking, and UI privacy/provider indicator.
- **Files Affected:** `app/llm/quota_manager.py`, `app/llm/usage_tracker.py`, `app/llm/gateway.py`, `frontend/index.html`, `frontend/app.js`.
- **Dependencies:** Phase 1–2.
- **Benefits:** Eliminates duplicate API spend on repeated queries; gives users visibility into local vs. cloud inference and token/cost budgets.
- **Risks:** Stale cache hits if `repo_content_version` is not invalidated on re-index.
- **Acceptance Criteria:** Repeated identical RAG queries hit cache with 0 external API calls; UI clearly displays active provider (`Local` vs `OpenRouter`).
- **Tests Required:** Cache hit/invalidation tests on re-index, quota USD/token accounting tests.

### Phase 4: Retrieval & Chunking Improvements + End-to-End Evaluation
- **Objective:** Address retrieval/chunking debt (AST-aware Python chunking, RRF tuning) and benchmark OpenRouter vs. Ollama on faithfulness, groundedness, citation precision, and latency.
- **Files Affected:** `app/indexer.py`, `app/storage.py`, `evaluation/rag_runner.py`, `evaluation/langsmith_runner.py`.
- **Dependencies:** Phase 1–3.
- **Benefits:** Measurable proof of whether OpenRouter improves groundedness and reduces abstention rate without sacrificing citation precision.
- **Risks:** Evaluation dataset (`gold_standard.json`) currently lacks reference answer texts and only covers 35 synthetic queries; will need expansion for statistically robust RAG answer grading.
- **Acceptance Criteria:** Published before/after scorecard comparing Ollama vs. OpenRouter (cheap vs. reasoning models) on faithfulness, citation validity, abstention accuracy, TTFT, and cost per query.
- **Tests Required:** Reproducible evaluation run in `evaluation/` with saved JSON/Markdown report.
