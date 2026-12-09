# Sherlock: Agentic RAG Evaluation Plan & Dataset Design

> **Scope:** Comprehensive evaluation strategy extending Sherlock's existing `evaluation/` framework (`evaluation/datasets/gold_standard.json`, `evaluation/metrics.py`, `evaluation/rag_runner.py`) to cover LangGraph multi-agent orchestration, OpenRouter inference, and Langfuse scoring.

---

## 1. Evaluation Architecture

Evaluation operates in two complementary modes:
1. **Deterministic Offline CI Suite (`unittest` + `evaluation/metrics.py`):** Zero-cost, runs on every PR using existing 35-query synthetic fixtures + mocked OpenRouter responses to verify retrieval, citation validation, tool contracts, and graph routing.
2. **Online / Benchmark Evaluation Suite (OpenRouter + Langfuse Datasets):** Runs on-demand or before releases against curated multi-file repositories (including Sherlock itself) and logs all metrics as **Langfuse Scores** linked to trace IDs, prompt versions, and OpenRouter model configurations.

---

## 2. Evaluation Datasets & Metrics by Dimension

### 2.1 Retrieval Quality
- **Dataset:** Expand `evaluation/datasets/gold_standard.json` (currently 35 queries across 4 small synthetic repos) with **50+ queries** over real multi-file codebases (e.g., Sherlock itself + 2 open-source Python repos) with file-level and chunk-level relevance labels.
- **Metrics:** `Recall@1`, `Recall@5`, `Recall@10`, `Precision@1`, `MRR`, `nDCG@5`, `retrieval_latency_p50_ms`, `retrieval_latency_p95_ms`.
- **Gate:** Must not regress below current dense/hybrid baseline (`Recall@5 >= 0.91`, `MRR >= 0.84` on `gold_standard.json`).

### 2.2 Answer Correctness
- **Dataset:** 40+ `(repo_id, question, reference_answer, key_facts[], expected_behavior: "answer" | "abstain")` examples, including unanswerable/out-of-scope questions.
- **Metrics:** Key-fact coverage (0.0–1.0), LLM-as-judge correctness score (1–5 normalized to 0.0–1.0 via Langfuse Evaluator), and **correct abstention rate** on unanswerable queries.

### 2.3 Citation Validity (Deterministic)
- **Dataset:** All answerable + unanswerable evaluation queries.
- **Metrics (computed by `app/rag/citation_validator.py` & `app/rag/langsmith_metrics.py`):**
  - `citation_validity_rate`: valid `[S<n>]` citations / total `[S<n>]` citations (target: `1.00`).
  - `citation_coverage_rate`: factual claims/sentences carrying at least one valid citation.
  - `false_abstention_rate`: answerable queries that abstained due to 0 valid citations.

### 2.4 Groundedness (Faithfulness)
- **Dataset:** Same 40+ QA dataset.
- **Metrics:** Claim-level entailment check—each claim in `draft_answer` is verified against the actual text of its cited `[S<n>]` chunks (via LLM-as-judge or NLI scorer), producing `groundedness_rate` (`supported_claims / total_claims`) and `hallucination_rate`.

### 2.5 Agent Selection Accuracy
- **Dataset:** 30+ labeled routing cases mapping `(question, repo_metadata)` → `expected_route` (`fast_rag` vs `planned_agents`) and `expected_agents: Set[str]` (e.g., `"How do routes call the DB?"` → `{"flow_tracer", "data_integration_analyst"}`).
- **Metrics:**
  - `route_accuracy` (exact match on `fast_rag` vs `planned_agents`).
  - `agent_selection_f1` (precision/recall of `active_agents` vs `expected_agents`).

### 2.6 Tool Selection Accuracy
- **Dataset:** 30+ sub-task prompts with `expected_tools: List[str]` and `required_arg_constraints` (e.g., symbol lookup must call `lookup_symbol_definitions` or `trace_symbol_references`, not `list_repo_files` repeatedly).
- **Metrics:**
  - `tool_recall`: fraction of expected tools invoked.
  - `tool_error_rate`: invalid tool arguments or out-of-bounds calls rejected by `SherlockToolRegistry`.
  - `redundant_tool_call_rate`: duplicate identical tool+arg calls within one investigation.

### 2.7 Re-Planning Effectiveness
- **Dataset:** 15+ multi-hop queries deliberately requiring 2+ hops (e.g., route handler → service → storage → schema) where initial top-K retrieval misses a downstream file.
- **Metrics:**
  - `replan_trigger_precision`: did the Evidence Evaluator trigger re-planning when initial evidence was incomplete, and skip re-planning when sufficient?
  - `replan_recovery_rate`: fraction of cases where `evidence_coverage` or `answer_correctness` improved after re-plan (`plan_iteration > 1`) vs. `plan_iteration == 1`.

### 2.8 Cost per Investigation
- **Dataset:** Stratified across 3 tiers: Simple Lookup (`fast_rag`), Multi-File Reasoning (`planned_agents`, 2–3 agents), Full 6-Agent Audit (`full_analysis`).
- **Metrics (from Langfuse `Generation.cost_details` + `QuotaManager`):**
  - `avg_tokens_per_investigation` (input vs output).
  - `p50_cost_usd` and `p95_cost_usd` per tier.
  - `budget_rejection_rate` (how often `QuotaManager` blocks calls).

### 2.9 End-to-End Latency
- **Dataset:** Same 3-tier workload (minimum 5 repetitions per query, matching `evaluation/baseline_benchmark.py` methodology).
- **Metrics:**
  - `ttft_p50_ms` / `ttft_p95_ms` (streaming).
  - `e2e_p50_ms` / `e2e_p95_ms` (total investigation duration).
  - Stage breakdown: `retrieval_ms`, `planning_ms`, `parallel_agents_ms`, `synthesis_ms`, `citation_validation_ms`.

---

## 3. Langfuse Experiment Workflow & Regression Gates

1. **Dataset Upload:** Store datasets in Langfuse Datasets (`sherlock-rag-qa-v1`, `sherlock-routing-v1`, `sherlock-multihop-v1`).
2. **Experiment Runner (`evaluation/langfuse_eval_runner.py`):** Runs the LangGraph pipeline per dataset item, attaching `dataset_run_name` (e.g., `openrouter-<model>-prompt-v1`) to each Langfuse trace.
3. **Automated Scoring:**
   - Deterministic scorers (`citation_validity_rate`, `route_accuracy`, `tool_error_rate`, `cost_usd`, `e2e_ms`) run locally and push `Score`s to Langfuse.
   - LLM-as-judge scorers (`answer_correctness`, `groundedness_rate`) run asynchronously via Langfuse Evaluators or a dedicated judge model on OpenRouter.
4. **Release Gate:** Before promoting a new OpenRouter model or prompt version, compare against the baseline run in Langfuse:
   - `citation_validity_rate == 1.00`
   - `groundedness_rate >= 0.90`
   - `e2e_p95_ms` and `p95_cost_usd` within configured thresholds.
