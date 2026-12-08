"""Sherlock Orchestrator.

Coordinates the multi-agent pipeline via LangGraph (SherlockGraphOrchestrator):
1. Validates project path
2. Scans and indexes codebase (AST & hierarchy)
3. Executes conditionally selected agents with SQLite checkpointing
4. Aggregates findings into the shared AnalysisContext
5. Persists structured JSON and Markdown artifacts
6. Emits live progress events for web UI
"""

import logging
from pathlib import Path
from typing import Optional, Callable, Dict, Any

from config import config, SherlockConfig
from app.analysis.context import AnalysisContext
from app.analysis.artifacts import ArtifactManager
from app.analysis.models import TenPageReport
from app.llm.gateway import LLMGateway
from app.orchestrator.graph import SherlockGraphOrchestrator

logger = logging.getLogger(__name__)


class Orchestrator:
    """Central pipeline coordinator for Sherlock."""

    def __init__(
        self,
        sherlock_cfg: Optional[SherlockConfig] = None,
        gateway: Optional[LLMGateway] = None,
    ):
        self.cfg = sherlock_cfg or config
        self.gateway = gateway or LLMGateway(self.cfg)
        self.artifact_mgr = ArtifactManager(self.cfg.workspace_dir)
        self.graph_orchestrator = SherlockGraphOrchestrator(
            sherlock_cfg=self.cfg,
            gateway=self.gateway,
        )

        # In-memory registry of analyses
        self.active_analyses: Dict[str, AnalysisContext] = {}

        # Expose agent instances for direct inspection/testing compatibility
        self.agent_mapper = self.graph_orchestrator.agents["repository_mapper"]
        self.agent_flow = self.graph_orchestrator.agents["flow_tracer"]
        self.agent_component = self.graph_orchestrator.agents["component_analyst"]
        self.agent_data = self.graph_orchestrator.agents["data_integration_analyst"]
        self.agent_gap = self.graph_orchestrator.agents["gap_analyst"]
        self.agent_teacher = self.graph_orchestrator.agents["teacher"]

    def run_analysis(
        self,
        project_path: Path | str,
        analysis_id: Optional[str] = None,
        progress_callback: Optional[Callable[[AnalysisContext], None]] = None,
    ) -> TenPageReport:
        """Execute the full LangGraph-orchestrated analysis pipeline."""
        path = Path(project_path).resolve()
        if not path.exists():
            raise ValueError(f"Project directory does not exist: {path}")
        if not path.is_dir():
            raise ValueError(f"Project path is not a directory: {path}")

        ctx = AnalysisContext(project_path=path, analysis_id=analysis_id)
        self.active_analyses[ctx.analysis_id] = ctx

        try:
            final_state = self.graph_orchestrator.run(
                ctx=ctx,
                user_question="Analyze repository architecture",
                mode="full_analysis",
                progress_callback=progress_callback,
            )
            if final_state.get("fatal_error"):
                raise RuntimeError("; ".join(final_state.get("errors") or ["Analysis failed"]))

            self.artifact_mgr.save_all_artifacts(ctx)
            logger.info("[%s] Analysis complete! Artifacts saved.", ctx.analysis_id)
            return ctx.ten_page_report  # type: ignore[return-value]
        except Exception as e:
            logger.error("[%s] Analysis failed: %s", ctx.analysis_id, e, exc_info=True)
            ctx.status = "failed"
            ctx.errors.append(str(e))
            if progress_callback:
                try:
                    progress_callback(ctx)
                except Exception:
                    pass
            raise

    def resume_analysis(
        self,
        analysis_id: str,
        progress_callback: Optional[Callable[[AnalysisContext], None]] = None,
    ) -> TenPageReport:
        """Resume an interrupted analysis from its saved SQLite checkpoint."""
        final_state = self.graph_orchestrator.resume(
            analysis_id, progress_callback=progress_callback
        )
        ctx = self.graph_orchestrator._contexts[analysis_id]
        self.active_analyses[analysis_id] = ctx
        if final_state.get("fatal_error"):
            raise RuntimeError("; ".join(final_state.get("errors") or ["Resumed analysis failed"]))
        self.artifact_mgr.save_all_artifacts(ctx)
        return ctx.ten_page_report  # type: ignore[return-value]

    def get_analysis(self, analysis_id: str) -> Optional[AnalysisContext]:
        """Retrieve analysis context by ID."""
        return self.active_analyses.get(analysis_id)
