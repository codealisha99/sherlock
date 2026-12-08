"""LLM Gateway for Sherlock.

Routes all inference calls through OpenRouter while enforcing authoritative
application-level budgets, tracking usage, normalizing errors, and preserving
streaming semantics.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, AsyncGenerator, Dict, Optional

from app.llm.models import (
    GenerationRequest,
    GenerationResult,
    LLMProvider,
    TokenUsage,
)
from app.llm.providers.openrouter_provider import (
    OpenRouterProvider,
    OpenRouterRateLimitError,
)
from app.llm.quota_manager import QuotaManager
from app.llm.usage_tracker import UsageTracker
from config import config, SherlockConfig

logger = logging.getLogger(__name__)


class GatewayError(Exception):
    """Structured gateway error."""

    def __init__(
        self,
        message: str,
        error_category: str = "provider",
        status_code: int = 500,
        retry_after_seconds: Optional[float] = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_category = error_category
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class LLMGateway:
    """Central inference gateway for Sherlock (OpenRouter only)."""

    def __init__(
        self,
        sherlock_cfg: Optional[SherlockConfig] = None,
        provider: Optional[LLMProvider] = None,
    ):
        self.cfg = sherlock_cfg or config
        self._quota = QuotaManager(
            db_path=self.cfg.llm_quota_db_path,
            daily_request_budget=int(self.cfg.llm_daily_request_budget),
            daily_token_budget=int(self.cfg.llm_daily_token_budget),
            per_minute_request_limit=int(self.cfg.llm_per_minute_request_limit),
            per_minute_token_limit=int(self.cfg.llm_per_minute_token_limit),
            max_concurrent_requests=int(self.cfg.llm_max_concurrent_requests),
            monthly_spend_limit_usd=self.cfg.llm_max_monthly_spend_usd,
            per_request_spend_limit_usd=self.cfg.llm_max_request_spend_usd,
            per_analysis_spend_limit_usd=self.cfg.llm_max_analysis_spend_usd,
        )
        self._tracker = UsageTracker(self._quota)
        self._providers: Dict[str, LLMProvider] = {}
        self._default_provider: Optional[str] = None
        self._lock = threading.Lock()
        self._initialize_providers(provider)

    def _initialize_providers(self, injected_provider: Optional[LLMProvider] = None) -> None:
        if injected_provider is not None:
            self._providers[injected_provider.name] = injected_provider
            self._default_provider = injected_provider.name
            return

        api_key = (self.cfg.openrouter_api_key or "").strip()
        if api_key:
            self._providers["openrouter"] = OpenRouterProvider(
                api_key=api_key,
                model=self.cfg.openrouter_model,
                base_url=self.cfg.openrouter_base_url,
                timeout_seconds=int(self.cfg.openrouter_timeout_seconds),
                max_retries=int(self.cfg.openrouter_max_retries),
                site_url=self.cfg.openrouter_site_url,
                app_name=self.cfg.openrouter_app_name,
            )
            self._default_provider = "openrouter"
        else:
            self._default_provider = None

        logger.info(
            "LLM Gateway initialized. default_provider=%s, providers=%s",
            self._default_provider,
            list(self._providers.keys()),
        )

    def _get_provider(self, name: Optional[str] = None) -> LLMProvider:
        target = name or self._default_provider or "openrouter"
        if target not in self._providers:
            raise GatewayError(
                "OpenRouter API key is not configured. Set OPENROUTER_API_KEY to enable LLM features.",
                error_category="provider",
                status_code=503,
            )
        return self._providers[target]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Non-streaming generation with authoritative quota & spend enforcement."""
        try:
            provider = self._get_provider()
        except GatewayError as exc:
            return GenerationResult(
                request_id=request.request_id,
                provider="openrouter",
                model=request.model or self.cfg.openrouter_model,
                text="",
                error=exc.message,
                error_category=exc.error_category,
            )
        return self._generate_with_quota(provider, request, stream=False)

    async def generate_stream(
        self, request: GenerationRequest
    ) -> AsyncGenerator[str, None]:
        """Streaming generation with quota enforcement and consistent iterable contract."""
        try:
            provider = self._get_provider()
        except GatewayError as exc:
            yield f"__error__:{json.dumps({'message': exc.message, 'error_category': exc.error_category})}__\n"
            return

        agen = self._generate_with_quota(provider, request, stream=True)
        async for chunk in agen:
            yield chunk

    # ------------------------------------------------------------------ #
    # Core generation with quota
    # ------------------------------------------------------------------ #
    def _generate_with_quota(
        self,
        provider: LLMProvider,
        request: GenerationRequest,
        stream: bool,
    ) -> Any:
        estimated_input = provider.estimate_tokens(request.to_prompt())
        max_output = request.max_output_tokens or int(self.cfg.llm_max_output_tokens)

        decision = self._quota.check_and_reserve(
            request_id=request.request_id,
            estimated_input_tokens=estimated_input,
            max_output_tokens=max_output,
            operation=request.inference_operation,
            estimated_cost_usd=request.estimated_cost_usd,
            analysis_id=request.analysis_id,
        )
        if not decision.allowed:
            if stream:
                return self._budget_exceeded_stream(request, decision)
            return self._budget_exceeded_result(request, decision)

        reservation_id = decision.reservation_id or ""
        start_wall = time.time()
        t0 = time.monotonic()

        try:
            if stream:
                return self._stream_with_reconcile(
                    provider, request, reservation_id, estimated_input, max_output, start_wall, t0
                )
            result = provider.generate(request)
            self._reconcile_and_record(
                provider,
                request,
                reservation_id,
                estimated_input,
                max_output,
                result,
                start_wall,
                t0,
            )
            return result
        except Exception as exc:  # noqa: BLE001
            self._quota.reconcile(
                reservation_id,
                actual_input_tokens=estimated_input,
                actual_output_tokens=0,
                success=False,
                error_category=self._error_category(exc),
                actual_cost_usd=None,
                cost_status="unknown",
            )
            raise GatewayError(
                f"Generation failed: {exc}",
                error_category=self._error_category(exc),
                status_code=502,
            ) from exc

    async def _budget_exceeded_stream(
        self, request: GenerationRequest, decision: Any
    ) -> AsyncGenerator[str, None]:
        reason = getattr(decision, "reason", None) or "budget_exceeded"
        message = (
            f"Sherlock's inference budget has been reached ({reason}). "
            "Please try again later or reduce context size."
        )
        yield f"__error__:{json.dumps({'message': message, 'error_category': 'budget'})}__\n"

    async def _stream_with_reconcile(
        self,
        provider: LLMProvider,
        request: GenerationRequest,
        reservation_id: str,
        estimated_input: int,
        max_output: int,
        start_wall: float,
        t0: float,
    ) -> AsyncGenerator[str, None]:
        accumulated = ""
        ttft_ms: Optional[float] = None
        error_category: Optional[str] = None
        error_message: Optional[str] = None
        success = True
        provider_input: Optional[int] = None
        provider_output: Optional[int] = None
        confirmed_cost_usd: Optional[float] = None
        cost_status = "unknown"
        reconciled = False

        try:
            async for chunk in provider.generate_stream(request):
                if chunk.startswith("__ttft__:"):
                    raw_ttft = chunk[len("__ttft__:") :].strip().removesuffix("__")
                    ttft_ms = float(raw_ttft)
                    continue
                if chunk.startswith("__usage__:"):
                    raw_usage = chunk[len("__usage__:") :].strip().removesuffix("__")
                    usage_payload = json.loads(raw_usage)
                    provider_input = usage_payload.get("provider_input")
                    provider_output = usage_payload.get("provider_output")
                    confirmed_cost_usd = usage_payload.get("confirmed_cost_usd")
                    cost_status = usage_payload.get("cost_status", "unknown")
                    continue
                if chunk.startswith("__error__:"):
                    raw_err = chunk[len("__error__:") :].strip().removesuffix("__")
                    payload = json.loads(raw_err)
                    error_message = payload.get("message", "Stream error")
                    error_category = payload.get("error_category", "provider")
                    success = False
                    yield chunk
                    break
                accumulated += chunk
                yield chunk

            total_ms = (time.monotonic() - t0) * 1000
            actual_output = (
                provider_output
                if provider_output is not None
                else provider.estimate_tokens(accumulated)
            )

            result = GenerationResult(
                request_id=request.request_id,
                provider=provider.name,
                model=request.model or getattr(provider, "model", ""),
                text=accumulated,
                usage=TokenUsage(
                    estimated_input=estimated_input,
                    estimated_output=provider.estimate_tokens(accumulated),
                    provider_input=provider_input,
                    provider_output=provider_output,
                    confirmed_cost_usd=confirmed_cost_usd,
                    cost_status=cost_status,
                ),
                timing={"ttft_ms": ttft_ms, "total_latency_ms": total_ms},
                finish_reason="stop" if success else None,
                error=error_message,
                error_category=error_category,
            )

            self._reconcile_and_record(
                provider,
                request,
                reservation_id,
                estimated_input,
                max_output,
                result,
                start_wall,
                t0,
                streamed=True,
            )
            reconciled = True
        except Exception as exc:  # noqa: BLE001
            error_category = self._error_category(exc)
            total_ms = (time.monotonic() - t0) * 1000
            yield f"__error__:{json.dumps({'message': str(exc), 'error_category': error_category})}__\n"
            result = GenerationResult(
                request_id=request.request_id,
                provider=provider.name,
                model=request.model or getattr(provider, "model", ""),
                text=accumulated,
                usage=TokenUsage(
                    estimated_input=estimated_input,
                    estimated_output=provider.estimate_tokens(accumulated),
                    cost_status="unknown",
                ),
                timing={"ttft_ms": ttft_ms, "total_latency_ms": total_ms},
                error=str(exc),
                error_category=error_category,
            )
            self._reconcile_and_record(
                provider,
                request,
                reservation_id,
                estimated_input,
                max_output,
                result,
                start_wall,
                t0,
                streamed=True,
            )
            reconciled = True
        finally:
            # Ensure cancelled or interrupted streams always release reservations.
            if not reconciled and reservation_id:
                est_out = provider.estimate_tokens(accumulated) if accumulated else 0
                self._quota.reconcile(
                    reservation_id,
                    actual_input_tokens=estimated_input,
                    actual_output_tokens=est_out,
                    success=False,
                    error_category="cancelled",
                    actual_cost_usd=None,
                    cost_status="unknown",
                )

    def _reconcile_and_record(
        self,
        provider: LLMProvider,
        request: GenerationRequest,
        reservation_id: str,
        estimated_input: int,
        max_output: int,
        result: GenerationResult,
        start_wall: float,
        t0: float,
        streamed: bool = False,
    ) -> None:
        actual_input = (
            result.usage.provider_input
            if result.usage.provider_input is not None
            else estimated_input
        )
        actual_output = result.usage.output
        success = result.error is None

        self._quota.reconcile(
            reservation_id,
            actual_input_tokens=actual_input,
            actual_output_tokens=actual_output,
            success=success,
            error_category=result.error_category,
            actual_cost_usd=result.usage.confirmed_cost_usd,
            cost_status=result.usage.cost_status,
        )

        self._tracker.record(
            request_id=request.request_id,
            provider=provider.name,
            model=result.model or request.model or getattr(provider, "model", ""),
            operation=request.inference_operation,
            repo_id=request.repo_id,
            result=result,
            success=success,
            error_category=result.error_category,
            analysis_id=request.analysis_id,
        )

    def _budget_exceeded_result(
        self, request: GenerationRequest, decision: Any
    ) -> GenerationResult:
        reason = getattr(decision, "reason", None) or "budget_exceeded"
        return GenerationResult(
            request_id=request.request_id,
            provider="gateway",
            model=request.model or self.cfg.openrouter_model,
            text="",
            usage=TokenUsage(),
            timing={"ttft_ms": None, "total_latency_ms": 0.0},
            error=(
                f"Sherlock's inference budget has been reached ({reason}). "
                "Please try again later or reduce context size."
            ),
            error_category="budget",
        )

    def _error_category(self, exc: Exception) -> str:
        if isinstance(exc, OpenRouterRateLimitError):
            return "rate_limit"
        import httpx

        if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
            return "network"
        if isinstance(exc, httpx.TimeoutException):
            return "timeout"
        if isinstance(exc, httpx.HTTPStatusError):
            if exc.response.status_code == 429:
                return "rate_limit"
            return "provider"
        return "provider"

    def get_usage_summary(self) -> Dict[str, Any]:
        return self._tracker.get_summary()

    def get_recent_events(self, limit: int = 50) -> list[Dict[str, Any]]:
        return self._tracker.get_recent_events(limit)

    def get_provider_health(self) -> Dict[str, Any]:
        if "openrouter" not in self._providers:
            return {
                "openrouter": {
                    "provider": "openrouter",
                    "available": False,
                    "configured": False,
                    "model": self.cfg.openrouter_model,
                    "error": "OPENROUTER_API_KEY is not configured.",
                }
            }
        return {name: p.check_health() for name, p in self._providers.items()}

    def is_provider_available(self, name: str = "openrouter") -> bool:
        return name in self._providers

    def close(self) -> None:
        self._quota.close()
        for p in self._providers.values():
            try:
                p.close()
            except Exception:
                pass
