"""OpenRouter LLM provider implementation for the Sherlock LLM Gateway."""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, AsyncGenerator, Dict, Optional

import httpx

from app.llm.models import (
    GenerationRequest,
    GenerationResult,
    TokenUsage,
)

logger = logging.getLogger(__name__)

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenRouterRateLimitError(RuntimeError):
    """Raised when OpenRouter returns HTTP 429 rate-limit."""


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate (~0.75 words per token + punctuation)."""
    if not text:
        return 0
    words = text.split()
    return max(1, int(len(words) * 0.75) + text.count(".") + text.count(","))


def _now_ms() -> float:
    return time.monotonic() * 1000.0


def _scrub_secret(text: str, secret: str) -> str:
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED]")


class OpenRouterProvider:
    """OpenRouter chat-completions provider implementing LLMProvider.

    Never logs, prints, persists, or exposes API keys.
    """

    name = "openrouter"

    def __init__(
        self,
        api_key: str,
        model: str = "",
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_seconds: int = 60,
        max_retries: int = 2,
        site_url: str = "",
        app_name: str = "Sherlock",
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        if not api_key or not api_key.strip():
            raise ValueError("OpenRouter API key is required.")
        self._api_key = api_key.strip()
        self.model = (model or "").strip()
        self.base_url = (base_url or DEFAULT_OPENROUTER_BASE_URL).rstrip("/")
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.max_retries = max(0, int(max_retries))
        self.site_url = site_url.strip()
        self.app_name = (app_name or "Sherlock").strip()
        self._transport = transport
        self._async_transport = async_transport
        self._client: Optional[httpx.Client] = None

    def __repr__(self) -> str:
        return f"OpenRouterProvider(model={self.model!r}, base_url={self.base_url!r})"

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            kwargs: Dict[str, Any] = {"timeout": float(self.timeout_seconds)}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.Client(**kwargs)
        return self._client

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": self.app_name,
        }
        if self.site_url:
            headers["HTTP-Referer"] = self.site_url
        return headers

    def _endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _build_payload(self, request: GenerationRequest, *, stream: bool) -> Dict[str, Any]:
        model = (request.model or self.model).strip()
        if not model:
            raise ValueError("OpenRouter model is not configured.")
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": m.get("role", "user"), "content": m.get("content", "")}
                for m in request.messages
            ],
            "temperature": request.temperature if request.temperature is not None else 0.2,
            "stream": stream,
        }
        if request.max_output_tokens is not None:
            payload["max_tokens"] = int(request.max_output_tokens)
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    @staticmethod
    def _extract_usage(data: Dict[str, Any], prompt_text: str, output_text: str) -> TokenUsage:
        usage_raw = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage_raw, dict):
            return TokenUsage(
                estimated_input=_estimate_tokens(prompt_text),
                estimated_output=_estimate_tokens(output_text),
                cost_status="unknown",
            )

        p_in = usage_raw.get("prompt_tokens")
        p_out = usage_raw.get("completion_tokens")
        raw_cost = usage_raw.get("cost")
        confirmed_cost: Optional[float] = None
        cost_status = "unknown"
        if isinstance(raw_cost, (int, float)) and math.isfinite(float(raw_cost)):
            confirmed_cost = float(raw_cost)
            cost_status = "confirmed"

        return TokenUsage(
            estimated_input=_estimate_tokens(prompt_text),
            estimated_output=_estimate_tokens(output_text),
            provider_input=int(p_in) if isinstance(p_in, int) else None,
            provider_output=int(p_out) if isinstance(p_out, int) else None,
            confirmed_cost_usd=confirmed_cost,
            cost_status=cost_status,
        )

    @staticmethod
    def _error_category(exc: Exception) -> str:
        if isinstance(exc, OpenRouterRateLimitError):
            return "rate_limit"
        if isinstance(exc, httpx.TimeoutException):
            return "timeout"
        if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
            return "network"
        if isinstance(exc, httpx.HTTPStatusError):
            if exc.response.status_code == 429:
                return "rate_limit"
            if exc.response.status_code in (401, 403):
                return "auth"
            return "provider"
        return "provider"

    # ------------------------------------------------------------------ #
    # Provider interface
    # ------------------------------------------------------------------ #
    def generate(self, request: GenerationRequest) -> GenerationResult:
        t0 = _now_ms()
        max_retries = request.max_retries if request.max_retries is not None else self.max_retries
        retries = 0
        last_exc: Optional[Exception] = None
        prompt_text = request.to_prompt()

        try:
            payload = self._build_payload(request, stream=False)
        except Exception as exc:  # noqa: BLE001
            return GenerationResult(
                request_id=request.request_id,
                provider=self.name,
                model=request.model or self.model,
                text="",
                usage=TokenUsage(),
                timing={"ttft_ms": None, "total_latency_ms": _now_ms() - t0},
                error=_scrub_secret(str(exc), self._api_key),
                error_category="provider",
                retries=0,
            )

        client = self._get_client()
        for attempt in range(max_retries + 1):
            try:
                resp = client.post(
                    self._endpoint(),
                    headers=self._headers(),
                    json=payload,
                )
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    retries += 1
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                if resp.status_code == 429:
                    raise OpenRouterRateLimitError("OpenRouter rate limit exceeded (HTTP 429).")
                resp.raise_for_status()

                data = resp.json()
                choices = data.get("choices") or []
                text = ""
                finish_reason = None
                if choices:
                    msg = choices[0].get("message") or {}
                    text = msg.get("content") or ""
                    finish_reason = choices[0].get("finish_reason")

                total_ms = _now_ms() - t0
                usage = self._extract_usage(data, prompt_text, text)
                return GenerationResult(
                    request_id=request.request_id,
                    provider=self.name,
                    model=data.get("model") or payload["model"],
                    text=text,
                    usage=usage,
                    timing={"ttft_ms": total_ms, "total_latency_ms": total_ms},
                    finish_reason=finish_reason,
                    retries=retries,
                )
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    retries += 1
                    time.sleep(min(2.0, 0.25 * (2**attempt)))
                    continue
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                break

        total_ms = _now_ms() - t0
        err_msg = _scrub_secret(str(last_exc or "Unknown OpenRouter error"), self._api_key)
        return GenerationResult(
            request_id=request.request_id,
            provider=self.name,
            model=payload["model"],
            text="",
            usage=TokenUsage(estimated_input=_estimate_tokens(prompt_text), cost_status="unknown"),
            timing={"ttft_ms": None, "total_latency_ms": total_ms},
            error=err_msg,
            error_category=self._error_category(last_exc) if last_exc else "provider",
            retries=retries,
        )

    async def generate_stream(self, request: GenerationRequest) -> AsyncGenerator[str, None]:
        t0 = _now_ms()
        ttft_emitted = False
        accumulated = ""
        prompt_text = request.to_prompt()

        try:
            payload = self._build_payload(request, stream=True)
        except Exception as exc:  # noqa: BLE001
            yield f"__error__:{json.dumps({'message': _scrub_secret(str(exc), self._api_key), 'error_category': 'provider'})}__\n"
            return

        client_kwargs: Dict[str, Any] = {"timeout": float(self.timeout_seconds)}
        if self._async_transport is not None:
            client_kwargs["transport"] = self._async_transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                async with client.stream(
                    "POST",
                    self._endpoint(),
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code == 429:
                        yield f"__error__:{json.dumps({'message': 'OpenRouter rate limit exceeded (HTTP 429).', 'error_category': 'rate_limit'})}__\n"
                        return
                    resp.raise_for_status()

                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[len("data:") :].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if "error" in event:
                            err_obj = event["error"]
                            msg = err_obj.get("message", "OpenRouter stream error") if isinstance(err_obj, dict) else str(err_obj)
                            yield f"__error__:{json.dumps({'message': _scrub_secret(msg, self._api_key), 'error_category': 'provider'})}__\n"
                            return

                        choices = event.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content") or ""
                            if content:
                                if not ttft_emitted:
                                    ttft_ms = _now_ms() - t0
                                    ttft_emitted = True
                                    yield f"__ttft__:{ttft_ms:.2f}__\n"
                                accumulated += content
                                yield content

                        if isinstance(event.get("usage"), dict):
                            usage = self._extract_usage(event, prompt_text, accumulated)
                            yield f"__usage__:{json.dumps({'provider_input': usage.provider_input, 'provider_output': usage.provider_output, 'confirmed_cost_usd': usage.confirmed_cost_usd, 'cost_status': usage.cost_status})}__\n"
        except Exception as exc:  # noqa: BLE001
            err_msg = _scrub_secret(str(exc), self._api_key)
            yield f"__error__:{json.dumps({'message': err_msg, 'error_category': self._error_category(exc)})}__\n"

    def check_health(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "model": self.model,
            "available": bool(self._api_key and self.model),
            "configured": bool(self._api_key),
            "base_url": self.base_url,
        }

    def estimate_tokens(self, text: str) -> int:
        return _estimate_tokens(text)

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
