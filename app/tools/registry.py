"""Centralized, thread-safe, read-only tool registry for Sherlock."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Type

from pydantic import BaseModel, ValidationError

from app.tools.exceptions import (
    DuplicateToolError,
    ToolLimitExceededError,
    ToolNotFoundError,
    ToolRegistryError,
    ToolSecurityError,
    ToolTimeoutError,
    ToolValidationError,
)
from app.tools.schemas import ToolExecutionMetadata, ToolResult


@dataclass(frozen=True)
class RegisteredTool:
    """Immutable definition of a registered read-only tool."""

    name: str
    description: str
    input_schema: Type[BaseModel]
    handler: Callable[[BaseModel], Dict[str, Any]]
    read_only: bool = True
    timeout_seconds: float = 5.0
    max_output_bytes: int = 32_768


class ScopedToolView:
    """Controlled per-agent view restricting access to allowed tools only."""

    def __init__(
        self,
        registry: "SherlockToolRegistry",
        *,
        allowed_tools: Iterable[str],
        agent_name: str,
        analysis_id: Optional[str] = None,
        repository_id: Optional[str] = None,
    ):
        self._registry = registry
        self._allowed = frozenset(allowed_tools)
        self._agent_name = agent_name
        self._analysis_id = analysis_id
        self._repository_id = repository_id

    def discover(self) -> List[Dict[str, Any]]:
        return self._registry.discover(allowed_tools=self._allowed)

    def execute(self, tool_name: str, raw_input: Optional[Dict[str, Any]] = None) -> ToolResult:
        if tool_name not in self._allowed:
            now = datetime.now(timezone.utc).isoformat()
            return ToolResult(
                tool_name=tool_name,
                success=False,
                data={},
                error=f"Agent '{self._agent_name}' is not authorized to invoke tool '{tool_name}'.",
                metadata=ToolExecutionMetadata(
                    invocation_id=str(uuid.uuid4()),
                    analysis_id=self._analysis_id,
                    repository_id=self._repository_id,
                    agent_name=self._agent_name,
                    started_at=now,
                    execution_time_ms=0.0,
                    result_count=0,
                    truncated=False,
                    error_category="unauthorized_tool",
                ),
            )
        return self._registry.execute(
            tool_name,
            raw_input or {},
            analysis_id=self._analysis_id,
            repository_id=self._repository_id,
            agent_name=self._agent_name,
        )


class SherlockToolRegistry:
    """Centralized, read-only tool registry with validation, timeouts, and limits."""

    def __init__(
        self,
        *,
        max_calls_per_analysis: int = 50,
        max_calls_per_agent: int = 15,
        default_timeout_seconds: float = 5.0,
        default_max_output_bytes: int = 32_768,
    ):
        self._tools: Dict[str, RegisteredTool] = {}
        self._lock = threading.Lock()
        self.max_calls_per_analysis = max(1, int(max_calls_per_analysis))
        self.max_calls_per_agent = max(1, int(max_calls_per_agent))
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.default_max_output_bytes = int(default_max_output_bytes)
        self._analysis_counts: Dict[str, int] = {}
        self._agent_counts: Dict[str, int] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="sherlock-tool"
        )

    def register(self, tool: RegisteredTool) -> None:
        if not tool.read_only:
            raise ToolSecurityError(
                f"Tool '{tool.name}' cannot be registered because read_only=False."
            )
        with self._lock:
            if tool.name in self._tools:
                raise DuplicateToolError(f"Tool '{tool.name}' is already registered.")
            self._tools[tool.name] = tool

    def discover(self, allowed_tools: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        allowed_set = set(allowed_tools) if allowed_tools is not None else None
        with self._lock:
            tools = list(self._tools.values())
        return [
            {
                "name": t.name,
                "description": t.description,
                "read_only": t.read_only,
                "timeout_seconds": t.timeout_seconds,
                "max_output_bytes": t.max_output_bytes,
                "input_schema": t.input_schema.model_json_schema(),
            }
            for t in tools
            if allowed_set is None or t.name in allowed_set
        ]

    def get_schema(self, tool_name: str) -> Dict[str, Any]:
        with self._lock:
            tool = self._tools.get(tool_name)
        if tool is None:
            raise ToolNotFoundError(f"Unknown tool: '{tool_name}'")
        return tool.input_schema.model_json_schema()

    def scoped_for_agent(
        self,
        *,
        agent_name: str,
        allowed_tools: Iterable[str],
        analysis_id: Optional[str] = None,
        repository_id: Optional[str] = None,
    ) -> ScopedToolView:
        return ScopedToolView(
            self,
            allowed_tools=allowed_tools,
            agent_name=agent_name,
            analysis_id=analysis_id,
            repository_id=repository_id,
        )

    def execute(
        self,
        tool_name: str,
        raw_input: Optional[Dict[str, Any]] = None,
        *,
        analysis_id: Optional[str] = None,
        repository_id: Optional[str] = None,
        agent_name: Optional[str] = None,
    ) -> ToolResult:
        invocation_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.monotonic()

        def _err(message: str, category: str) -> ToolResult:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                data={},
                error=message,
                metadata=ToolExecutionMetadata(
                    invocation_id=invocation_id,
                    analysis_id=analysis_id,
                    repository_id=repository_id,
                    agent_name=agent_name,
                    started_at=started_at,
                    execution_time_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    result_count=0,
                    truncated=False,
                    error_category=category,
                ),
            )

        with self._lock:
            tool = self._tools.get(tool_name)
            if tool is None:
                return _err(f"Unknown tool: '{tool_name}'", "not_found")

            if not tool.read_only:
                return _err(f"Tool '{tool_name}' is not read-only.", "security_violation")

            if analysis_id:
                a_count = self._analysis_counts.get(analysis_id, 0)
                if a_count >= self.max_calls_per_analysis:
                    return _err(
                        f"Analysis tool call limit reached ({self.max_calls_per_analysis}).",
                        "limit_exceeded",
                    )
                if agent_name:
                    ag_key = f"{analysis_id}:{agent_name}"
                    ag_count = self._agent_counts.get(ag_key, 0)
                    if ag_count >= self.max_calls_per_agent:
                        return _err(
                            f"Agent '{agent_name}' tool call limit reached ({self.max_calls_per_agent}).",
                            "limit_exceeded",
                        )
                    self._agent_counts[ag_key] = ag_count + 1
                self._analysis_counts[analysis_id] = a_count + 1

        # Validate input schema
        try:
            validated_input = tool.input_schema.model_validate(raw_input or {})
        except ValidationError as exc:
            return _err(f"Invalid input for '{tool_name}': {exc.errors()[0].get('msg', 'validation error')}", "validation_error")

        # Execute with bounded timeout
        timeout = tool.timeout_seconds or self.default_timeout_seconds
        future = self._executor.submit(tool.handler, validated_input)
        try:
            raw_data = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            return _err(
                f"Tool '{tool_name}' exceeded timeout of {timeout:.1f}s.",
                "timeout",
            )
        except ToolRegistryError as exc:
            return _err(str(exc), exc.error_category)
        except PermissionError as exc:
            return _err(str(exc), "security_violation")
        except FileNotFoundError as exc:
            return _err(str(exc), "not_found")
        except Exception as exc:  # noqa: BLE001 - never leak raw tracebacks
            return _err(f"Tool execution failed: {type(exc).__name__}", "execution_error")

        # Enforce output size limit
        max_bytes = tool.max_output_bytes or self.default_max_output_bytes
        data, truncated = self._enforce_output_limit(raw_data, max_bytes)
        result_count = self._infer_result_count(data)

        return ToolResult(
            tool_name=tool_name,
            success=True,
            data=data,
            error=None,
            metadata=ToolExecutionMetadata(
                invocation_id=invocation_id,
                analysis_id=analysis_id,
                repository_id=repository_id,
                agent_name=agent_name,
                started_at=started_at,
                execution_time_ms=round((time.monotonic() - t0) * 1000.0, 2),
                result_count=result_count,
                truncated=truncated,
                error_category=None,
            ),
        )

    @staticmethod
    def _enforce_output_limit(data: Dict[str, Any], max_bytes: int) -> tuple[Dict[str, Any], bool]:
        serialized = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        if len(serialized) <= max_bytes:
            return data, False

        # Trim list fields or large text fields deterministically
        trimmed = dict(data)
        for key, val in list(trimmed.items()):
            if isinstance(val, list):
                while val and len(json.dumps(trimmed, ensure_ascii=False, default=str).encode("utf-8")) > max_bytes:
                    val.pop()
            elif isinstance(val, str) and len(val) > 512:
                trimmed[key] = val[: max(256, max_bytes // 2)] + "\n... [TRUNCATED]"
        return trimmed, True

    @staticmethod
    def _infer_result_count(data: Dict[str, Any]) -> int:
        for key in ("results", "symbols", "dependencies", "edges", "files", "items", "lines"):
            val = data.get(key)
            if isinstance(val, list):
                return len(val)
        return 1 if data else 0

    def close(self) -> None:
        self._executor.shutdown(wait=False)
