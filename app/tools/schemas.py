"""Pydantic input/output schemas for Sherlock's centralized tool registry."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ToolExecutionMetadata(BaseModel):
    """Traceable execution metadata attached to every tool result."""

    invocation_id: str
    analysis_id: Optional[str] = None
    repository_id: Optional[str] = None
    agent_name: Optional[str] = None
    started_at: str
    execution_time_ms: float = 0.0
    result_count: int = 0
    truncated: bool = False
    error_category: Optional[str] = None


class ToolResult(BaseModel):
    """Standardized normalized result returned by SherlockToolRegistry."""

    tool_name: str
    success: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    metadata: ToolExecutionMetadata


# --------------------------------------------------------------------------- #
# Input Schemas for the 6 Repository Inspection Capabilities
# --------------------------------------------------------------------------- #


class SymbolLookupInput(BaseModel):
    repository_id: Optional[str] = Field(default=None, max_length=128)
    symbol_name: str = Field(min_length=1, max_length=200)
    symbol_type: Optional[Literal["function", "async_function", "class", "method"]] = None
    file_path: Optional[str] = Field(default=None, max_length=500)
    limit: int = Field(default=20, ge=1, le=50)


class CodeSearchInput(BaseModel):
    repository_id: Optional[str] = Field(default=None, max_length=128)
    query: str = Field(min_length=1, max_length=300)
    search_mode: Literal["auto", "fts", "regex"] = "auto"
    file_path: Optional[str] = Field(default=None, max_length=500)
    limit: int = Field(default=20, ge=1, le=50)


class DependencyLookupInput(BaseModel):
    repository_id: Optional[str] = Field(default=None, max_length=128)
    file_path: Optional[str] = Field(default=None, max_length=500)
    module_filter: Optional[str] = Field(default=None, max_length=200)
    limit: int = Field(default=50, ge=1, le=100)


class CallGraphLookupInput(BaseModel):
    repository_id: Optional[str] = Field(default=None, max_length=128)
    symbol_name: str = Field(min_length=1, max_length=200)
    direction: Literal["both", "callers", "callees"] = "both"
    depth: int = Field(default=1, ge=1, le=3)
    limit: int = Field(default=30, ge=1, le=60)


class FileInspectionInput(BaseModel):
    repository_id: Optional[str] = Field(default=None, max_length=128)
    file_path: str = Field(min_length=1, max_length=500)
    start_line: int = Field(default=1, ge=1, le=100_000)
    end_line: Optional[int] = Field(default=None, ge=1, le=100_000)

    @field_validator("end_line")
    @classmethod
    def _validate_line_range(cls, v: Optional[int], info: Any) -> Optional[int]:
        if v is not None:
            start = info.data.get("start_line", 1)
            if v < start:
                raise ValueError("end_line must be >= start_line")
            if v - start + 1 > 250:
                raise ValueError("Line range cannot exceed 250 lines per inspection")
        return v


class AstInfoInput(BaseModel):
    repository_id: Optional[str] = Field(default=None, max_length=128)
    file_path: Optional[str] = Field(default=None, max_length=500)
    limit: int = Field(default=50, ge=1, le=100)
