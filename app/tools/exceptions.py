"""Exceptions for Sherlock's centralized read-only tool registry."""

from __future__ import annotations


class ToolRegistryError(Exception):
    """Base exception for tool registry failures."""

    error_category: str = "tool_error"


class DuplicateToolError(ToolRegistryError):
    """Raised when registering a tool name that already exists."""

    error_category = "registration_error"


class ToolNotFoundError(ToolRegistryError):
    """Raised when a requested tool is not registered or not permitted."""

    error_category = "not_found"


class ToolValidationError(ToolRegistryError):
    """Raised when tool input arguments fail schema or boundary validation."""

    error_category = "validation_error"


class ToolSecurityError(ToolRegistryError):
    """Raised when a tool call violates read-only or path-containment rules."""

    error_category = "security_violation"


class ToolTimeoutError(ToolRegistryError):
    """Raised when tool execution exceeds its configured timeout."""

    error_category = "timeout"


class ToolLimitExceededError(ToolRegistryError):
    """Raised when per-agent or per-analysis tool invocation limits are reached."""

    error_category = "limit_exceeded"
