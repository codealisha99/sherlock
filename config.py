"""Sherlock Configuration Module

Central configuration for the model-free codebase intelligence engine,
static analysis parameters, index storage, and optional OpenRouter integration.

Sherlock operates deterministically without an LLM by default. OpenRouter is an
optional enhancement that is only invoked when enabled and configured with an
API key.
"""

from pathlib import Path
import os
from typing import List, Optional, Set
from pydantic import BaseModel, Field


def _optional_float_env(name: str) -> Optional[float]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    return float(raw)


class SherlockConfig(BaseModel):
    """Configuration settings for Sherlock."""

    # ------------------------------------------------------------------ #
    # OpenRouter LLM Gateway configuration (sole active LLM provider)
    # ------------------------------------------------------------------ #
    llm_enabled: bool = Field(
        default_factory=lambda: os.getenv("SHERLOCK_LLM_ENABLED", "false").strip().lower() == "true"
    )
    openrouter_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip()
    )
    openrouter_model: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "").strip()
    )
    openrouter_base_url: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    )
    openrouter_timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "60"))
    )
    openrouter_max_retries: int = Field(
        default_factory=lambda: int(os.getenv("OPENROUTER_MAX_RETRIES", "2"))
    )
    openrouter_site_url: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_SITE_URL", "").strip()
    )
    openrouter_app_name: str = Field(
        default_factory=lambda: os.getenv("OPENROUTER_APP_NAME", "Sherlock").strip()
    )

    # Authoritative application-level budget and spend protection (UTC-based).
    llm_max_monthly_spend_usd: Optional[float] = Field(
        default_factory=lambda: _optional_float_env("SHERLOCK_MAX_MONTHLY_SPEND")
    )
    llm_max_request_spend_usd: Optional[float] = Field(
        default_factory=lambda: _optional_float_env("SHERLOCK_MAX_REQUEST_SPEND")
    )
    llm_max_analysis_spend_usd: Optional[float] = Field(
        default_factory=lambda: _optional_float_env("SHERLOCK_MAX_ANALYSIS_SPEND")
    )
    max_agent_rounds: int = Field(
        default_factory=lambda: int(os.getenv("SHERLOCK_MAX_AGENT_ROUNDS", "3"))
    )
    tool_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("SHERLOCK_TOOL_TIMEOUT_SECONDS", "5.0"))
    )
    tool_max_output_bytes: int = Field(
        default_factory=lambda: int(os.getenv("SHERLOCK_TOOL_MAX_OUTPUT_BYTES", "32768"))
    )
    max_tool_calls_per_analysis: int = Field(
        default_factory=lambda: int(os.getenv("SHERLOCK_MAX_TOOL_CALLS_PER_ANALYSIS", "50"))
    )
    max_tool_calls_per_agent: int = Field(
        default_factory=lambda: int(os.getenv("SHERLOCK_MAX_TOOL_CALLS_PER_AGENT", "15"))
    )
    llm_daily_request_budget: int = Field(
        default_factory=lambda: int(os.getenv("LLM_DAILY_REQUEST_BUDGET", "100"))
    )
    llm_daily_token_budget: int = Field(
        default_factory=lambda: int(os.getenv("LLM_DAILY_TOKEN_BUDGET", "50000"))
    )
    llm_per_minute_request_limit: int = Field(
        default_factory=lambda: int(os.getenv("LLM_PER_MINUTE_REQUEST_LIMIT", "20"))
    )
    llm_per_minute_token_limit: int = Field(
        default_factory=lambda: int(os.getenv("LLM_PER_MINUTE_TOKEN_LIMIT", "10000"))
    )
    llm_max_concurrent_requests: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_CONCURRENT_REQUESTS", "2"))
    )
    llm_max_output_tokens: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1500"))
    )
    timeout_seconds: int = Field(
        default_factory=lambda: int(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "60"))
    )
    max_retries: int = Field(
        default_factory=lambda: int(os.getenv("OPENROUTER_MAX_RETRIES", "2"))
    )

    # Quota database path (SQLite, durable usage/reservation records).
    llm_quota_db_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "index" / "llm_quota.db"
    )

    # Repository run isolation for caching and request metadata.
    llm_repo_isolation: bool = Field(
        default_factory=lambda: os.getenv("LLM_REPO_ISOLATION", "true").lower() == "true"
    )

    # Repository content/index version for cache keying (set by indexer).
    llm_repo_content_version: Optional[str] = Field(default=None)

    # ------------------------------------------------------------------ #
    # Repository scanning limits & safety
    max_file_size_bytes: int = Field(default=150_000)  # 150 KB
    max_files_to_index: int = Field(default=2500)
    max_tokens_per_prompt: int = Field(default=14_000)

    # Conservative context-window budget (num_ctx) passed to Ollama only when
    # the optional LLM integration is explicitly invoked. Does not assume the
    # model tag's advertised context; keep this bounded to protect laptop
    # memory/VRAM during local inference.
    context_window: int = Field(
        default=16_384,
        description="Conservative context-window budget (num_ctx) passed to Ollama; does not assume the model tag's advertised context.",
    )

    # Embedding model configuration (separate from Ollama generation model).
    # Used for local semantic embedding generation via sentence-transformers.
    embedding_model_name: str = Field(
        default_factory=lambda: os.getenv("SHERLOCK_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        description="Sentence-Transformers model used for local code embeddings.",
    )
    embedding_dimension: int = Field(
        default_factory=lambda: int(os.getenv("SHERLOCK_EMBEDDING_DIM", "384")),
        description="Expected vector dimension for the configured embedding model.",
    )
    embedding_batch_size: int = Field(
        default_factory=lambda: int(os.getenv("SHERLOCK_EMBEDDING_BATCH_SIZE", "32")),
        description="Batch size for sentence-transformers encoding.",
    )
    embedding_device: str = Field(
        default_factory=lambda: os.getenv("SHERLOCK_EMBEDDING_DEVICE", "cpu"),
        description="Device for sentence-transformers inference (cpu, cuda, mps).",
    )
    vector_similarity_threshold: float = Field(
        default_factory=lambda: float(os.getenv("SHERLOCK_VECTOR_SIMILARITY_THRESHOLD", "0.25")),
        description="Minimum cosine similarity [0.0-1.0] required for vector search results.",
    )

    # Index storage
    index_db_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "index" / "sherlock.db"
    )
    checkpoint_db_path: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "index" / "sherlock_checkpoints.db"
    )

    # Ignored directories
    ignored_dirs: Set[str] = Field(
        default_factory=lambda: {
            ".git",
            ".venv",
            "venv",
            "env",
            "node_modules",
            "__pycache__",
            "build",
            "dist",
            ".idea",
            ".vscode",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".gemini",
            "target",
            "vendor",
            "bin",
            "obj",
        }
    )

    # Ignored / secret files
    ignored_patterns: List[str] = Field(
        default_factory=lambda: [
            ".DS_Store",
            "*.pyc",
            "*.pyo",
            "*.pyd",
            "*.lock",
            "package-lock.json",
            "yarn.lock",
            "pnpm-lock.yaml",
            ".env",
            ".env.*",
            "*.pem",
            "*.key",
            "*.crt",
            "*.cert",
            "id_rsa*",
            "id_ed25519*",
            "credentials.json",
            "secrets.json",
            "token.json",
        ]
    )

    # Binary file extensions to exclude from reading
    binary_extensions: Set[str] = Field(
        default_factory=lambda: {
            ".png", ".jpg", ".jpeg", ".gif", ".ico", ".bmp", ".tiff", ".webp",
            ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".7z", ".rar",
            ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a",
            ".woff", ".woff2", ".ttf", ".eot", ".otf",
            ".mp4", ".webm", ".avi", ".mov", ".mp3", ".wav", ".ogg",
            ".sqlite", ".sqlite3", ".db", ".parquet",
        }
    )

    # Paths
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent)
    workspace_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent / "workspace"
    )

    class Config:
        arbitrary_types_allowed = True


# Global default configuration instance
config = SherlockConfig()
