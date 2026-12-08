"""Read-only repository inspection tools backed by Sherlock's existing infrastructure."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.storage import IndexStore
from app.tools.code_search import CodeSearch
from app.tools.exceptions import ToolSecurityError, ToolValidationError
from app.tools.filesys import SafeFilesystem
from app.tools.registry import RegisteredTool, SherlockToolRegistry
from app.tools.repository_scanner import RepositoryIndex
from app.tools.schemas import (
    AstInfoInput,
    CallGraphLookupInput,
    CodeSearchInput,
    DependencyLookupInput,
    FileInspectionInput,
    SymbolLookupInput,
)
from config import SherlockConfig, config


def _validate_rel_path(fs: SafeFilesystem, rel_path: str) -> Path:
    """Strictly validate a repository-relative path against traversal and symlink escapes."""
    raw = (rel_path or "").strip()
    if not raw:
        raise ToolValidationError("file_path must not be empty.")
    p = Path(raw)
    if p.is_absolute():
        raise ToolSecurityError(f"Absolute paths are not permitted: '{rel_path}'")
    if ".." in p.parts:
        raise ToolSecurityError(f"Path traversal is not permitted: '{rel_path}'")
    try:
        return fs.resolve_path(p)
    except PermissionError as exc:
        raise ToolSecurityError(str(exc)) from exc


class RepositoryToolBackend:
    """Stateless, thread-safe adapter over SafeFilesystem, RepositoryIndex, CodeSearch, and IndexStore."""

    def __init__(
        self,
        *,
        repo_root: Path | str,
        fs: Optional[SafeFilesystem] = None,
        repo_index: Optional[RepositoryIndex] = None,
        code_search: Optional[CodeSearch] = None,
        sherlock_cfg: Optional[SherlockConfig] = None,
        default_repo_id: Optional[str] = None,
    ):
        self.cfg = sherlock_cfg or config
        self.repo_root = Path(repo_root).resolve()
        self.fs = fs or SafeFilesystem(self.repo_root, self.cfg)
        self.repo_index = repo_index
        self._code_search_engine = code_search or (
            CodeSearch(self.repo_index, self.fs) if self.repo_index is not None else None
        )
        self.default_repo_id = default_repo_id

    def _open_store(self) -> Optional[IndexStore]:
        if not self.cfg.index_db_path.exists():
            return None
        store = IndexStore(db_path=self.cfg.index_db_path, cfg=self.cfg)
        store.connect()
        return store

    def _resolve_repo_id(self, requested: Optional[str]) -> Optional[str]:
        return requested or self.default_repo_id

    # ------------------------------------------------------------------ #
    # A. Symbol Lookup
    # ------------------------------------------------------------------ #
    def symbol_lookup(self, params: SymbolLookupInput) -> Dict[str, Any]:
        repo_id = self._resolve_repo_id(params.repository_id)
        if params.file_path:
            _validate_rel_path(self.fs, params.file_path)

        symbols: List[Dict[str, Any]] = []
        q_lower = params.symbol_name.lower()

        # 1. Try SQLite IndexStore if indexed
        store = self._open_store() if repo_id else None
        if store is not None and repo_id:
            try:
                if store.get_repository(repo_id) is not None:
                    rows = store.search_definitions(repo_id, params.symbol_name, limit=params.limit)
                    for r in rows:
                        if params.symbol_type and r.get("kind") != params.symbol_type:
                            continue
                        if params.file_path and r.get("file_path") != params.file_path:
                            continue
                        symbols.append(
                            {
                                "name": r["name"],
                                "kind": r["kind"],
                                "file_path": r["file_path"],
                                "start_line": r["line"],
                                "end_line": r["line"],
                                "signature": r.get("signature"),
                                "retrieval_method": "sqlite_ast_index",
                            }
                        )
            finally:
                store.close()

        # 2. Fallback / supplement from in-memory RepositoryIndex (no re-parsing)
        if not symbols and self.repo_index is not None:
            for f in self.repo_index.files:
                if params.file_path and f.path != params.file_path:
                    continue
                if not f.ast_info:
                    continue
                for fn in f.ast_info.functions:
                    kind = "async_function" if fn.is_async else "function"
                    if params.symbol_type and kind != params.symbol_type:
                        continue
                    if q_lower in fn.name.lower():
                        symbols.append(
                            {
                                "name": fn.name,
                                "kind": kind,
                                "file_path": f.path,
                                "start_line": fn.start_line,
                                "end_line": fn.end_line,
                                "signature": f"{fn.name}({', '.join(fn.args)})",
                                "retrieval_method": "repository_scanner_ast",
                            }
                        )
                for cls in f.ast_info.classes:
                    if (not params.symbol_type or params.symbol_type == "class") and q_lower in cls.name.lower():
                        symbols.append(
                            {
                                "name": cls.name,
                                "kind": "class",
                                "file_path": f.path,
                                "start_line": cls.start_line,
                                "end_line": cls.end_line,
                                "signature": f"({', '.join(cls.bases)})" if cls.bases else None,
                                "retrieval_method": "repository_scanner_ast",
                            }
                        )
                    for m in cls.methods:
                        if params.symbol_type and params.symbol_type != "method":
                            continue
                        full_name = f"{cls.name}.{m.name}"
                        if q_lower in full_name.lower():
                            symbols.append(
                                {
                                    "name": full_name,
                                    "kind": "method",
                                    "file_path": f.path,
                                    "start_line": m.start_line,
                                    "end_line": m.end_line,
                                    "signature": f"{m.name}({', '.join(m.args)})",
                                    "retrieval_method": "repository_scanner_ast",
                                }
                            )
                if len(symbols) >= params.limit:
                    break

        return {"symbols": symbols[: params.limit]}

    # ------------------------------------------------------------------ #
    # B. Code Search
    # ------------------------------------------------------------------ #
    def code_search(self, params: CodeSearchInput) -> Dict[str, Any]:
        repo_id = self._resolve_repo_id(params.repository_id)
        if params.file_path:
            _validate_rel_path(self.fs, params.file_path)

        results: List[Dict[str, Any]] = []

        if params.search_mode in ("auto", "fts") and repo_id:
            store = self._open_store()
            if store is not None:
                try:
                    if store.get_repository(repo_id) is not None:
                        rows = store.search_chunks(repo_id, params.query, limit=params.limit)
                        for r in rows:
                            if params.file_path and r.get("file_path") != params.file_path:
                                continue
                            results.append(
                                {
                                    "file_path": r["file_path"],
                                    "start_line": r["start_line"],
                                    "end_line": r["end_line"],
                                    "snippet": r["content"],
                                    "retrieval_method": "sqlite_fts5",
                                    "score": r.get("rank"),
                                }
                            )
                finally:
                    store.close()

        if not results and self._code_search_engine is not None:
            matches = self._code_search_engine.search_pattern(params.query, max_results=params.limit)
            for m in matches:
                if params.file_path and m.file != params.file_path:
                    continue
                results.append(
                    {
                        "file_path": m.file,
                        "start_line": m.line_number,
                        "end_line": m.line_number,
                        "snippet": m.context,
                        "retrieval_method": "code_search_regex",
                        "score": None,
                    }
                )

        return {"results": results[: params.limit]}

    # ------------------------------------------------------------------ #
    # C. Dependency Lookup
    # ------------------------------------------------------------------ #
    def dependency_lookup(self, params: DependencyLookupInput) -> Dict[str, Any]:
        repo_id = self._resolve_repo_id(params.repository_id)
        if params.file_path:
            _validate_rel_path(self.fs, params.file_path)

        deps: List[Dict[str, Any]] = []
        mod_filter = (params.module_filter or "").lower()

        store = self._open_store() if repo_id else None
        if store is not None and repo_id:
            try:
                if store.get_repository(repo_id) is not None:
                    rows = store.get_imports_by_repo(repo_id)
                    for r in rows:
                        if params.file_path and r.get("file_path") != params.file_path:
                            continue
                        if mod_filter and mod_filter not in (r.get("module") or "").lower():
                            continue
                        deps.append(
                            {
                                "source": r.get("file_path"),
                                "target": r.get("module"),
                                "relationship_type": r.get("kind", "import"),
                                "line": r.get("line"),
                                "evidence": "sqlite_ast_imports",
                            }
                        )
            finally:
                store.close()

        if not deps and self.repo_index is not None:
            for f in self.repo_index.files:
                if params.file_path and f.path != params.file_path:
                    continue
                if not f.ast_info:
                    continue
                for mod in f.ast_info.imports:
                    if mod_filter and mod_filter not in mod.lower():
                        continue
                    deps.append(
                        {
                            "source": f.path,
                            "target": mod,
                            "relationship_type": "import",
                            "line": None,
                            "evidence": "repository_scanner_ast",
                        }
                    )
                for mod in f.ast_info.from_imports:
                    if mod_filter and mod_filter not in mod.lower():
                        continue
                    deps.append(
                        {
                            "source": f.path,
                            "target": mod,
                            "relationship_type": "from_import",
                            "line": None,
                            "evidence": "repository_scanner_ast",
                        }
                    )
                if len(deps) >= params.limit:
                    break

        return {"dependencies": deps[: params.limit]}

    # ------------------------------------------------------------------ #
    # D. Call Graph Lookup
    # ------------------------------------------------------------------ #
    def call_graph_lookup(self, params: CallGraphLookupInput) -> Dict[str, Any]:
        repo_id = self._resolve_repo_id(params.repository_id)
        edges: List[Dict[str, Any]] = []

        store = self._open_store() if repo_id else None
        if store is not None and repo_id:
            try:
                if store.get_repository(repo_id) is not None:
                    refs = store.get_symbol_references(repo_id, symbol_name=params.symbol_name)[: params.limit]
                    for r in refs:
                        edges.append(
                            {
                                "symbol": r.get("symbol_name"),
                                "kind": r.get("symbol_kind"),
                                "file_path": r.get("file_path"),
                                "line": r.get("line"),
                                "resolution_status": r.get("resolution_status"),
                                "evidence_type": r.get("evidence_type"),
                                "evidence_detail": r.get("evidence_detail"),
                                "depth": 1,
                            }
                        )
            finally:
                store.close()

        if not edges and self._code_search_engine is not None:
            matches = self._code_search_engine.find_symbol_usages(params.symbol_name)
            for m in matches[: params.limit]:
                edges.append(
                    {
                        "symbol": params.symbol_name,
                        "kind": "reference",
                        "file_path": m.file,
                        "line": m.line_number,
                        "resolution_status": "lexical_match",
                        "evidence_type": "regex_symbol_usage",
                        "evidence_detail": m.matched_text,
                        "depth": 1,
                    }
                )

        return {"edges": edges[: params.limit]}

    # ------------------------------------------------------------------ #
    # E. File Inspection
    # ------------------------------------------------------------------ #
    def file_inspection(self, params: FileInspectionInput) -> Dict[str, Any]:
        resolved = _validate_rel_path(self.fs, params.file_path)
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: '{params.file_path}'")
        if self.fs.is_secret_file(resolved):
            return {
                "file_path": params.file_path,
                "start_line": params.start_line,
                "end_line": params.start_line,
                "lines": ["[REDACTED: Sensitive or secret file excluded by security policy]"],
            }
        if self.fs.is_binary(resolved):
            return {
                "file_path": params.file_path,
                "start_line": params.start_line,
                "end_line": params.start_line,
                "lines": ["[BINARY FILE EXCLUDED]"],
            }

        end_line = params.end_line if params.end_line is not None else (params.start_line + 119)
        lines = self.fs.read_file_lines(resolved, start_line=params.start_line, end_line=end_line)
        numbered = [f"{idx}: {text}" for idx, text in enumerate(lines, start=params.start_line)]
        return {
            "file_path": params.file_path,
            "start_line": params.start_line,
            "end_line": params.start_line + max(0, len(lines) - 1),
            "lines": numbered,
        }

    # ------------------------------------------------------------------ #
    # F. AST Information
    # ------------------------------------------------------------------ #
    def ast_info(self, params: AstInfoInput) -> Dict[str, Any]:
        if params.file_path:
            _validate_rel_path(self.fs, params.file_path)

        files_out: List[Dict[str, Any]] = []
        if self.repo_index is not None:
            for f in self.repo_index.files:
                if params.file_path and f.path != params.file_path:
                    continue
                if not f.ast_info:
                    continue
                files_out.append(
                    {
                        "file_path": f.path,
                        "language": f.language,
                        "classes": [
                            {
                                "name": c.name,
                                "bases": c.bases,
                                "start_line": c.start_line,
                                "end_line": c.end_line,
                                "methods": [
                                    {
                                        "name": m.name,
                                        "args": m.args,
                                        "is_async": m.is_async,
                                        "start_line": m.start_line,
                                        "end_line": m.end_line,
                                    }
                                    for m in c.methods
                                ],
                            }
                            for c in f.ast_info.classes
                        ],
                        "functions": [
                            {
                                "name": fn.name,
                                "args": fn.args,
                                "is_async": fn.is_async,
                                "decorators": fn.decorators,
                                "start_line": fn.start_line,
                                "end_line": fn.end_line,
                            }
                            for fn in f.ast_info.functions
                        ],
                        "route_decorators": f.ast_info.route_decorators,
                    }
                )
                if len(files_out) >= params.limit:
                    break

        return {"files": files_out[: params.limit]}


def register_repository_tools(
    registry: SherlockToolRegistry,
    backend: RepositoryToolBackend,
) -> SherlockToolRegistry:
    """Register all 6 read-only repository inspection tools on the given registry."""
    tools = [
        RegisteredTool(
            name="symbol_lookup",
            description="Find indexed classes, functions, and methods with file paths and signatures.",
            input_schema=SymbolLookupInput,
            handler=backend.symbol_lookup,  # type: ignore[arg-type]
            read_only=True,
        ),
        RegisteredTool(
            name="code_search",
            description="Search repository source code using SQLite FTS5 or bounded regex search.",
            input_schema=CodeSearchInput,
            handler=backend.code_search,  # type: ignore[arg-type]
            read_only=True,
        ),
        RegisteredTool(
            name="dependency_lookup",
            description="Inspect import and module dependency relationships between files.",
            input_schema=DependencyLookupInput,
            handler=backend.dependency_lookup,  # type: ignore[arg-type]
            read_only=True,
        ),
        RegisteredTool(
            name="call_graph_lookup",
            description="Inspect function/method call sites and symbol references with provenance.",
            input_schema=CallGraphLookupInput,
            handler=backend.call_graph_lookup,  # type: ignore[arg-type]
            read_only=True,
        ),
        RegisteredTool(
            name="file_inspection",
            description="Safely read bounded line ranges from a repository-relative file path.",
            input_schema=FileInspectionInput,
            handler=backend.file_inspection,  # type: ignore[arg-type]
            read_only=True,
        ),
        RegisteredTool(
            name="ast_info",
            description="Retrieve structured AST classes, functions, methods, and route decorators.",
            input_schema=AstInfoInput,
            handler=backend.ast_info,  # type: ignore[arg-type]
            read_only=True,
        ),
    ]
    for t in tools:
        registry.register(t)
    return registry
