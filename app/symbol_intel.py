"""Canonical symbol identity, import-alias, and code relationship intelligence (RAG-1B)."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.storage import IndexStore

logger = logging.getLogger(__name__)

_BUILTIN_OR_TYPING = frozenset({
    "str", "int", "float", "bool", "bytes", "list", "dict", "set", "tuple",
    "None", "Any", "Optional", "Union", "List", "Dict", "Set", "Tuple",
    "Callable", "Sequence", "Mapping", "Iterable", "Iterator", "Type",
    "object", "Exception", "BaseException", "ValueError", "TypeError",
    "RuntimeError", "KeyError", "AttributeError", "IndexError",
})

_DYNAMIC_CALL_NAMES = frozenset({"getattr", "setattr", "delattr", "eval", "exec", "__import__"})


def module_name_for_path(rel_path: str) -> str:
    """Convert a repository-relative file path to a dotted Python module name."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else "__init__"


def compute_symbol_id(
    repo_id: str,
    qualified_name: str,
    kind: str,
    occurrence_index: int = 0,
) -> str:
    """Compute a deterministic canonical symbol ID independent of SQLite rowids or line numbers."""
    payload = f"{repo_id}|{qualified_name}|{kind}|{occurrence_index}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class ExtractedSymbol:
    symbol_id: str
    repo_id: str
    file_id: str
    name: str
    qualified_name: str
    kind: str
    parent_symbol_id: Optional[str]
    owning_module: str
    file_path: str
    start_line: int
    end_line: int
    col_offset: int
    signature: str = ""
    decorators: str = "[]"
    language: str = "python"
    provenance: str = "python_ast"


@dataclass
class ExtractedImport:
    repo_id: str
    file_id: str
    module: str
    line: int
    kind: str
    imported_name: Optional[str]
    alias: Optional[str]
    is_relative: int
    relative_level: int
    enclosing_symbol_id: str


@dataclass
class ExtractedRelationship:
    repo_id: str
    source_file_id: str
    source_symbol_id: str
    target_symbol_id: Optional[str]
    target_name: str
    relationship_type: str
    source_file: str
    line: int
    col_offset: int = 0
    resolution_status: str = "unresolved"
    extraction_method: str = "python_ast"
    confidence: float = 1.0
    is_direct: int = 1


@dataclass
class FileIntelligence:
    symbols: List[ExtractedSymbol] = field(default_factory=list)
    imports: List[ExtractedImport] = field(default_factory=list)
    relationships: List[ExtractedRelationship] = field(default_factory=list)


def _format_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_parts: List[str] = []
    pos_args = list(node.args.posonlyargs) + list(node.args.args)
    defaults_offset = len(pos_args) - len(node.args.defaults)
    for idx, arg in enumerate(pos_args):
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        default_idx = idx - defaults_offset
        if default_idx >= 0 and default_idx < len(node.args.defaults):
            part += f" = {ast.unparse(node.args.defaults[default_idx])}"
        args_parts.append(part)
    if node.args.vararg is not None:
        v = f"*{node.args.vararg.arg}"
        if node.args.vararg.annotation is not None:
            v += f": {ast.unparse(node.args.vararg.annotation)}"
        args_parts.append(v)
    elif node.args.kwonlyargs:
        args_parts.append("*")
    for kw_arg, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
        part = kw_arg.arg
        if kw_arg.annotation is not None:
            part += f": {ast.unparse(kw_arg.annotation)}"
        if kw_def is not None:
            part += f" = {ast.unparse(kw_def)}"
        args_parts.append(part)
    if node.args.kwarg is not None:
        k = f"**{node.args.kwarg.arg}"
        if node.args.kwarg.annotation is not None:
            k += f": {ast.unparse(node.args.kwarg.annotation)}"
        args_parts.append(k)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({', '.join(args_parts)}){ret}"


def _format_class_signature(node: ast.ClassDef) -> str:
    if not node.bases:
        return f"class {node.name}"
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    return f"class {node.name}({bases})"


def _extract_type_name(ann: Optional[ast.expr]) -> Optional[str]:
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return ann.id if ann.id not in _BUILTIN_OR_TYPING else None
    if isinstance(ann, ast.Attribute):
        return ast.unparse(ann)
    if isinstance(ann, ast.Subscript):
        # e.g. Optional[PaymentGateway] -> PaymentGateway
        base = _extract_type_name(ann.value)
        if base is None:
            return _extract_type_name(ann.slice)
        return base
    return None


class _PythonIntelligenceVisitor(ast.NodeVisitor):
    """Walks a Python AST preserving lexical scope ownership for symbols and relationships."""

    def __init__(self, repo_id: str, file_id: str, rel_path: str, total_lines: int) -> None:
        self.repo_id = repo_id
        self.file_id = file_id
        self.rel_path = rel_path
        self.owning_module = module_name_for_path(rel_path)
        self.intel = FileIntelligence()
        self._occ_counts: Dict[Tuple[str, str], int] = {}

        mod_id = self._next_symbol_id(self.owning_module, "module")
        mod_sym = ExtractedSymbol(
            symbol_id=mod_id,
            repo_id=repo_id,
            file_id=file_id,
            name=self.owning_module.split(".")[-1],
            qualified_name=self.owning_module,
            kind="module",
            parent_symbol_id=None,
            owning_module=self.owning_module,
            file_path=rel_path,
            start_line=1,
            end_line=max(1, total_lines),
            col_offset=0,
            signature=f"module {self.owning_module}",
        )
        self.intel.symbols.append(mod_sym)
        self._scope_stack: List[ExtractedSymbol] = [mod_sym]
        self._class_stack: List[ExtractedSymbol] = []
        self._var_types_stack: List[Dict[str, str]] = [{}]
        self._class_attr_types_stack: List[Dict[str, str]] = []

    def _next_symbol_id(self, qualified_name: str, kind: str) -> str:
        key = (qualified_name, kind)
        idx = self._occ_counts.get(key, 0)
        self._occ_counts[key] = idx + 1
        return compute_symbol_id(self.repo_id, qualified_name, kind, idx)

    @property
    def current_scope(self) -> ExtractedSymbol:
        return self._scope_stack[-1]

    @property
    def current_class(self) -> Optional[ExtractedSymbol]:
        return self._class_stack[-1] if self._class_stack else None

    def _add_rel(
        self,
        source_symbol_id: str,
        target_name: str,
        relationship_type: str,
        line: int,
        col_offset: int = 0,
        target_symbol_id: Optional[str] = None,
        resolution_status: str = "unresolved",
        extraction_method: str = "python_ast",
        confidence: float = 1.0,
        is_direct: int = 1,
    ) -> None:
        self.intel.relationships.append(
            ExtractedRelationship(
                repo_id=self.repo_id,
                source_file_id=self.file_id,
                source_symbol_id=source_symbol_id,
                target_symbol_id=target_symbol_id,
                target_name=target_name,
                relationship_type=relationship_type,
                source_file=self.rel_path,
                line=line,
                col_offset=col_offset,
                resolution_status=resolution_status,
                extraction_method=extraction_method,
                confidence=confidence,
                is_direct=is_direct,
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent = self.current_scope
        qname = f"{parent.qualified_name}.{node.name}"
        sym_id = self._next_symbol_id(qname, "class")
        decorators = json.dumps([ast.unparse(d) for d in node.decorator_list])
        sym = ExtractedSymbol(
            symbol_id=sym_id,
            repo_id=self.repo_id,
            file_id=self.file_id,
            name=node.name,
            qualified_name=qname,
            kind="class",
            parent_symbol_id=parent.symbol_id,
            owning_module=self.owning_module,
            file_path=self.rel_path,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
            col_offset=node.col_offset,
            signature=_format_class_signature(node),
            decorators=decorators,
        )
        self.intel.symbols.append(sym)
        rel_type = "DEFINES" if parent.kind == "module" else "CONTAINS"
        self._add_rel(
            source_symbol_id=parent.symbol_id,
            target_symbol_id=sym_id,
            target_name=qname,
            relationship_type=rel_type,
            line=node.lineno,
            col_offset=node.col_offset,
            resolution_status="resolved",
        )
        for base in node.bases:
            base_name = ast.unparse(base)
            self._add_rel(
                source_symbol_id=sym_id,
                target_name=base_name,
                relationship_type="INHERITS",
                line=base.lineno,
                col_offset=base.col_offset,
            )

        self._scope_stack.append(sym)
        self._class_stack.append(sym)
        self._var_types_stack.append({})
        self._class_attr_types_stack.append({})
        for stmt in node.body:
            self.visit(stmt)
        self._class_attr_types_stack.pop()
        self._var_types_stack.pop()
        self._class_stack.pop()
        self._scope_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent = self.current_scope
        is_method = parent.kind == "class"
        if isinstance(node, ast.AsyncFunctionDef):
            kind = "async_method" if is_method else "async_function"
        else:
            kind = "method" if is_method else "function"
        qname = f"{parent.qualified_name}.{node.name}"
        sym_id = self._next_symbol_id(qname, kind)
        decorators = json.dumps([ast.unparse(d) for d in node.decorator_list])
        sym = ExtractedSymbol(
            symbol_id=sym_id,
            repo_id=self.repo_id,
            file_id=self.file_id,
            name=node.name,
            qualified_name=qname,
            kind=kind,
            parent_symbol_id=parent.symbol_id,
            owning_module=self.owning_module,
            file_path=self.rel_path,
            start_line=node.lineno,
            end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
            col_offset=node.col_offset,
            signature=_format_function_signature(node),
            decorators=decorators,
        )
        self.intel.symbols.append(sym)
        rel_type = "DEFINES" if parent.kind == "module" else "CONTAINS"
        self._add_rel(
            source_symbol_id=parent.symbol_id,
            target_symbol_id=sym_id,
            target_name=qname,
            relationship_type=rel_type,
            line=node.lineno,
            col_offset=node.col_offset,
            resolution_status="resolved",
        )

        local_types: Dict[str, str] = {}
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        for arg in all_args:
            tname = _extract_type_name(arg.annotation)
            if tname:
                local_types[arg.arg] = tname
                self._add_rel(
                    source_symbol_id=sym_id,
                    target_name=tname,
                    relationship_type="DEPENDS_ON",
                    line=arg.lineno,
                    col_offset=arg.col_offset,
                    extraction_method="type_annotation_di",
                    confidence=0.8,
                    is_direct=0,
                )

        self._scope_stack.append(sym)
        self._var_types_stack.append(local_types)
        for stmt in node.body:
            self.visit(stmt)
        self._var_types_stack.pop()
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Import(self, node: ast.Import) -> None:
        scope_id = self.current_scope.symbol_id
        for alias in node.names:
            self.intel.imports.append(
                ExtractedImport(
                    repo_id=self.repo_id,
                    file_id=self.file_id,
                    module=alias.name,
                    line=node.lineno,
                    kind="import",
                    imported_name=None,
                    alias=alias.asname,
                    is_relative=0,
                    relative_level=0,
                    enclosing_symbol_id=scope_id,
                )
            )
            self._add_rel(
                source_symbol_id=scope_id,
                target_name=alias.name,
                relationship_type="IMPORTS",
                line=node.lineno,
                col_offset=node.col_offset,
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        scope_id = self.current_scope.symbol_id
        mod = node.module or ""
        level = node.level or 0
        is_rel = 1 if level > 0 else 0
        for alias in node.names:
            self.intel.imports.append(
                ExtractedImport(
                    repo_id=self.repo_id,
                    file_id=self.file_id,
                    module=mod,
                    line=node.lineno,
                    kind="import_from",
                    imported_name=alias.name,
                    alias=alias.asname,
                    is_relative=is_rel,
                    relative_level=level,
                    enclosing_symbol_id=scope_id,
                )
            )
            target = f"{'.' * level}{mod}.{alias.name}" if mod else f"{'.' * level}{alias.name}"
            self._add_rel(
                source_symbol_id=scope_id,
                target_name=target,
                relationship_type="IMPORTS",
                line=node.lineno,
                col_offset=node.col_offset,
            )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        tname = _extract_type_name(node.annotation)
        if tname and isinstance(node.target, ast.Name):
            self._var_types_stack[-1][node.target.id] = tname
            self._add_rel(
                source_symbol_id=self.current_scope.symbol_id,
                target_name=tname,
                relationship_type="DEPENDS_ON",
                line=node.lineno,
                col_offset=node.col_offset,
                extraction_method="type_annotation_di",
                confidence=0.8,
                is_direct=0,
            )
        elif tname and isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name):
            if node.target.value.id == "self":
                self._var_types_stack[-1][f"self.{node.target.attr}"] = tname
                if self._class_attr_types_stack:
                    self._class_attr_types_stack[-1][f"self.{node.target.attr}"] = tname
                self._add_rel(
                    source_symbol_id=self.current_scope.symbol_id,
                    target_name=tname,
                    relationship_type="DEPENDS_ON",
                    line=node.lineno,
                    col_offset=node.col_offset,
                    extraction_method="type_annotation_di",
                    confidence=0.8,
                    is_direct=0,
                )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        # Track simple `self.repo = repo` or `svc = PaymentService(...)`
        if isinstance(node.value, ast.Name):
            rhs_type = self._lookup_var_type(node.value.id)
            if rhs_type:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                        self._var_types_stack[-1][f"self.{tgt.attr}"] = rhs_type
                        if self._class_attr_types_stack:
                            self._class_attr_types_stack[-1][f"self.{tgt.attr}"] = rhs_type
                        if self.current_class is not None:
                            self._add_rel(
                                source_symbol_id=self.current_class.symbol_id,
                                target_name=rhs_type,
                                relationship_type="DEPENDS_ON",
                                line=node.lineno,
                                col_offset=node.col_offset,
                                extraction_method="constructor_di",
                                confidence=0.85,
                                is_direct=0,
                            )
                    elif isinstance(tgt, ast.Name):
                        self._var_types_stack[-1][tgt.id] = rhs_type
        elif isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            ctor_name = node.value.func.id
            if ctor_name and ctor_name[0].isupper():
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        self._var_types_stack[-1][tgt.id] = ctor_name
        self.generic_visit(node)

    def _lookup_var_type(self, name: str) -> Optional[str]:
        for mapping in reversed(self._var_types_stack):
            if name in mapping:
                return mapping[name]
        for mapping in reversed(self._class_attr_types_stack):
            if name in mapping:
                return mapping[name]
        return None

    def visit_Call(self, node: ast.Call) -> None:
        scope_id = self.current_scope.symbol_id
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in _DYNAMIC_CALL_NAMES:
                self._add_rel(
                    source_symbol_id=scope_id,
                    target_name=f"<dynamic:{func.id}>",
                    relationship_type="CALLS",
                    line=node.lineno,
                    col_offset=node.col_offset,
                    resolution_status="dynamic",
                    extraction_method="dynamic_dispatch",
                    confidence=0.0,
                    is_direct=0,
                )
            else:
                self._add_rel(
                    source_symbol_id=scope_id,
                    target_name=func.id,
                    relationship_type="CALLS",
                    line=node.lineno,
                    col_offset=node.col_offset,
                )
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id in ("self", "cls"):
                cls_sym = self.current_class
                tgt_name = f"{cls_sym.name}.{func.attr}" if cls_sym else f"{func.value.id}.{func.attr}"
                self._add_rel(
                    source_symbol_id=scope_id,
                    target_name=tgt_name,
                    relationship_type="CALLS",
                    line=node.lineno,
                    col_offset=node.col_offset,
                )
            else:
                obj_str = ast.unparse(func.value)
                var_type = self._lookup_var_type(obj_str)
                tgt_name = f"{var_type}.{func.attr}" if var_type else f"{obj_str}.{func.attr}"
                self._add_rel(
                    source_symbol_id=scope_id,
                    target_name=tgt_name,
                    relationship_type="CALLS",
                    line=node.lineno,
                    col_offset=node.col_offset,
                )
        else:
            # Subscript or computed callable: handlers[key](...)
            self._add_rel(
                source_symbol_id=scope_id,
                target_name="<dynamic:computed_call>",
                relationship_type="CALLS",
                line=node.lineno,
                col_offset=node.col_offset,
                resolution_status="dynamic",
                extraction_method="dynamic_dispatch",
                confidence=0.0,
                is_direct=0,
            )
        self.generic_visit(node)


def extract_file_intelligence(
    content: str,
    rel_path: str,
    repo_id: str,
    file_id: str,
) -> FileIntelligence:
    """Extract canonical symbols, rich imports, and code relationships for a Python file."""
    if not rel_path.endswith(".py"):
        return FileIntelligence()
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        return FileIntelligence()
    total_lines = len(content.splitlines()) or 1
    visitor = _PythonIntelligenceVisitor(repo_id, file_id, rel_path, total_lines)
    visitor.visit(tree)
    return visitor.intel


def _resolve_relative_module(
    source_rel_path: str,
    module: str,
    relative_level: int,
) -> str:
    """Resolve a relative import module path against the importing file's package."""
    norm = source_rel_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    # Package parts of the importing file
    if parts and parts[-1] == "__init__.py":
        pkg_parts = parts[:-1]
    else:
        pkg_parts = parts[:-1]
    up = max(0, relative_level - 1)
    if up > len(pkg_parts):
        base_parts: List[str] = []
    else:
        base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    if module:
        return ".".join([*base_parts, *module.split(".")])
    return ".".join(base_parts)


def resolve_repository_relationships(
    store: IndexStore,
    repo_id: str,
) -> Dict[str, int]:
    """Pass 2: resolve imports and cross-file/inherited relationships deterministically."""
    files = store.get_files_by_repo(repo_id)
    file_by_id: Dict[str, Dict[str, Any]] = {f["id"]: f for f in files}
    module_to_file_id: Dict[str, str] = {}
    for f in files:
        if f["path"].endswith(".py"):
            module_to_file_id[module_name_for_path(f["path"])] = f["id"]

    symbols = store.get_symbols_by_repo(repo_id)
    sym_by_id: Dict[str, Dict[str, Any]] = {s["symbol_id"]: s for s in symbols}
    sym_by_qname: Dict[str, List[Dict[str, Any]]] = {}
    sym_by_file: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sym_by_name_in_file: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for s in symbols:
        sym_by_qname.setdefault(s["qualified_name"], []).append(s)
        sym_by_file.setdefault(s["file_id"], {})[s["qualified_name"]] = s
        sym_by_name_in_file.setdefault(s["file_id"], {}).setdefault(s["name"], []).append(s)

    # 1. Resolve imports and build per-file alias maps: local_alias -> (resolved_module, imported_name)
    imports = store.get_imports_by_repo(repo_id)
    file_alias_map: Dict[str, Dict[str, Tuple[str, Optional[str]]]] = {}
    imports_resolved = 0
    for imp in imports:
        fid = imp["file_id"]
        src_file = file_by_id.get(fid)
        src_path = src_file["path"] if src_file else ""
        is_rel = bool(imp.get("is_relative", 0))
        rel_level = int(imp.get("relative_level", 0) or 0)
        raw_mod = imp["module"] or ""
        imp_name = imp.get("imported_name")
        alias = imp.get("alias")
        effective_mod = (
            _resolve_relative_module(src_path, raw_mod, rel_level) if is_rel else raw_mod
        )

        resolved_fid = module_to_file_id.get(effective_mod)
        if resolved_fid is None and imp_name:
            # e.g. `from pkg import submod`
            candidate_mod = f"{effective_mod}.{imp_name}" if effective_mod else imp_name
            resolved_fid = module_to_file_id.get(candidate_mod)
            if resolved_fid is not None:
                effective_mod = candidate_mod
                imp_name = None

        status = "resolved" if resolved_fid else "unresolved"
        if resolved_fid:
            imports_resolved += 1
        store.update_import_resolution(imp["id"], resolved_fid, status)

        local_name = alias or imp_name or (effective_mod.split(".")[0] if effective_mod else "")
        if local_name:
            file_alias_map.setdefault(fid, {})[local_name] = (effective_mod, imp_name)

    # 2. Resolve INHERITS first so method inheritance lookups can use base classes
    rels = store.get_relationships_by_repo(repo_id)
    rels_resolved = 0

    def _resolve_target(
        source_file_id: str,
        source_symbol_id: str,
        target_name: str,
        rel_type: str,
    ) -> Tuple[Optional[str], str, float, str]:
        if target_name.startswith("<dynamic:"):
            return None, "dynamic", 0.0, "dynamic_dispatch"

        # Same-file qualified_name match
        file_qmap = sym_by_file.get(source_file_id, {})
        if target_name in file_qmap:
            return file_qmap[target_name]["symbol_id"], "resolved", 1.0, "python_ast"

        # Module-prefixed match in same file (e.g. ClassName.method -> mod.ClassName.method)
        src_sym = sym_by_id.get(source_symbol_id)
        owning_mod = src_sym["owning_module"] if src_sym else ""
        if owning_mod:
            mod_q = f"{owning_mod}.{target_name}"
            if mod_q in file_qmap:
                return file_qmap[mod_q]["symbol_id"], "resolved", 1.0, "python_ast"

        # Same-file simple name match
        if "." not in target_name:
            local_matches = sym_by_name_in_file.get(source_file_id, {}).get(target_name, [])
            if len(local_matches) == 1:
                return local_matches[0]["symbol_id"], "resolved", 0.95, "python_ast"

        # Import alias resolution
        aliases = file_alias_map.get(source_file_id, {})
        head, *rest = target_name.split(".")
        if head in aliases:
            imp_mod, imp_sym = aliases[head]
            if imp_sym:
                cand_q = ".".join([imp_mod, imp_sym, *rest]) if imp_mod else ".".join([imp_sym, *rest])
            else:
                cand_q = ".".join([imp_mod, *rest]) if imp_mod else ".".join(rest)
            cands = sym_by_qname.get(cand_q, [])
            if len(cands) == 1:
                return cands[0]["symbol_id"], "resolved", 0.95, "import_resolution"

        # Direct repository-wide qualified_name match
        direct_cands = sym_by_qname.get(target_name, [])
        if len(direct_cands) == 1:
            return direct_cands[0]["symbol_id"], "resolved", 0.95, "qualified_name"

        # IMPORTS target cleanup: try module symbol directly
        if rel_type == "IMPORTS":
            clean = target_name.lstrip(".")
            if clean in sym_by_qname and len(sym_by_qname[clean]) == 1:
                return sym_by_qname[clean][0]["symbol_id"], "resolved", 0.95, "import_resolution"

        return None, "unresolved", 0.0, "python_ast"

    # Pass 2A: resolve INHERITS, IMPORTS, DEPENDS_ON, CALLS
    class_bases: Dict[str, List[str]] = {}
    for r in rels:
        if r["relationship_type"] in ("DEFINES", "CONTAINS") and r.get("target_symbol_id"):
            continue
        if r["resolution_status"] == "dynamic":
            continue
        tgt_id, status, conf, method = _resolve_target(
            r["source_file_id"], r["source_symbol_id"], r["target_name"], r["relationship_type"]
        )
        if tgt_id:
            store.update_relationship_resolution(r["id"], tgt_id, status, conf, method)
            rels_resolved += 1
            if r["relationship_type"] == "INHERITS":
                class_bases.setdefault(r["source_symbol_id"], []).append(tgt_id)

    # Pass 2B: resolve inherited self.method() / cls.method() calls via resolved base classes
    if class_bases:
        for r in rels:
            if r["relationship_type"] != "CALLS" or r["resolution_status"] != "unresolved":
                continue
            if "." not in r["target_name"]:
                continue
            src_sym = sym_by_id.get(r["source_symbol_id"])
            if not src_sym or not src_sym.get("parent_symbol_id"):
                continue
            cls_id = src_sym["parent_symbol_id"]
            cls_sym = sym_by_id.get(cls_id)
            if not cls_sym or cls_sym["kind"] != "class":
                continue
            cls_name, method_name = r["target_name"].split(".", 1)
            if cls_name != cls_sym["name"]:
                continue
            # BFS over resolved bases
            queue = list(class_bases.get(cls_id, []))
            seen = set(queue)
            found_base_method: Optional[str] = None
            while queue and found_base_method is None:
                base_id = queue.pop(0)
                base_sym = sym_by_id.get(base_id)
                if base_sym:
                    cand_q = f"{base_sym['qualified_name']}.{method_name}"
                    cands = sym_by_qname.get(cand_q, [])
                    if cands:
                        found_base_method = cands[0]["symbol_id"]
                        break
                for nxt in class_bases.get(base_id, []):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
            if found_base_method:
                store.update_relationship_resolution(
                    r["id"], found_base_method, "resolved", 0.9, "inheritance_resolution"
                )
                rels_resolved += 1

    return {"imports_resolved": imports_resolved, "relationships_resolved": rels_resolved}
