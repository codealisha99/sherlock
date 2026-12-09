"""Deterministic validator for Sherlock RAG-0 evaluation dataset."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

RAG_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = RAG_DIR.parent
DATASET_PATH = RAG_DIR / "dataset.jsonl"

VALID_CATEGORIES = {
    "exact_identifier",
    "semantic",
    "symbol_class",
    "dependency_import",
    "execution_flow",
    "cross_file",
    "configuration",
    "negative_ambiguous",
}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_BEHAVIORS = {"retrieve", "no_relevant_result"}


def resolve_fixture_root(fixture_name: str) -> Path:
    p1 = RAG_DIR / "fixtures" / fixture_name
    if p1.is_dir():
        return p1
    p2 = EVAL_DIR / "fixtures" / fixture_name
    if p2.is_dir():
        return p2
    raise FileNotFoundError(f"Fixture directory not found: {fixture_name}")


def extract_ast_symbols(file_path: Path) -> Dict[str, Set[str]]:
    """Extract classes, functions, methods, constants, and imports from a Python file."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    found: Dict[str, Set[str]] = {
        "class": set(),
        "function": set(),
        "async_function": set(),
        "method": set(),
        "constant": set(),
        "import": set(),
        "module": {file_path.name},
    }
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.ClassDef):
            found["class"].add(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found["method"].add(f"{node.name}.{item.name}")
        elif isinstance(node, ast.FunctionDef):
            found["function"].add(node.name)
        elif isinstance(node, ast.AsyncFunctionDef):
            found["async_function"].add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    found["constant"].add(tgt.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found["import"].add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found["import"].add(node.module)
    return found


def validate_dataset(dataset_path: Path = DATASET_PATH) -> Tuple[bool, Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_ids: Set[str] = set()
    seen_questions: Set[str] = set()
    duplicates: List[str] = []

    for lineno, raw_line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {lineno}: invalid JSON ({exc})")
            continue
        records.append(rec)

        qid = rec.get("id", "")
        if not qid or qid in seen_ids:
            duplicates.append(f"Duplicate/empty id at line {lineno}: {qid!r}")
        seen_ids.add(qid)

        q_norm = (rec.get("question") or "").strip().lower()
        if q_norm in seen_questions:
            duplicates.append(f"Duplicate question at {qid}: {q_norm!r}")
        seen_questions.add(q_norm)

        cat = rec.get("category")
        if cat not in VALID_CATEGORIES:
            errors.append(f"{qid}: invalid category {cat!r}")

        diff = rec.get("difficulty")
        if diff not in VALID_DIFFICULTIES:
            errors.append(f"{qid}: invalid difficulty {diff!r}")

        behavior = rec.get("expected_behavior")
        if behavior not in VALID_BEHAVIORS:
            errors.append(f"{qid}: invalid expected_behavior {behavior!r}")

        fixture_name = rec.get("repository_fixture", "")
        try:
            fixture_root = resolve_fixture_root(fixture_name)
        except FileNotFoundError as exc:
            errors.append(f"{qid}: {exc}")
            continue

        evidence = rec.get("expected_evidence", [])
        if cat == "negative_ambiguous":
            if evidence or behavior != "no_relevant_result":
                errors.append(f"{qid}: negative_ambiguous must have empty evidence and no_relevant_result")
            continue

        if not evidence:
            errors.append(f"{qid}: positive question must have >= 1 expected_evidence item")
            continue

        for ev in evidence:
            rel = ev.get("relevance")
            if not isinstance(rel, int) or rel < 0 or rel > 3:
                errors.append(f"{qid}: invalid relevance {rel!r}")
            fp = ev.get("file_path", "")
            target_file = fixture_root / fp
            if not target_file.is_file():
                errors.append(f"{qid}: expected file does not exist: {fixture_name}/{fp}")
                continue
            start_line = ev.get("start_line")
            end_line = ev.get("end_line")
            if start_line is not None and end_line is not None:
                if start_line < 1 or end_line < start_line:
                    errors.append(f"{qid}: invalid line range {start_line}-{end_line}")

            sym = ev.get("symbol")
            sym_type = ev.get("symbol_type")
            if sym and sym_type:
                ast_syms = extract_ast_symbols(target_file)
                if sym not in ast_syms.get(sym_type, set()):
                    errors.append(f"{qid}: symbol {sym!r} ({sym_type}) not found in {fixture_name}/{fp}")

    by_category = Counter(r.get("category") for r in records)
    by_difficulty = Counter(r.get("difficulty") for r in records)
    by_fixture = Counter(r.get("repository_fixture") for r in records)
    pos_count = sum(1 for r in records if r.get("expected_behavior") == "retrieve")
    neg_count = sum(1 for r in records if r.get("expected_behavior") == "no_relevant_result")
    ev_count = sum(len(r.get("expected_evidence", [])) for r in records)

    for cat in VALID_CATEGORIES:
        if by_category[cat] < 5:
            errors.append(f"Category {cat!r} has insufficient coverage: {by_category[cat]} < 5")

    summary = {
        "total_questions": len(records),
        "positive_questions": pos_count,
        "negative_questions": neg_count,
        "total_expected_evidence": ev_count,
        "by_category": dict(sorted(by_category.items())),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "by_fixture": dict(sorted(by_fixture.items())),
        "invalid_labels": errors,
        "duplicate_records": duplicates,
    }
    valid = len(errors) == 0 and len(duplicates) == 0
    return valid, summary


if __name__ == "__main__":
    ok, report = validate_dataset()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if ok else 1)
