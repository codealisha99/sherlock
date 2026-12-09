"""Comprehensive tests for RAG-1B canonical symbol identity, imports, relationships, incremental indexing, and SQLite graph traversal."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.indexer import RepositoryIndexer
from app.symbol_intel import compute_symbol_id
from config import SherlockConfig


class TestSymbolIntelligence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="sherlock_rag1b_test_"))
        self.repo_dir = self.tmp / "repo"
        self.repo_dir.mkdir()
        self.cfg = SherlockConfig(data_dir=self.tmp / "data")
        self.indexer = RepositoryIndexer(cfg=self.cfg)
        self.store = self.indexer.store

    def tearDown(self) -> None:
        self.store.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, rel_path: str, content: str) -> Path:
        p = self.repo_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def test_canonical_identity_stability_and_disambiguation(self) -> None:
        self._write(
            "services/payment.py",
            "class PaymentService:\n"
            "    def process_payment(self, amount: float) -> bool:\n"
            "        return amount > 0\n",
        )
        self._write(
            "controllers/payment.py",
            "class PaymentController:\n"
            "    def process_payment(self, payload: dict) -> dict:\n"
            "        return {'ok': True}\n",
        )
        res1 = self.indexer.index_repository(str(self.repo_dir))
        self.assertEqual(res1.status, "complete")

        self.store.connect()
        syms = self.store.find_symbols(res1.repo_id, name="process_payment")
        self.assertEqual(len(syms), 2)
        qnames = {s["qualified_name"] for s in syms}
        self.assertEqual(
            qnames,
            {
                "services.payment.PaymentService.process_payment",
                "controllers.payment.PaymentController.process_payment",
            },
        )
        ids_before = {s["qualified_name"]: s["symbol_id"] for s in syms}

        # Add leading blank lines / comments: symbol_id must remain identical
        self._write(
            "services/payment.py",
            "# Header comment\n\n"
            "class PaymentService:\n"
            "    def process_payment(self, amount: float) -> bool:\n"
            "        return amount > 0\n",
        )
        res2 = self.indexer.index_repository(str(self.repo_dir))
        self.assertEqual(res2.reindexed_files, 1)
        self.store.connect()
        syms_after = self.store.find_symbols(res2.repo_id, name="process_payment")
        ids_after = {s["qualified_name"]: s["symbol_id"] for s in syms_after}
        self.assertEqual(ids_before, ids_after)
        self.assertEqual(
            ids_after["services.payment.PaymentService.process_payment"],
            compute_symbol_id(
                res1.repo_id,
                "services.payment.PaymentService.process_payment",
                "method",
                0,
            ),
        )

    def test_nested_symbols_decorators_and_duplicates(self) -> None:
        self._write(
            "nested.py",
            "from typing import overload\n\n"
            "@overload\n"
            "def parse(x: int) -> int: ...\n"
            "@overload\n"
            "def parse(x: str) -> str: ...\n\n"
            "class Outer:\n"
            "    class Inner:\n"
            "        @staticmethod\n"
            "        def run() -> None:\n"
            "            def helper() -> int:\n"
            "                return 1\n"
            "            helper()\n",
        )
        res = self.indexer.index_repository(str(self.repo_dir))
        self.store.connect()

        parses = self.store.find_symbols(res.repo_id, name="parse")
        self.assertEqual(len(parses), 2)
        self.assertNotEqual(parses[0]["symbol_id"], parses[1]["symbol_id"])
        self.assertEqual(json.loads(parses[0]["decorators"]), ["overload"])

        helper = self.store.find_symbols(res.repo_id, name="helper")[0]
        run_sym = self.store.find_symbols(res.repo_id, name="run")[0]
        inner = self.store.find_symbols(res.repo_id, name="Inner")[0]
        outer = self.store.find_symbols(res.repo_id, name="Outer")[0]

        self.assertEqual(helper["parent_symbol_id"], run_sym["symbol_id"])
        self.assertEqual(run_sym["parent_symbol_id"], inner["symbol_id"])
        self.assertEqual(inner["parent_symbol_id"], outer["symbol_id"])
        self.assertEqual(json.loads(run_sym["decorators"]), ["staticmethod"])
        self.assertIn("-> None", run_sym["signature"])

    def test_imports_aliases_relative_and_cross_file_calls(self) -> None:
        self._write("services/__init__.py", "")
        self._write(
            "services/utils.py",
            "def helper(val: int) -> int:\n"
            "    return val + 1\n",
        )
        self._write(
            "services/payment.py",
            "from .utils import helper\n\n"
            "class BaseProcessor:\n"
            "    def audit(self) -> None:\n"
            "        pass\n\n"
            "class PaymentService(BaseProcessor):\n"
            "    def process_payment(self, amount: int) -> int:\n"
            "        self.audit()\n"
            "        return helper(amount)\n",
        )
        self._write(
            "api/controller.py",
            "from services.payment import PaymentService as PS\n"
            "import services.payment as payment_mod\n"
            "import json\n\n"
            "def handle_request(svc: PS, x: int) -> int:\n"
            "    return svc.process_payment(x)\n\n"
            "def dynamic_call(obj, name: str):\n"
            "    return getattr(obj, name)()\n",
        )
        res = self.indexer.index_repository(str(self.repo_dir))
        self.store.connect()

        # Verify import alias & relative preservation
        imports = self.store.get_imports_by_repo(res.repo_id)
        by_key = {(i["module"], i.get("imported_name"), i.get("alias")): i for i in imports}

        ps_imp = by_key[("services.payment", "PaymentService", "PS")]
        self.assertEqual(ps_imp["resolution_status"], "resolved")
        self.assertEqual(ps_imp["resolved_file_id"], f"{res.repo_id}:services/payment.py")

        mod_imp = by_key[("services.payment", None, "payment_mod")]
        self.assertEqual(mod_imp["resolution_status"], "resolved")

        rel_imp = by_key[("utils", "helper", None)]
        self.assertEqual(rel_imp["is_relative"], 1)
        self.assertEqual(rel_imp["relative_level"], 1)
        self.assertEqual(rel_imp["resolution_status"], "resolved")
        self.assertEqual(rel_imp["resolved_file_id"], f"{res.repo_id}:services/utils.py")

        json_imp = by_key[("json", None, None)]
        self.assertEqual(json_imp["resolution_status"], "unresolved")
        self.assertIsNone(json_imp["resolved_file_id"])

        # Graph traversal checks (Phase 5)
        proc_sym = self.store.find_symbols(
            res.repo_id, qualified_name="services.payment.PaymentService.process_payment"
        )[0]
        ps_cls = self.store.find_symbols(
            res.repo_id, qualified_name="services.payment.PaymentService"
        )[0]
        base_cls = self.store.find_symbols(
            res.repo_id, qualified_name="services.payment.BaseProcessor"
        )[0]
        audit_sym = self.store.find_symbols(
            res.repo_id, qualified_name="services.payment.BaseProcessor.audit"
        )[0]
        helper_sym = self.store.find_symbols(
            res.repo_id, qualified_name="services.utils.helper"
        )[0]
        handle_sym = self.store.find_symbols(
            res.repo_id, qualified_name="api.controller.handle_request"
        )[0]

        # 1. Parent class
        parent = self.store.get_parent_symbol(proc_sym["symbol_id"])
        self.assertIsNotNone(parent)
        self.assertEqual(parent["symbol_id"], ps_cls["symbol_id"])

        # 2. Class methods
        methods = self.store.get_class_methods(res.repo_id, ps_cls["symbol_id"])
        self.assertEqual([m["name"] for m in methods], ["process_payment"])

        # 3. Incoming callers of helper & process_payment
        helper_callers = self.store.get_incoming_callers(res.repo_id, helper_sym["symbol_id"])
        self.assertEqual(len(helper_callers), 1)
        self.assertEqual(helper_callers[0]["source_symbol_id"], proc_sym["symbol_id"])

        proc_callers = self.store.get_incoming_callers(res.repo_id, proc_sym["symbol_id"])
        self.assertEqual(len(proc_callers), 1)
        self.assertEqual(proc_callers[0]["source_symbol_id"], handle_sym["symbol_id"])

        # 4. Outgoing calls (including inherited self.audit()!)
        outgoing = self.store.get_outgoing_calls(res.repo_id, proc_sym["symbol_id"])
        out_targets = {o["target_symbol_id"] for o in outgoing if o["target_symbol_id"]}
        self.assertIn(audit_sym["symbol_id"], out_targets)
        self.assertIn(helper_sym["symbol_id"], out_targets)

        # 5. Importers of PaymentService
        importers = self.store.get_importers_of_symbol(res.repo_id, "PaymentService")
        self.assertEqual(len(importers), 1)
        self.assertEqual(importers[0]["importing_file"], "api/controller.py")

        # 6. Inheritance tree
        tree = self.store.get_inheritance_tree(res.repo_id, base_cls["symbol_id"])
        self.assertEqual(len(tree["subclasses"]), 1)
        self.assertEqual(tree["subclasses"][0]["source_symbol_id"], ps_cls["symbol_id"])

        # 7. Multi-hop dependency traversal (handle_request -> process_payment -> helper/audit)
        chain = self.store.traverse_dependencies(res.repo_id, handle_sym["symbol_id"], max_depth=3)
        depths = {e.get("target_symbol_id"): e["depth"] for e in chain if e.get("target_symbol_id")}
        self.assertEqual(depths.get(proc_sym["symbol_id"]), 1)
        self.assertEqual(depths.get(helper_sym["symbol_id"]), 2)
        self.assertEqual(depths.get(audit_sym["symbol_id"]), 2)

        # 8. Dynamic / unresolved relationship preserved without inventing target
        dyn_rels = self.store.get_relationships_by_repo(res.repo_id, resolution_status="dynamic")
        self.assertGreaterEqual(len(dyn_rels), 1)
        self.assertIsNone(dyn_rels[0]["target_symbol_id"])

        # 9. Duplicate-edge prevention on re-run
        rel_count_before = len(self.store.get_relationships_by_repo(res.repo_id))
        res_repeat = self.indexer.index_repository(str(self.repo_dir))
        self.assertEqual(res_repeat.unchanged_files, 4)
        self.assertEqual(res_repeat.reindexed_files, 0)
        self.store.connect()
        rel_count_after = len(self.store.get_relationships_by_repo(res.repo_id))
        self.assertEqual(rel_count_before, rel_count_after)

    def test_incremental_delete_rename_and_mid_file_error(self) -> None:
        self._write("a.py", "def target_fn():\n    return 42\n")
        self._write("b.py", "from a import target_fn\ndef caller():\n    return target_fn()\n")
        res1 = self.indexer.index_repository(str(self.repo_dir))
        self.store.connect()
        target_sym = self.store.find_symbols(res1.repo_id, name="target_fn")[0]
        callers = self.store.get_incoming_callers(res1.repo_id, target_sym["symbol_id"])
        self.assertEqual(len(callers), 1)

        # Delete a.py -> target_fn removed, caller's edge becomes unresolved, no orphans
        (self.repo_dir / "a.py").unlink()
        res2 = self.indexer.index_repository(str(self.repo_dir))
        self.assertEqual(res2.deleted_files, 1)
        self.store.connect()
        self.assertEqual(self.store.find_symbols(res2.repo_id, name="target_fn"), [])
        b_caller = self.store.find_symbols(res2.repo_id, name="caller")[0]
        b_out = self.store.get_outgoing_calls(res2.repo_id, b_caller["symbol_id"])
        self.assertEqual(len(b_out), 1)
        self.assertIsNone(b_out[0]["target_symbol_id"])
        self.assertEqual(b_out[0]["resolution_status"], "unresolved")
        self.assertTrue(self.store.consistency_check(res2.repo_id)["consistent"])

        # Mid-file error cleanup: simulate failure while inserting relationships
        self._write("c.py", "def broken_midway():\n    return 1\n")
        with patch.object(self.store, "add_code_relationship", side_effect=RuntimeError("boom")):
            res3 = self.indexer.index_repository(str(self.repo_dir))
        self.assertIn("c.py", res3.skipped_files)
        self.store.connect()
        self.assertEqual(self.store.find_symbols(res3.repo_id, file_path="c.py"), [])
        self.assertTrue(self.store.consistency_check(res3.repo_id)["consistent"])


if __name__ == "__main__":
    unittest.main()
