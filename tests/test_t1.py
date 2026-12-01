"""Core T1 contracts and failure recovery; test callbacks are NOT LLM evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from t1.schedules import standard_plans, check_pair, make_plan, validate_plan
from t1.runtime import validate_case, validate_labels
from t1.queue import execute
from t2v2.contract import plan as upstream_plan


class T1Contracts(unittest.TestCase):
    def test_common_boundaries_and_upstream_parity(self):
        for length in [695, 1024, 1025, 2048]:
            rows = standard_plans(length)
            self.assertTrue(check_pair(rows["early_drop"], rows["late_drop"])["pass"])
            for name in ["fixed_256", "fixed_448", "fixed_512", "early_drop", "late_drop", "id_shock"]:
                self.assertEqual(rows[name], upstream_plan(length, name))
        self.assertEqual(check_pair(rows["early_drop"], rows["late_drop"])["weighted_budget"], 2048*448)

    def test_custom_events_and_invalid_plans(self):
        spec = {"id": "custom", "initial_capacity": 384,
                "events": [{"at_token": 200, "capacity": 128}, {"at_token": 400, "capacity": 384}]}
        rows = make_plan(695, spec)
        self.assertEqual(next(r["capacity"] for r in rows if r["start"] == 200), 128)
        for bad in [[{"start": 1, "end": 64, "capacity": 256}],
                    [{"start": 0, "end": 695, "capacity": 256}],
                    [{"start": 0, "end": 64, "capacity": 64}]]:
            with self.assertRaises(ValueError): validate_plan(bad, 695)
        spec["events"].reverse()
        with self.assertRaises(ValueError): make_plan(695, spec)

    def test_final_split_and_label_join_are_explicit(self):
        case = {"case_id": "c", "task_id": "synthetic_code", "split": "final", "prefix_ids": [1]*128,
                "query_ids": [2], "decode": {"strategy": "greedy", "max_new_tokens": 12, "stop_token_ids": [3]}}
        with self.assertRaises(ValueError): validate_case(case)
        validate_case(case, allow_final=True)
        label = {"case_id": "x", "task_id": "synthetic_code", "split": "final", "gold_aliases": ["1234"]}
        with self.assertRaises(ValueError): validate_labels([case], [label])

    def test_retry_reuse_and_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            cells = [{"id": 1}, {"id": 2}]
            calls = []
            def first(cell):
                calls.append(cell["id"])
                if cell["id"] == 2: raise RuntimeError("injected test failure")
                return {"backend": "TEST_ONLY", "id": cell["id"]}
            ledger, result = execute(folder, cells, {"version": 1}, first)
            self.assertFalse(result["pass"])
            def retry(cell):
                calls.append(cell["id"])
                return {"backend": "TEST_ONLY", "id": cell["id"]}
            ledger, result = execute(folder, cells, {"version": 1}, retry, resume=True)
            self.assertTrue(result["pass"])
            self.assertEqual(calls, [1, 2, 2])
            with self.assertRaises(ValueError): execute(folder, cells, {"version": 2}, retry, resume=True)
            entry = next(iter(ledger["cells"].values()))
            (Path(folder)/entry["result_file"]).write_text("tampered")
            with self.assertRaises(RuntimeError): execute(folder, cells, {"version": 1}, retry, resume=True)

    def test_duplicate_cells_and_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError): execute(folder, [{"id": 1}]*2, {}, lambda c: c)
            (Path(folder)/"queue.lock").write_text("test")
            with self.assertRaises(RuntimeError): execute(folder, [], {}, lambda c: c)


if __name__ == "__main__": unittest.main()
