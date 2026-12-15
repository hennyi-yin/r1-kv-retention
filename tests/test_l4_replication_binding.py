"""CPU rejection probes for the independent L4 adapter; never materialize final cases."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import t3_l4_replication as L


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.jobs = L.expected_plan()
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / 'plan.json'
        L.write_jsonl(L.E.R.jobs_path(cls.path), cls.jobs)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def store(self, p):
        self.path.write_text(json.dumps(p))

    def test_import_leaves_original_runner_unmodified(self):
        import t3_supp_run as native
        self.assertEqual(native.SCHEMA, 't3-supp-eval-plan-v1')
        self.assertNotIn('cohort', native.IDENTITY)
        self.assertNotEqual(native.load_plan, L.load_plan)

    def test_valid_derivation_preserves_jobs_and_all_32_exact_pins(self):
        self.store(self.plan)
        p, jobs = L.load_plan(self.path)
        self.assertEqual(jobs, self.jobs)
        self.assertEqual(len(jobs), 41664)
        self.assertEqual(len(p['slots']), 32)
        self.assertTrue(all(len(s['checkpoint_sha256']) == 64 for s in p['slots'].values()))
        parent = L.load_json(L.PARENT)
        for k in ('tasks', 'seeds', 'trajectories', 'analysis_spec', 'training_matrix',
                  'expected_model_assets', 'matrix_hash'):
            self.assertEqual(p[k], parent[k])
        self.assertNotEqual(p['plan_id'], parent['plan_id'])

    def test_recomputed_identity_cannot_change_or_unpin_a_checkpoint(self):
        sid = next(iter(self.plan['slots']))
        for value in (None, '0' * 64):
            with self.subTest(value=value):
                p = copy.deepcopy(self.plan)
                p['slots'][sid]['checkpoint_sha256'] = value
                p['plan_id'] = L.E.plan_identity(p)
                self.store(p)
                with self.assertRaisesRegex(SystemExit, 'authorized derivation'):
                    L.load_plan(self.path)

    def test_authorization_and_immutable_decisions_reject_before_native_load(self):
        self.store(self.plan)
        for selected in (L.AUTH, L.E.ANALYSIS_SPEC, L.E.MATRIX, L.E.STATS,
                         L.E.S.SPEC, L.E.S.FREEZE, L.PARENT):
            with self.subTest(selected=str(selected)):
                original = L.sha256_file
                def changed(p):
                    return '0' * 64 if Path(p) == selected else original(p)
                with patch.object(L, 'sha256_file', side_effect=changed), \
                        patch.object(L, 'NATIVE_LOAD', side_effect=AssertionError('Reached native load')):
                    with self.assertRaisesRegex(SystemExit, 'changed'):
                        L.load_plan(self.path)

    def test_wrapper_source_change_rejects_plan(self):
        self.store(self.plan)
        original = L.sha256_file
        def changed(p):
            return '0' * 64 if Path(p) == Path(L.__file__) else original(p)
        with patch.object(L, 'sha256_file', side_effect=changed):
            with self.assertRaisesRegex(SystemExit, 'authorized derivation'):
                L.load_plan(self.path)

    def test_tampered_plan_rejected_by_all_executable_commands_before_assets_or_inference(self):
        p = copy.deepcopy(self.plan)
        p['cohort']['origin'] = 'mixed_with_original'
        p['plan_id'] = L.E.plan_identity(p)
        self.store(p)
        args = SimpleNamespace(plan=str(self.path))
        for fn in (L.E.cmd_preflight, L.E.cmd_run, L.E.cmd_score, L.E.cmd_check, L.analyze):
            with self.subTest(command=fn.__name__), \
                    patch.object(L.E, 'check_assets', side_effect=AssertionError('Reached assets')), \
                    patch.object(L.E, 'resolve_slots', side_effect=AssertionError('Reached checkpoints')):
                with self.assertRaisesRegex(SystemExit, 'authorized derivation'):
                    fn(args)

    def test_changed_jobs_rejected_even_with_valid_plan(self):
        self.store(self.plan)
        jobs = copy.deepcopy(self.jobs)
        jobs[0]['case_id'] = 'wrong-case'
        L.write_jsonl(L.E.R.jobs_path(self.path), jobs)
        try:
            with self.assertRaisesRegex(SystemExit, 'Job list does not match'):
                L.load_plan(self.path)
        finally:
            L.write_jsonl(L.E.R.jobs_path(self.path), self.jobs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
