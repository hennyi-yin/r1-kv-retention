"""CPU contracts; CUDA real-model integration is exercised by t2_train --smoke."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from t2_policy import RetentionPolicy, load_policy, save_policy
from t2_runtime import block_features, capacities, schedule_for, strict_code_reward
from t2_train import external_training_cases


class Contracts(unittest.TestCase):
    def test_budget_matching_and_holdout(self):
        self.assertEqual(sum(capacities("early_drop")), sum(capacities("late_drop")))
        for regime in ["fixed", "episode_random", "shock"]:
            schedules = [schedule_for(regime, i) for i in range(256)]
            self.assertNotIn("early_drop", schedules)
            self.assertNotIn("late_drop", schedules)
            self.assertEqual(sum(sum(capacities(s)) for s in schedules)/(256*16), 448)

    def test_strict_reward(self):
        self.assertEqual(strict_code_reward(" 0427\n", ["0427"]), 1)
        for bad in ["427", "Code: 0427", "0427 or 9031", "０４２７", "", "1234"]:
            self.assertEqual(strict_code_reward(bad, ["0427"]), 0)

    def test_mask_and_reload(self):
        p = RetentionPolicy(True)
        x = torch.randn(4, 9)
        changed = x.clone()
        changed[:, 5] += 500
        self.assertTrue(torch.equal(p(x), p(changed)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"policy.pt"
            save_policy(path, p, {"mask_capacity_delta": True})
            loaded, _ = load_policy(path)
            self.assertTrue(torch.equal(p(x), loaded(x)))

    def test_matrix_seeds_and_budget(self):
        path = Path(__file__).resolve().parents[1]/"configs/t2_matrix.json"
        matrix = json.loads(path.read_text())
        main = [r for r in matrix["jobs"] if not r["mask_capacity_delta"]]
        self.assertEqual(len(main), 9)
        self.assertEqual(len(set(r["run_id"] for r in matrix["jobs"])), 12)
        for setting in ["fixed", "episode_random", "shock"]:
            rows = [r for r in main if r["training_setting"] == setting]
            self.assertEqual(len(set(r["policy_seed"] for r in rows)), 3)
        self.assertTrue(all(r["order_seed"] == 88001 for r in main))

    def test_block_protection_and_deferred_compaction_features(self):
        positions = torch.arange(192)
        layer = SimpleNamespace(keys=torch.randn(1, 2, 192, 4), values=torch.randn(1, 2, 192, 4))
        cache = SimpleNamespace(layers=[layer])
        candidates, features = block_features(cache, positions, 128, -64)
        self.assertEqual(candidates.tolist(), list(range(1, 9)))
        # Delete a non-protected interior block. Features of survivors must be
        # unchanged except the resident occupancy component, which is updated.
        chosen = candidates[2]
        keep = positions//16 != chosen
        shrunk = SimpleNamespace(layers=[SimpleNamespace(keys=layer.keys[:, :, keep, :],
                                                        values=layer.values[:, :, keep, :])])
        after_ids, after_features = block_features(shrunk, positions[keep], 128, -64)
        expected = features[candidates != chosen].clone()
        expected[:, 3] = int(keep.sum())/1024
        self.assertTrue(torch.equal(after_ids, candidates[candidates != chosen]))
        self.assertTrue(torch.allclose(expected, after_features, atol=1e-7))

    def test_external_contract_rejects_final_data_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            case = dict(case_id="x", task_id="synthetic_code", split="final", prefix_ids=[1]*1024,
                        query_ids=[2], decode={"strategy": "greedy"})
            label = dict(case_id="x", task_id="synthetic_code", split="final", gold_aliases=["1234"])
            (base/"cases").write_text(json.dumps(case)+"\n")
            (base/"labels").write_text(json.dumps(label)+"\n")
            with self.assertRaises(ValueError):
                external_training_cases(base/"cases", base/"labels", base/"out", 1)
            case["split"] = label["split"] = "train"
            (base/"cases").write_text((json.dumps(case)+"\n")*2)
            (base/"labels").write_text((json.dumps(label)+"\n")*2)
            with self.assertRaises(ValueError):
                external_training_cases(base/"cases", base/"labels", base/"out", 2)


if __name__ == "__main__":
    unittest.main()
