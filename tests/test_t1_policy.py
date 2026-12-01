"""Reject checkpoint provenance/precision ambiguity without needing CUDA."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from t1.policies import load_checkpoint
from t2.policy import Retainer
from t2.protocol import digest
from t2v2.contract import matrix


class CheckpointContracts(unittest.TestCase):
    def test_native_schema_mask_and_precision_boundary(self):
        config = matrix("pilot")[0]
        config["history_features"] = False
        reference = Retainer()
        payload = {"schema_version": "t2-t3-prefix-v2", "config": config,
                   "config_sha256": digest(config), "policy": reference.state_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"TEST_ONLY.pt"
            torch.save(payload, path)
            policy, metadata = load_checkpoint(path, "fp16", device="cpu")
            features = torch.randn(4,9)
            changed = features.clone(); changed[:,5] += 100
            torch.testing.assert_close(policy(features), policy(changed), rtol=0, atol=0)
            self.assertEqual(metadata["checkpoint_family"], "t2-t3-prefix-v2")
            with self.assertRaises(ValueError): load_checkpoint(path, "bf16", device="cpu")
            corrupt = copy.deepcopy(payload); corrupt["config"]["policy_seed"] += 1
            torch.save(corrupt, path)
            with self.assertRaises(ValueError): load_checkpoint(path, "fp16", device="cpu")

    def test_legacy_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"TEST_ONLY.pt"
            torch.save({"policy": Retainer().state_dict()}, path)
            with self.assertRaises(ValueError): load_checkpoint(path, "bf16", device="cpu")


if __name__ == "__main__": unittest.main()
