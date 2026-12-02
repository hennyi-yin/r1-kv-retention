"""Only the team's native prefix-v2 policies enter the new T1 study."""
from t3.policy import load_checkpoint as load_t3_checkpoint


def load_checkpoint(path, precision, device="cuda"):
    policy, info = load_t3_checkpoint(path, device)
    if info["schema"] != "t2-t3-prefix-v2":
        raise ValueError("Withdrawn/legacy T2 checkpoints are not accepted by native T1")
    if info["precision"] != precision: raise ValueError("Checkpoint/runtime precision mismatch")
    return policy, info
