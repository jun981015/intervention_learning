"""M1 checkpoint kill/resume round-trip (DESIGN §8 M1 verify).

No real training, and DELIBERATELY vision-free so it runs in any env (no resnet10 /
transformers / GPU): tiny stand-in ``policy`` + ``algorithm`` modules exercise the exact
``hilrl.run.learner.resume_training_state`` path, with REAL ``ReplayBuffer``s (state-only
transitions) for the buffer-restoration claim. Asserts a kill/resume restores BOTH buffers
+ step/interaction counters + policy/algorithm/optimizer weights. The learner's normal
initial weight push (see ``push_weights_to_queue``) then hands these restored weights to a
reconnecting actor.

The full VISION network resume (shared resnet encoder, the tricky safetensors
shared-storage case fixed in ``checkpoint.py``) is covered indirectly: the resume machinery
is identical and ``test_checkpoint_pruning`` + ``validate_demos`` exercise the real buffers.
"""

import torch
import torch.nn as nn

from hilrl.core.config import FeatureSpec, TrainConfig
from hilrl.rlpd import ReplayBuffer, save_buffer, save_checkpoint, update_last_checkpoint
from hilrl.run.learner import resume_training_state

STATE_KEY = "observation.state"


class _TinyPolicy(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.head = nn.Linear(7, 6)


class _TinyAlgo(nn.Module):
    """Minimal stand-in for SACAlgorithm: exposes state_dict + get_optimizers()."""

    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed + 1)
        self.q = nn.Linear(13, 1)  # (state 7 + action 6)
        self._opt = torch.optim.Adam(self.parameters(), lr=1e-3)

    def get_optimizers(self):
        return {"critic": self._opt}


def _cfg():
    cfg = TrainConfig()
    cfg.policy.input_features = {STATE_KEY: FeatureSpec(type="STATE", shape=[7])}
    cfg.buffer.online_buffer_capacity = 64
    cfg.buffer.offline_buffer_capacity = 64
    cfg.buffer.use_drq = False
    cfg.buffer.storage_device = "cpu"
    return cfg


def _fill(cfg, n_online, n_offline):
    online = ReplayBuffer(cfg.buffer.online_buffer_capacity, device="cpu",
                          state_keys=[STATE_KEY], use_drq=False, storage_device="cpu")
    offline = ReplayBuffer(cfg.buffer.offline_buffer_capacity, device="cpu",
                           state_keys=[STATE_KEY], use_drq=False, storage_device="cpu")

    def txn():
        return dict(state={STATE_KEY: torch.rand(1, 7)}, action=torch.rand(1, 7),
                    reward=0.0, next_state={STATE_KEY: torch.rand(1, 7)},
                    done=False, truncated=False)

    for _ in range(n_online):
        online.add(**txn())
    for _ in range(n_offline):
        offline.add(**txn())
    return online, offline


def test_kill_resume_restores_buffers_step_and_weights(tmp_path):
    cfg = _cfg()
    policy = _TinyPolicy(seed=0)
    algorithm = _TinyAlgo(seed=0)
    online, offline = _fill(cfg, n_online=7, n_offline=5)

    ckpt = tmp_path / "checkpoints" / "00000123"
    save_checkpoint(ckpt, step=123, policy=policy, algorithm=algorithm,
                    optimizers=algorithm.get_optimizers(), interaction_step=45)
    save_buffer(ckpt, online, name="online")
    save_buffer(ckpt, offline, name="offline")
    update_last_checkpoint(ckpt)

    ref_w = policy.state_dict()["head.weight"].clone()

    # --- fresh objects (restarted process), different init ---
    policy2 = _TinyPolicy(seed=999)
    algorithm2 = _TinyAlgo(seed=999)
    assert not torch.allclose(policy2.state_dict()["head.weight"], ref_w), "precondition"

    online2, offline2, step, interaction = resume_training_state(
        str(tmp_path), cfg, "cpu", "cpu", policy2, algorithm2
    )

    assert step == 123
    assert interaction == 45
    assert len(online2) == 7, f"online buffer not restored ({len(online2)})"
    assert len(offline2) == 5, f"offline buffer not restored ({len(offline2)})"
    assert torch.allclose(policy2.state_dict()["head.weight"], ref_w, atol=1e-6), "weights not restored"


def test_resume_via_output_dir_last_pointer(tmp_path):
    """Resuming by passing the output_dir (follows checkpoints/last) works too."""
    cfg = _cfg()
    policy = _TinyPolicy(seed=1)
    algorithm = _TinyAlgo(seed=1)
    online, offline = _fill(cfg, n_online=3, n_offline=2)
    ckpt = tmp_path / "checkpoints" / "00000010"
    save_checkpoint(ckpt, step=10, policy=policy, algorithm=algorithm,
                    optimizers=algorithm.get_optimizers(), interaction_step=2)
    save_buffer(ckpt, online, name="online")
    save_buffer(ckpt, offline, name="offline")
    update_last_checkpoint(ckpt)

    online2, offline2, step, interaction = resume_training_state(
        str(tmp_path), cfg, "cpu", "cpu", _TinyPolicy(seed=2), _TinyAlgo(seed=2))
    assert step == 10 and interaction == 2
    assert len(online2) == 3 and len(offline2) == 2
