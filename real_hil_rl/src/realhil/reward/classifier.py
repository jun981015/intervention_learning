"""realhil.reward.classifier — load + run the rescued success classifier (DESIGN §5).

Loads the rescued lerobot reward-classifier checkpoint (frozen ResNet10 encoder +
per-camera SpatialLearnedEmbeddings + a small MLP head, ~2.36M trainable params, val
acc 99.49%, deploy threshold 0.7) from
``artifacts/hilserl/reward_classifier/checkpoint/{model.safetensors,config.json}`` and
exposes a per-step head-only forward.

WHY A STANDALONE RE-IMPLEMENTATION (no lerobot / transformers at inference).
The rescued checkpoint is a lerobot ``Classifier`` whose vision encoder is the custom
HF model ``lerobot/resnet10`` (loaded in lerobot via ``AutoModel.from_pretrained(...,
trust_remote_code=True)``). Depending on ``transformers`` + a network/​cache round-trip
at deploy time is fragile and pulls a heavy dep into the robot actor env (the reuse
ledger, DESIGN §4.2, keeps lerobot to ``scripts/`` only). Instead the encoder + head are
re-implemented here in plain ``torch`` and the weights are loaded straight from the
safetensors file by key. The module keeps the EXACT layer structure of the reference
(``lerobot/resnet10`` ``modeling_resnet.py`` + lerobot ``modeling_classifier.py``) so the
state-dict keys line up 1:1 and the forward is numerically identical — verified by the
eval harness reproducing the val accuracy on held-out episodes.

Input contract (CONTRACTS.md §2, byte-parity): ``probability`` consumes the batched obs
dict produced by ``realhil.env.obs.obs_to_batch`` — images are float32 CHW in [0, 1]
(128x128, the pinned truncation-resize recipe). This module applies the MEAN_STD image
normalization internally (the reference model has no in-graph normalize; lerobot
normalizes upstream), so a raw [0,1] frame in, a probability out. Encoder + head run under
``no_grad`` in ``eval`` mode (frozen).

Reward is TERMINAL-SPARSE and gated by the proprio AND-gate
(success := P > 0.7 AND grip_pos < 0.20, §5); see ``and_gate`` and the
``RewardClassifierWrapper`` (M3) that owns the terminal-sparse / PENDING_SUCCESS logic.

Depends only on ``torch`` + ``safetensors`` (+ ``numpy``) — importable in the robot
actor env AND the lerobot env, with no ``hilrl`` import.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

SUCCESS_THRESHOLD = 0.7      # deploy threshold (DESIGN §5)
GRIPPER_OPEN_MAX = 0.20      # AND-gate: grip_pos < 0.20 (gripper-open condition)

CAM1_KEY = "observation.images.cam1"
CAM2_KEY = "observation.images.cam2"

# PER-CAMERA MEAN_STD stats — the normalization the classifier was TRAINED / deployed with
# ("exactly Agent B inference", artifacts/banana_in_pot_hilserl/build_offline_buffer.py:120).
# These are the banana rig's per-camera pixel stats (frozen rig, DESIGN §5). NOT ImageNet:
# the reward-classifier's success labels in banana_rl_lerobot were generated with THESE, so
# they are the correct deploy defaults. Values from banana_rl_lerobot/meta/stats.json.
BANANA_CAM_STATS = {
    CAM1_KEY: {"mean": (0.43887658, 0.45247801, 0.44157766),
               "std": (0.13482654, 0.12844209, 0.13851407)},
    CAM2_KEY: {"mean": (0.46861026, 0.44843510, 0.40089071),
               "std": (0.17887167, 0.18361205, 0.21623278)},
}
# ImageNet fallback for cameras with no rig-specific stats.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# ResNet10 backbone — plain-torch port of lerobot/resnet10 modeling_resnet.py.
# JAX "SAME" padding + GroupNorm are reproduced exactly so the loaded weights
# (keys ``encoder.embedder.*`` / ``encoder.encoder.stages.*``) run identically.
# --------------------------------------------------------------------------- #
def _same_pad(x: torch.Tensor, kernel: int, stride: int, value: float = 0.0) -> torch.Tensor:
    """Asymmetric JAX-'SAME' pad (more on bottom/right), matching Conv2dJax/MaxPool2dJax."""
    _, _, h, w = x.shape
    pad_h = max(0, (math.ceil(h / stride) - 1) * stride + kernel - h)
    pad_w = max(0, (math.ceil(w / stride) - 1) * stride + kernel - w)
    pad_top, pad_left = pad_h // 2, pad_w // 2
    return F.pad(x, (pad_left, pad_w - pad_left, pad_top, pad_h - pad_top), value=value)


class Conv2dJax(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, bias=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0, bias=bias)

    def forward(self, x):
        return self.conv(_same_pad(x, self.kernel_size, self.stride, value=0.0))


class MaxPool2dJax(nn.Module):
    def __init__(self, kernel_size=3, stride=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        x = _same_pad(x, self.kernel_size, self.stride, value=-float("inf"))
        return F.max_pool2d(x, kernel_size=self.kernel_size, stride=self.stride, padding=0)


class MyGroupNorm(nn.Module):
    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps, affine)

    def forward(self, x):
        return self.group_norm(x)


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, norm_groups=4):
        super().__init__()
        self.conv1 = Conv2dJax(in_ch, out_ch, kernel_size=3, stride=stride, bias=False)
        self.norm1 = MyGroupNorm(norm_groups, out_ch)
        self.act1 = nn.ReLU()
        self.act2 = nn.ReLU()
        self.conv2 = Conv2dJax(out_ch, out_ch, kernel_size=3, stride=1, bias=False)
        self.norm2 = MyGroupNorm(norm_groups, out_ch)
        self.shortcut = None
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                Conv2dJax(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                MyGroupNorm(norm_groups, out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.shortcut is not None:
            identity = self.shortcut(identity)
        out = out + identity
        return self.act2(out)


class _ResNetStages(nn.Module):
    """Holds ``stages`` so keys resolve as ``encoder.encoder.stages.{i}.*``."""

    def __init__(self, embedding_size=64, hidden_sizes=(64, 128, 256, 512)):
        super().__init__()
        self.stages = nn.ModuleList()
        for i, size in enumerate(hidden_sizes):
            in_ch = embedding_size if i == 0 else hidden_sizes[i - 1]
            stride = 1 if i == 0 else 2
            self.stages.append(BasicBlock(in_ch, size, stride=stride))

    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        return x


class ResNet10Backbone(nn.Module):
    """``embedder`` (stem) + ``encoder`` (stages); returns the 4x4x512 feature map."""

    def __init__(self, num_channels=3, embedding_size=64, hidden_sizes=(64, 128, 256, 512)):
        super().__init__()
        self.embedder = nn.Sequential(
            nn.Conv2d(num_channels, embedding_size, kernel_size=7, stride=2, padding=3, bias=False),
            MyGroupNorm(4, embedding_size),
            nn.ReLU(),
            MaxPool2dJax(kernel_size=3, stride=2),
        )
        self.encoder = _ResNetStages(embedding_size, hidden_sizes)

    def forward(self, x):
        return self.encoder(self.embedder(x))


class SpatialLearnedEmbeddings(nn.Module):
    """Learned spatial pooling: [B,C,H,W] -> [B, C*num_features] (lerobot parity)."""

    def __init__(self, height, width, channel, num_features=8):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(channel, height, width, num_features))
        nn.init.kaiming_normal_(self.kernel, mode="fan_in", nonlinearity="linear")

    def forward(self, features):
        features = features.unsqueeze(-1)          # [B, C, H, W, 1]
        kernel = self.kernel.unsqueeze(0)          # [1, C, H, W, F]
        out = (features * kernel).sum(dim=(2, 3))  # [B, C, F]
        return out.view(out.size(0), -1)           # [B, C*F]


class _RewardClassifierNet(nn.Module):
    """Full network: shared ResNet10 -> per-cam pooling MLP -> concat -> head -> logit.

    Module layout is chosen so that ``load_state_dict`` maps the rescued safetensors keys
    verbatim: ``encoder.*`` (shared backbone), ``encoders.<cam>.{1,3,4}.*`` (index 0 is an
    ``Identity`` placeholder for the shared backbone reference, matching lerobot's
    ``nn.Sequential(encoder, SLE, Dropout, Linear, LayerNorm, Tanh)``), ``classifier_head.*``.
    """

    def __init__(
        self,
        image_keys=(CAM1_KEY, CAM2_KEY),
        feature_dim=512,
        pool_dim=8,
        latent_dim=256,
        hidden_dim=256,
        dropout_rate=0.1,
        spatial_hw=(4, 4),
    ):
        super().__init__()
        self.image_keys = list(image_keys)
        self.encoder = ResNet10Backbone()

        h, w = spatial_hw
        self.encoders = nn.ModuleDict()
        for key in self.image_keys:
            name = key.replace(".", "_")
            self.encoders[name] = nn.Sequential(
                nn.Identity(),  # index 0: placeholder for the shared backbone (no params)
                SpatialLearnedEmbeddings(h, w, feature_dim, pool_dim),  # index 1: .kernel
                nn.Dropout(dropout_rate),                               # index 2
                nn.Linear(feature_dim * pool_dim, latent_dim),          # index 3
                nn.LayerNorm(latent_dim),                               # index 4
                nn.Tanh(),                                              # index 5
            )

        self.classifier_head = nn.Sequential(
            nn.Linear(latent_dim * len(self.image_keys), hidden_dim),  # index 0
            nn.Dropout(dropout_rate),                                  # index 1
            nn.LayerNorm(hidden_dim),                                  # index 2
            nn.ReLU(),                                                 # index 3
            nn.Linear(hidden_dim, 1),                                  # index 4
        )

    def forward(self, images: dict[str, torch.Tensor]) -> torch.Tensor:
        """images: {cam_key: (B,3,128,128) normalized} -> logits (B,)."""
        embs = []
        for key in self.image_keys:
            name = key.replace(".", "_")
            feat = self.encoder(images[key])          # [B,512,4,4]
            embs.append(self.encoders[name](feat))    # Identity->SLE->...->Tanh -> [B,256]
        cat = torch.cat(embs, dim=-1)                 # [B, 256*ncam]
        return self.classifier_head(cat).squeeze(-1)  # [B]


# --------------------------------------------------------------------------- #
# Public wrapper — satisfies M3's SuccessClassifierProtocol.
# --------------------------------------------------------------------------- #
class SuccessClassifier:
    """Frozen ResNet10 + head; per-step success probability (head-only forward).

    Satisfies ``realhil.env.wrappers.SuccessClassifierProtocol`` (``.probability`` ->
    float). Preprocessing is byte-identical to CONTRACTS.md §2: float[0,1] CHW frames in
    (from ``obs_to_batch``), MEAN_STD-normalized here, then the frozen forward.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        device: str = "cpu",
        image_stats: dict | None = None,
    ) -> None:
        """image_stats: optional {cam_key: {"mean":[3], "std":[3]}} PER-CAMERA MEAN_STD
        normalization. Defaults to ``BANANA_CAM_STATS`` (the rig stats the classifier was
        trained/deployed with); ImageNet is used for any camera not covered."""
        ckpt = Path(checkpoint_dir)
        cfg_path = ckpt / "config.json"
        st_path = ckpt / "model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"classifier weights not found: {st_path}")
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

        image_keys = [k for k in cfg.get("input_features", {}) if k.startswith("observation.image")]
        if not image_keys:
            image_keys = [CAM1_KEY, CAM2_KEY]

        self.device = torch.device(device)
        self.image_keys = image_keys
        self.net = _RewardClassifierNet(
            image_keys=image_keys,
            pool_dim=int(cfg.get("image_embedding_pooling_dim", 8)),
            latent_dim=int(cfg.get("latent_dim", 256)),
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            dropout_rate=float(cfg.get("dropout_rate", 0.1)),
        )
        self._load_weights(st_path)
        self.net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        stats = dict(BANANA_CAM_STATS)
        if image_stats:
            stats.update(image_stats)
        self._mean, self._std = {}, {}
        for k in image_keys:
            s = stats.get(k, {"mean": IMAGENET_MEAN, "std": IMAGENET_STD})
            self._mean[k] = torch.tensor(s["mean"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
            self._std[k] = torch.tensor(s["std"], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def _load_weights(self, st_path: Path) -> None:
        from safetensors.torch import load_file

        state = load_file(str(st_path))
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        # The only tolerated gaps are param-less placeholders; anything else is a bug.
        missing = [k for k in missing if "kernel" in k or "weight" in k or "bias" in k]
        if missing or unexpected:
            raise RuntimeError(
                f"classifier state_dict mismatch.\n  missing:    {sorted(missing)}\n"
                f"  unexpected: {sorted(unexpected)}"
            )

    def _normalize(self, key: str, img: torch.Tensor) -> torch.Tensor:
        return (img.to(self.device, dtype=torch.float32) - self._mean[key]) / self._std[key]

    @torch.no_grad()
    def logits(self, obs_batch: dict) -> torch.Tensor:
        """Return raw logits (B,) for a batched obs dict (images float[0,1] CHW)."""
        images = {k: self._normalize(k, obs_batch[k]) for k in self.image_keys}
        return self.net(images)

    @torch.no_grad()
    def probabilities(self, obs_batch: dict) -> torch.Tensor:
        """Return P(success) (B,) for a batched obs dict."""
        return torch.sigmoid(self.logits(obs_batch))

    def probability(self, obs_batch: dict) -> float:
        """Return P(success) in [0,1] for ONE obs (the M3 Protocol; single-obs contract).

        Hard-asserts batch size 1 — silently returning ``probs[0]`` for a multi-frame batch
        would drop the rest and mislabel per-step reward. Use ``probabilities`` for batches.
        """
        probs = self.probabilities(obs_batch)
        probs = probs.reshape(-1)
        if probs.shape[0] != 1:
            raise ValueError(
                f"probability() is a single-obs entry point but got batch size {probs.shape[0]}; "
                "use probabilities() for batched inputs."
            )
        return float(probs[0].item())

    def and_gate(self, prob: float, grip_pos: float) -> bool:
        """success := prob > 0.7 AND grip_pos < 0.20 (§5)."""
        return prob > SUCCESS_THRESHOLD and grip_pos < GRIPPER_OPEN_MAX
