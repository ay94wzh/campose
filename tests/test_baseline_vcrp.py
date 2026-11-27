"""CPU-only tests for the Stage-II VCRP policy branch.

Run from the repo root::

    /home/zihan-wang/anaconda3/envs/know_your_camera/bin/python \
        tests/test_baseline_vcrp.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_ROOT = os.path.join(REPO_ROOT, "policy_robosuite")
if POLICY_ROOT not in sys.path:
    sys.path.insert(0, POLICY_ROOT)

from baseline_common import (  # noqa: E402
    baseline_arch_name,
    sample_target_pose,
    target_pose_rng,
)
from keypoint_common import spatial_softmax  # noqa: E402
from models.baseline import BaselineDiffusionPolicy  # noqa: E402


class FakeTeacher(nn.Module):
    def forward(self, images):
        b = images.shape[0]
        logits = torch.zeros(b, 2, 32, 32, dtype=images.dtype, device=images.device)
        logits[:, 0, 8, 8] = 4.0
        logits[:, 1, 24, 24] = 4.0
        return {"heatmaps": spatial_softmax(logits)}


def _vcrp_args(**overrides):
    base = dict(
        action_dim=7,
        lr=1e-4,
        weight_decay=1e-6,
        baseline_pool="spatial_softmax",
        recon_mode="none",
        vcrp_enabled=True,
        vcrp_weight=0.1,
        vcrp_base_channels=32,
        num_keypoints=2,
        keypoint_meta={"num_keypoints": 2},
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _policy(**overrides):
    return BaselineDiffusionPolicy(
        _vcrp_args(**overrides),
        down_dims=(32, 64),
        diffusion_step_embed_dim=32,
        num_inference_steps=2,
    )


def _batch(visibility=None):
    return {
        "image": torch.rand(1, 1, 1, 9, 256, 256),
        "proprio": torch.randn(1, 1, 7),
        "eef_hist": torch.randn(1, 1, 1, 44),
        "view_mask": torch.ones(1, 1, 1, dtype=torch.bool),
        "actions": torch.randn(1, 16, 7),
        "is_pad": torch.zeros(1, 16, dtype=torch.bool),
        "target_image": torch.rand(1, 3, 256, 256),
        "target_plucker": torch.randn(1, 6, 256, 256),
        "target_visibility": (
            torch.ones(1, 2) if visibility is None else visibility
        ),
        "target_keypoint_2d": torch.rand(1, 2, 2) * 256,
    }


def test_vcrp_loss_dict():
    try:
        import diffusers  # noqa: F401
    except ImportError:
        print("skip VCRP loss: diffusers not installed")
        return

    policy = _policy()
    teacher = FakeTeacher()
    out = policy(_batch(), teacher=teacher)
    for key in ("loss", "loss_diffusion", "loss_vcrp", "vcrp_valid_frac"):
        assert key in out, out.keys()
        assert out[key].ndim == 0 and torch.isfinite(out[key]), key
    assert torch.allclose(
        out["loss"],
        out["loss_diffusion"] + 0.1 * out["loss_vcrp"],
        atol=1e-5,
    ), (out["loss"], out["loss_diffusion"], out["loss_vcrp"])
    assert float(out["vcrp_valid_frac"]) == 1.0
    print("ok VCRP loss dict")


def test_vcrp_masks_invisible_keypoints():
    try:
        import diffusers  # noqa: F401
    except ImportError:
        print("skip VCRP masking: diffusers not installed")
        return

    policy = _policy()
    teacher = FakeTeacher()
    out = policy(_batch(visibility=torch.zeros(1, 2)), teacher=teacher)
    assert float(out["loss_vcrp"].detach()) == 0.0, out["loss_vcrp"]
    assert float(out["vcrp_valid_frac"]) == 0.0
    print("ok VCRP visibility mask")


def test_vcrp_inference_unchanged():
    try:
        import diffusers  # noqa: F401
    except ImportError:
        print("skip VCRP inference: diffusers not installed")
        return

    policy = _policy().eval()
    teacher = FakeTeacher()

    def _boom(*args, **kwargs):
        raise AssertionError("VCRP branch called during inference")

    policy.vcrp_decoder.forward = _boom
    teacher.forward = _boom
    data = _batch()
    for key in (
        "actions",
        "is_pad",
        "target_image",
        "target_plucker",
        "target_visibility",
        "target_keypoint_2d",
    ):
        data.pop(key)
    with torch.no_grad():
        actions = policy(data)
    assert actions.shape == (1, 8, 7), actions.shape
    assert torch.isfinite(actions).all()
    print("ok VCRP inference unchanged")


def test_vcrp_arch_marker():
    marker = baseline_arch_name(
        "spatial_softmax",
        "none",
        True,
        "resnet18_gn_rgb_m2_32x32_v1",
    )
    assert marker.endswith("_vcrp_resnet18_gn_rgb_m2_32x32_v1"), marker
    assert baseline_arch_name("spatial_softmax", "none") == (
        "spatial_softmax_nobs1_proprio7_v1"
    )
    try:
        baseline_arch_name("spatial_softmax", "z_only", True)
    except ValueError:
        pass
    else:
        raise AssertionError("VCRP+recon should be rejected")
    print("ok VCRP arch marker")


def test_epoch_target_pose():
    default = np.eye(4, dtype=np.float32)
    default[:3, 3] = [0.1, -0.2, 0.3]
    p_e0_a = sample_target_pose(default, target_pose_rng(0, 7, 0))
    p_e0_b = sample_target_pose(default, target_pose_rng(0, 7, 0))
    p_e1 = sample_target_pose(default, target_pose_rng(0, 7, 1))
    assert np.allclose(p_e0_a, p_e0_b)
    assert not np.allclose(p_e0_a, p_e1)
    # NumPy SeedSequence treats trailing zeros as padding, so epoch 0 matches
    # the legacy two-entry sequence; later epochs must differ.
    p_legacy = sample_target_pose(default, target_pose_rng(0, 7))
    assert np.allclose(p_legacy, p_e0_a)
    print("ok epoch-aware target pose RNG")


def test_old_checkpoint_compat():
    try:
        import diffusers  # noqa: F401
    except ImportError:
        print("skip old checkpoint compat: diffusers not installed")
        return

    args = SimpleNamespace(
        action_dim=7,
        lr=1e-4,
        weight_decay=1e-6,
        baseline_pool="spatial_softmax",
    )
    source = BaselineDiffusionPolicy(
        args, down_dims=(32, 64), diffusion_step_embed_dim=32, num_inference_steps=2
    )
    target = BaselineDiffusionPolicy(
        args, down_dims=(32, 64), diffusion_step_embed_dim=32, num_inference_steps=2
    )
    assert not any(k.startswith("vcrp_decoder.") for k in source.state_dict())
    target.load_state_dict(source.state_dict())
    print("ok old checkpoint compatibility")


if __name__ == "__main__":
    test_vcrp_loss_dict()
    test_vcrp_masks_invisible_keypoints()
    test_vcrp_inference_unchanged()
    test_vcrp_arch_marker()
    test_epoch_target_pose()
    test_old_checkpoint_compat()
    print("all baseline VCRP tests passed")
