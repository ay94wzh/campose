"""CPU-only smoke test for the Stage-I supervised + multi-view loss.

Run from the repo root::

    /home/zihan-wang/anaconda3/envs/know_your_camera/bin/python \
        tests/test_keypoint_loss.py
"""
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_ROOT = os.path.join(REPO_ROOT, "policy_robosuite")
if POLICY_ROOT not in sys.path:
    sys.path.insert(0, POLICY_ROOT)

from keypoint_common import project_world_to_image  # noqa: E402
from models.keypoint import KeypointEncoder  # noqa: E402
from train_keypoint import compute_stage1_loss  # noqa: E402


def _look_at(eye, target, up=np.array([0.0, 0.0, 1.0])):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    up2 = np.cross(right, forward)
    T = np.eye(4)
    T[:3, 0] = right
    T[:3, 1] = up2
    T[:3, 2] = -forward
    T[:3, 3] = eye
    return T.astype(np.float32)


def _batch(visibility=None):
    cams = np.stack(
        [
            _look_at([1.0, 0.0, 1.0], [0, 0, 0.8]),
            _look_at([-1.0, 0.0, 1.0], [0, 0, 0.8]),
            _look_at([0.0, 1.0, 1.0], [0, 0, 0.8]),
            _look_at([0.0, -1.0, 1.0], [0, 0, 0.8]),
        ]
    )
    K = torch.tensor(
        [[200.0, 0.0, 128.0], [0.0, 200.0, 128.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    points = np.array(
        [[0.05, -0.02, 0.85], [-0.04, 0.03, 0.79]], dtype=np.float32
    )
    keypoints = []
    for T in cams:
        row = []
        for point in points:
            uv, _, valid = project_world_to_image(
                point, K, torch.tensor(T, dtype=torch.float32)
            )
            assert bool(valid)
            row.append(uv)
        keypoints.append(torch.stack(row))
    kp2d = torch.stack(keypoints).unsqueeze(0)  # (1, V, M, 2)
    b, v, m = kp2d.shape[:3]
    return {
        "images": torch.rand(b, v, 3, 256, 256),
        "intrinsics": K.unsqueeze(0).unsqueeze(0).repeat(b, v, 1, 1),
        "c2w": torch.tensor(cams).unsqueeze(0).repeat(b, 1, 1, 1),
        "keypoints_2d": kp2d,
        "visibility": (
            torch.ones(b, v, m) if visibility is None else visibility
        ),
    }


def test_stage1_loss_and_backward():
    torch.manual_seed(0)
    model = KeypointEncoder(num_keypoints=2)
    losses = compute_stage1_loss(
        model,
        _batch(),
        lambda_sup=1.0,
        lambda_mv=0.1,
        sigma=2.0,
        huber_delta=5.0,
        min_tri_angle=3.0,
        min_depth=1e-3,
        max_depth=10.0,
    )
    for key in (
        "loss",
        "loss_sup",
        "loss_mv",
        "vis_frac",
        "tri_valid_frac",
        "pck5",
    ):
        assert key in losses, losses.keys()
        assert torch.isfinite(losses[key]).all(), (key, losses[key])
    assert float(losses["tri_valid_frac"]) == 1.0
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    print("ok Stage-I loss / backward")


def test_stage1_loss_invisible():
    torch.manual_seed(0)
    model = KeypointEncoder(num_keypoints=2)
    batch = _batch(visibility=torch.zeros(1, 4, 2))
    losses = compute_stage1_loss(
        model,
        batch,
        lambda_sup=1.0,
        lambda_mv=0.1,
        sigma=2.0,
        huber_delta=5.0,
        min_tri_angle=3.0,
        min_depth=1e-3,
        max_depth=10.0,
    )
    assert float(losses["loss_sup"].detach()) == 0.0
    assert float(losses["loss_mv"].detach()) == 0.0
    assert float(losses["loss"].detach()) == 0.0
    losses["loss"].backward()
    print("ok Stage-I invisible-keypoint masking")


if __name__ == "__main__":
    test_stage1_loss_and_backward()
    test_stage1_loss_invisible()
    print("all Stage-I loss tests passed")
