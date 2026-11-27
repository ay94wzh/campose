"""CPU-only tests for the Stage-I/II keypoint models.

Run from the repo root::

    /home/zihan-wang/anaconda3/envs/know_your_camera/bin/python \
        tests/test_keypoint_model.py
"""
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_ROOT = os.path.join(REPO_ROOT, "policy_robosuite")
if POLICY_ROOT not in sys.path:
    sys.path.insert(0, POLICY_ROOT)

from models.keypoint import KeypointDecoder, KeypointEncoder  # noqa: E402


def test_encoder_shapes():
    model = KeypointEncoder(num_keypoints=2).eval()
    assert model.arch == "resnet18_gn_rgb_m2_32x32_v1"
    x = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    assert out["logits"].shape == (2, 2, 32, 32), out["logits"].shape
    assert out["heatmaps"].shape == (2, 2, 32, 32)
    assert out["xy"].shape == (2, 2, 2)
    assert torch.allclose(
        out["heatmaps"].sum(dim=(-2, -1)),
        torch.ones(2, 2),
        atol=1e-5,
    )
    assert torch.isfinite(out["xy"]).all()
    assert (out["xy"] >= 0).all() and (out["xy"] <= 31).all()
    assert out["xy_pixels"].shape == (2, 2, 2)
    assert torch.allclose(
        out["xy_pixels"], (out["xy"] + 0.5) * 8.0, atol=1e-5
    )
    print("ok keypoint encoder shapes")


def test_encoder_validation():
    model = KeypointEncoder(num_keypoints=2).eval()
    for bad in (
        torch.rand(1, 1, 256, 256),
        torch.rand(1, 3, 128, 128),
        torch.rand(3, 256, 256),
    ):
        try:
            with torch.no_grad():
                model(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"encoder accepted input {tuple(bad.shape)}")
    print("ok keypoint encoder validation")


def test_encoder_cpu_autocast():
    model = KeypointEncoder(num_keypoints=2).eval()
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x)
    assert out["heatmaps"].shape == (1, 2, 32, 32)
    assert torch.isfinite(out["heatmaps"].float()).all()
    print("ok keypoint encoder CPU autocast")


def test_decoder_shapes():
    model = KeypointDecoder(num_keypoints=2, base_channels=32).eval()
    z = torch.randn(2, 512)
    plucker = torch.randn(2, 6, 256, 256)
    with torch.no_grad():
        out = model(z, plucker)
    assert out["logits"].shape == (2, 2, 32, 32), out["logits"].shape
    assert out["heatmaps"].shape == (2, 2, 32, 32)
    assert out["xy"].shape == (2, 2, 2)
    assert torch.allclose(
        out["heatmaps"].sum(dim=(-2, -1)),
        torch.ones(2, 2),
        atol=1e-5,
    )
    assert model.arch.startswith("plucker_pyramid_m2_")
    print("ok keypoint decoder shapes")


def test_decoder_validation():
    model = KeypointDecoder(num_keypoints=2, base_channels=32).eval()
    z = torch.randn(1, 512)
    plucker = torch.randn(1, 6, 256, 256)
    for bad_z, bad_p in (
        (torch.randn(1, 511), plucker),
        (z, torch.randn(1, 6, 128, 128)),
        (z, torch.randn(2, 6, 256, 256)),
    ):
        try:
            with torch.no_grad():
                model(bad_z, bad_p)
        except ValueError:
            pass
        else:
            raise AssertionError("decoder accepted invalid shapes")
    print("ok keypoint decoder validation")


if __name__ == "__main__":
    assert "robosuite" not in sys.modules, "keypoint model tests must not import robosuite"
    test_encoder_shapes()
    test_encoder_validation()
    test_encoder_cpu_autocast()
    test_decoder_shapes()
    test_decoder_validation()
    print("all keypoint model tests passed")
