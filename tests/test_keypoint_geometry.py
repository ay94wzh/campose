"""CPU-only tests for the shared keypoint geometry layer.

Run from the repo root::

    /home/zihan-wang/anaconda3/envs/know_your_camera/bin/python \
        tests/test_keypoint_geometry.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_ROOT = os.path.join(REPO_ROOT, "policy_robosuite")
if POLICY_ROOT not in sys.path:
    sys.path.insert(0, POLICY_ROOT)

from cam_embedding import PluckerEmbedder  # noqa: E402
from keypoint_common import (  # noqa: E402
    gaussian_heatmap,
    geom_ids_for_body_subtree,
    heatmap_to_pixel,
    huber_reprojection_loss,
    make_projection_matrix,
    pixel_to_heatmap,
    project_world_to_image,
    reproject,
    segmentation_target_ids,
    soft_argmax,
    triangulate_dlt,
    visibility_from_segmentation,
)


def _intrinsics(f=200.0, cx=128.0, cy=128.0):
    return torch.tensor(
        [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=torch.float64
    )


def _c2w(eye, target=None, up=(0.0, 0.0, 1.0), euler=None):
    if euler is not None:
        R = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
    elif target is not None:
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        forward = target - eye
        forward = forward / np.linalg.norm(forward)
        up = np.asarray(up, dtype=np.float64)
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up2 = np.cross(right, forward)
        R = np.stack([right, up2, -forward], axis=1)
    else:
        R = np.eye(3)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = eye
    return T


def test_projection_plucker_roundtrip():
    K = _intrinsics()
    c2w = _c2w(
        [0.3, -0.2, 1.4],
        euler=[20.0, -30.0, 10.0],
    )
    embedder = PluckerEmbedder(img_size=256, device="cpu")
    out = embedder(K.unsqueeze(0).float(), torch.as_tensor(c2w).float().unsqueeze(0))
    origins = out["origins"][0].double()
    viewdirs = out["viewdirs"][0].double()

    for row, col in [(0, 0), (127, 127), (255, 255), (64, 192)]:
        for t in (0.2, 0.7, 2.0):
            X = origins[row, col] + t * viewdirs[row, col]
            uv, depth, valid = project_world_to_image(X, K, c2w)
            assert bool(valid), (row, col, t, float(depth))
            expected = torch.tensor([col + 0.5, row + 0.5], dtype=torch.float64)
            assert torch.allclose(uv, expected, atol=1e-4), (
                row,
                col,
                t,
                uv,
                expected,
            )
    print("ok projection <-> Plucker round-trip")


def test_projection_matrix():
    K = _intrinsics()
    c2w = _c2w([0.1, 0.2, 1.3], euler=[5.0, 15.0, -10.0])
    P = make_projection_matrix(K, c2w)
    rng = np.random.default_rng(0)
    for _ in range(10):
        X = torch.tensor(rng.uniform(-0.5, 0.5, size=3), dtype=torch.float64)
        X[2] += 0.2
        uv, depth, valid = project_world_to_image(X, K, c2w)
        if not bool(valid):
            continue
        X_h = torch.cat([X, torch.ones(1, dtype=X.dtype)], dim=0)
        q_h = P @ X_h
        q = q_h[:2] / q_h[2]
        assert torch.allclose(q, uv, atol=1e-5), (q, uv, depth)
    print("ok projection matrix")


def test_triangulation():
    K = _intrinsics()
    c2ws = np.stack(
        [
            _c2w([1.0, 0.0, 1.0], target=[0.0, 0.0, 0.8]),
            _c2w([-1.0, 0.0, 1.0], target=[0.0, 0.0, 0.8]),
            _c2w([0.0, 1.0, 1.0], target=[0.0, 0.0, 0.8]),
            _c2w([0.0, -1.0, 1.0], target=[0.0, 0.0, 0.8]),
        ]
    )
    points = np.array([[0.05, -0.02, 0.85], [-0.04, 0.03, 0.79]])
    uv = []
    for c2w in c2ws:
        cam_uv = []
        for point in points:
            p, depth, valid = project_world_to_image(point, K, c2w)
            assert bool(valid)
            cam_uv.append(p)
        uv.append(torch.stack(cam_uv))
    q = torch.stack(uv)  # (V, M, 2)
    vis = torch.ones(q.shape[:2], dtype=torch.float64)
    P = make_projection_matrix(
        K.expand(q.shape[0], 3, 3).clone(), torch.as_tensor(c2ws)
    )
    X, valid = triangulate_dlt(
        P.unsqueeze(0), q.unsqueeze(0), vis.unsqueeze(0), min_angle_deg=3.0
    )
    assert valid.all(), valid
    assert torch.allclose(
        X[0].double(), torch.as_tensor(points, dtype=torch.float64), atol=1e-4
    ), (X, points)

    # Mask one view: still triangulates from the remaining three.
    vis2 = vis.clone()
    vis2[1] = 0.0
    X2, valid2 = triangulate_dlt(
        P.unsqueeze(0), q.unsqueeze(0), vis2.unsqueeze(0), min_angle_deg=3.0
    )
    assert valid2.all(), valid2
    assert torch.allclose(X2[0].double(), X[0].double(), atol=1e-4)

    # All invisible -> invalid.
    X3, valid3 = triangulate_dlt(
        P.unsqueeze(0),
        q.unsqueeze(0),
        torch.zeros_like(vis).unsqueeze(0),
    )
    assert not valid3.any()
    assert torch.allclose(X3, torch.zeros_like(X3))

    # Identical camera -> no triangulation angle -> invalid.
    P_same = P[:1].repeat(4, 1, 1)
    X4, valid4 = triangulate_dlt(
        P_same.unsqueeze(0), q.unsqueeze(0), vis.unsqueeze(0)
    )
    assert not valid4.any(), valid4

    q_hat, _ = reproject(P.unsqueeze(0), X)
    loss, n = huber_reprojection_loss(
        q.unsqueeze(0), q_hat, vis.unsqueeze(0), valid
    )
    assert float(loss) < 1e-8 and int(n) == int(vis.sum())
    print("ok triangulation / reprojection")


def test_heatmap_soft_argmax():
    xy = torch.tensor(
        [[[10.3, 15.7], [20.0, 25.0]]], dtype=torch.float64
    )  # (B=1, M=2, 2); away from the truncating borders
    H = gaussian_heatmap(xy, out_size=32, sigma=2.0)
    assert H.shape == (1, 2, 32, 32)
    assert torch.allclose(H.sum(dim=(-2, -1)), torch.ones(1, 2, dtype=H.dtype))
    recovered = soft_argmax(H)
    # The Gaussian is truncated by the 32x32 grid; allow a small boundary shift.
    assert torch.allclose(recovered, xy, atol=1e-2), (recovered, xy)

    uv = heatmap_to_pixel(xy, image_size=256, heatmap_size=32)
    back = pixel_to_heatmap(uv, image_size=256, heatmap_size=32)
    assert torch.allclose(back, xy, atol=1e-6), (back, xy)

    mask = torch.tensor([[1.0, 0.0]])
    H_masked = gaussian_heatmap(xy, out_size=32, sigma=2.0, valid=mask)
    assert float(H_masked[0, 1].sum()) == 0.0
    print("ok Gaussian heatmaps / soft-argmax")


def test_visibility_and_geom_ids():
    seg = np.zeros((10, 10), dtype=np.int64)
    seg[4:7, 4:7] = 7
    assert visibility_from_segmentation(seg, (5.0, 5.0), {7}, radius=0)
    assert visibility_from_segmentation(seg, (4.2, 4.2), {7}, radius=1)
    assert not visibility_from_segmentation(seg, (0.0, 0.0), {7}, radius=1)
    assert not visibility_from_segmentation(seg, (5.0, 5.0), {8}, radius=0)
    assert not visibility_from_segmentation(seg, (-1.0, 5.0), {7}, radius=1)
    # 1-based ids.
    seg1 = seg + 1
    assert not visibility_from_segmentation(seg1, (5.0, 5.0), {7}, radius=0)
    assert visibility_from_segmentation(
        seg1, (5.0, 5.0), {7}, radius=0, id_offset=1
    )

    model = SimpleNamespace(
        nbody=4,
        body_parentid=np.array([0, 0, 1, 2]),
        geom_bodyid=np.array([0, 1, 2, 3, 3]),
    )
    assert geom_ids_for_body_subtree(model, 0) == {0, 1, 2, 3, 4}
    assert geom_ids_for_body_subtree(model, 1) == {1, 2, 3, 4}
    assert geom_ids_for_body_subtree(model, 3) == {3, 4}
    assert segmentation_target_ids({1, 3}, model, "geom") == {1, 3}
    assert segmentation_target_ids({1, 3}, model, "body") == {1, 3}
    assert segmentation_target_ids({0, 4}, model, "body") == {0, 3}
    try:
        segmentation_target_ids({1}, model, "bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid segmentation id space accepted")
    print("ok visibility / geom subtree")


if __name__ == "__main__":
    test_projection_plucker_roundtrip()
    test_projection_matrix()
    test_triangulation()
    test_heatmap_soft_argmax()
    test_visibility_and_geom_ids()
    print("all keypoint geometry tests passed")
