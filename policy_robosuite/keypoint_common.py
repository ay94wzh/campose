"""Shared geometry and heatmap helpers for the S3K-inspired keypoint branch.

This module is deliberately free of ``robosuite``, ``diffusers`` and
``wandb`` imports so the CPU tests can exercise the geometry without a
simulator.  It contains:

* the projection convention that matches ``cam_embedding.PluckerEmbedder``;
* heatmap/soft-argmax utilities (32x32 keypoint grids over 256x256 images);
* a batched, differentiable weighted-DLT triangulator;
* segmentation-based visibility helpers;
* task keypoint definitions (object centre + gripper centre).

Conventions
-----------
``PluckerEmbedder`` defines the camera ray for a continuous pixel-centre
coordinate ``(u, v)`` as::

    d_cam = [(u - cx + 0.5) / fx, -(v - cy + 0.5) / fy, -1]

with ``u = col + 0.5`` and ``v = row + 0.5``.  The matching projection of a
world point is therefore::

    X_c = R^T (X_w - C),  depth = -X_c.z
    u = fx * X_c.x / depth + cx - 0.5
    v = -fy * X_c.y / depth + cy - 0.5

A 32x32 heatmap cell ``c`` covers an 8x8 pixel block, so its centre is
``u_cont = 8c + 4``.  This mapping is used consistently for Gaussian targets,
soft-argmax coordinates and triangulation.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from baseline_common import find_eef_site_id

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
KEYPOINT_NAMES: Tuple[str, str] = ("object_center", "gripper_center")
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
KEYPOINT_IMAGE_SIZE = 256
KEYPOINT_HEATMAP_SIZE = 32
KEYPOINT_GAUSSIAN_SIGMA = 2.0
KEYPOINT_HUBER_DELTA_PX = 5.0
KEYPOINT_MIN_TRI_ANGLE_DEG = 3.0
KEYPOINT_MIN_DEPTH = 1e-3
KEYPOINT_MAX_DEPTH = 10.0


# ---------------------------------------------------------------------------
# Projection / camera helpers
# ---------------------------------------------------------------------------
def _as_tensor(value, dtype=None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value if dtype is None else value.to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype or torch.float64)


def _promote(*tensors: torch.Tensor):
    """Promote tensors to a common dtype (handles numpy/torch mixing)."""
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    return tuple(tensor.to(dtype=dtype) for tensor in tensors)


def make_projection_matrix(K, c2w) -> torch.Tensor:
    """Return a 3x4 projection matrix compatible with the Plücker convention.

    ``K`` is ``(..., 3, 3)`` and ``c2w`` is ``(..., 4, 4)``.  The returned
    matrix has third row equal to the *positive* camera depth, so
    ``q = (P1 X / P3 X, P2 X / P3 X)`` and ``P3 X > 0`` in front of the camera.
    """
    K, c2w = _promote(_as_tensor(K), _as_tensor(c2w))
    if K.shape[-2:] != (3, 3):
        raise ValueError(f"K must be (..., 3, 3), got {tuple(K.shape)}")
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"c2w must be (..., 4, 4), got {tuple(c2w.shape)}")

    R = c2w[..., :3, :3]
    C = c2w[..., :3, 3]
    Rt = R.transpose(-1, -2)
    t = -(Rt @ C.unsqueeze(-1)).squeeze(-1)

    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]

    K_gl = torch.zeros(K.shape[:-2] + (3, 3), dtype=K.dtype, device=K.device)
    K_gl[..., 0, 0] = fx
    K_gl[..., 1, 1] = -fy
    K_gl[..., 0, 2] = -(cx - 0.5)
    K_gl[..., 1, 2] = -(cy - 0.5)
    K_gl[..., 2, 2] = -1.0

    Rt_aug = torch.cat([Rt, t.unsqueeze(-1)], dim=-1)  # (..., 3, 4)
    return K_gl @ Rt_aug


def project_world_to_image(X_w, K, c2w):
    """Project world points into continuous pixel-centre coordinates.

    Args:
        X_w: ``(..., 3)`` or ``(3,)`` world points.
        K: ``(3, 3)`` or ``(..., 3, 3)`` intrinsics.
        c2w: ``(4, 4)`` or ``(..., 4, 4)`` camera-to-world matrices.

    Returns:
        ``(uv, depth, valid)`` where ``uv`` has shape ``(..., 2)`` and
        ``valid`` is a bool tensor.  ``depth = -X_c.z``.
    """
    X_w, K, c2w = _promote(
        _as_tensor(X_w), _as_tensor(K), _as_tensor(c2w)
    )
    if X_w.shape[-1] != 3:
        raise ValueError(f"X_w must be (..., 3), got {tuple(X_w.shape)}")

    R = c2w[..., :3, :3]
    C = c2w[..., :3, 3]
    # Broadcast a single camera against a batch of points when needed.
    X_c = torch.einsum("...ij,...j->...i", R.transpose(-1, -2), X_w - C)
    depth = -X_c[..., 2]

    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]
    u = fx * X_c[..., 0] / depth + cx - 0.5
    v = -fy * X_c[..., 1] / depth + cy - 0.5
    uv = torch.stack([u, v], dim=-1)
    valid = torch.isfinite(uv).all(dim=-1) & (depth > 0)
    return uv, depth, valid


def project_world_to_image_np(X_w, K, c2w) -> Tuple[np.ndarray, float, bool]:
    """Numpy wrapper around :func:`project_world_to_image` for one point."""
    uv, depth, valid = project_world_to_image(X_w, K, c2w)
    return uv.detach().cpu().numpy(), float(depth), bool(valid)


def camera_rays(u, v, K, c2w):
    """Return ``(origin, unit_dir)`` for continuous pixel coordinates."""
    K, c2w, u, v = _promote(
        _as_tensor(K), _as_tensor(c2w), _as_tensor(u), _as_tensor(v)
    )
    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]
    d_cam = torch.stack(
        [
            (u - cx + 0.5) / fx,
            -(v - cy + 0.5) / fy,
            -torch.ones_like(u),
        ],
        dim=-1,
    )
    R = c2w[..., :3, :3]
    C = c2w[..., :3, 3]
    d_world = torch.einsum("...ij,...j->...i", R, d_cam)
    d_world = d_world / d_world.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return C, d_world


# ---------------------------------------------------------------------------
# Heatmaps / soft-argmax
# ---------------------------------------------------------------------------
def spatial_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Normalise the last two dimensions of ``(..., H, W)`` logits."""
    return F.softmax(logits.flatten(-2), dim=-1).reshape_as(logits)


def soft_argmax(heatmaps: torch.Tensor) -> torch.Tensor:
    """Expected ``(x, y)`` cell coordinates of a normalised heatmap.

    Args:
        heatmaps: ``(..., H, W)`` non-negative maps that sum to one over the
            last two dimensions.

    Returns:
        ``(..., 2)`` with ``x`` in ``[0, W-1]`` and ``y`` in ``[0, H-1]``.
    """
    if heatmaps.ndim < 2:
        raise ValueError("heatmaps must have at least two dimensions")
    h, w = heatmaps.shape[-2:]
    weights = heatmaps
    if not torch.allclose(
        weights.sum(dim=(-2, -1)),
        torch.ones_like(weights.sum(dim=(-2, -1))),
        atol=1e-3,
    ):
        # Be forgiving: callers sometimes pass unnormalised logits by mistake.
        weights = spatial_softmax(heatmaps)
    xs = torch.arange(w, dtype=heatmaps.dtype, device=heatmaps.device)
    ys = torch.arange(h, dtype=heatmaps.dtype, device=heatmaps.device)
    x = (weights.sum(dim=-2) * xs).sum(dim=-1)
    y = (weights.sum(dim=-1) * ys).sum(dim=-1)
    return torch.stack([x, y], dim=-1)


def heatmap_to_pixel(
    xy: torch.Tensor,
    image_size: int = KEYPOINT_IMAGE_SIZE,
    heatmap_size: int = KEYPOINT_HEATMAP_SIZE,
) -> torch.Tensor:
    """Map heatmap cell coordinates to continuous pixel-centre coordinates."""
    if heatmap_size <= 0 or image_size <= 0:
        raise ValueError("image_size and heatmap_size must be positive")
    scale = float(image_size) / float(heatmap_size)
    return (xy + 0.5) * scale


def pixel_to_heatmap(
    uv: torch.Tensor,
    image_size: int = KEYPOINT_IMAGE_SIZE,
    heatmap_size: int = KEYPOINT_HEATMAP_SIZE,
) -> torch.Tensor:
    """Inverse of :func:`heatmap_to_pixel`."""
    scale = float(image_size) / float(heatmap_size)
    return uv / scale - 0.5


def gaussian_heatmap(
    xy_cells: torch.Tensor,
    out_size: int = KEYPOINT_HEATMAP_SIZE,
    sigma: float = KEYPOINT_GAUSSIAN_SIGMA,
    valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalised isotropic Gaussian heatmaps centred at ``xy_cells``.

    Args:
        xy_cells: ``(..., 2)`` coordinates in heatmap-cell units.
        out_size: square heatmap resolution.
        sigma: Gaussian standard deviation in cells.
        valid: optional ``(...)`` mask; invalid maps are zeroed and not
            renormalised (so they contribute nothing to a masked loss).

    Returns:
        ``(..., out_size, out_size)`` float maps summing to one per valid
        keypoint.
    """
    if xy_cells.shape[-1] != 2:
        raise ValueError(f"xy_cells must be (..., 2), got {tuple(xy_cells.shape)}")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    device = xy_cells.device
    dtype = xy_cells.dtype
    gx = torch.arange(out_size, dtype=dtype, device=device)
    gy = torch.arange(out_size, dtype=dtype, device=device)
    dx = gx.view(1, 1, 1, out_size) - xy_cells[..., 0].unsqueeze(-1).unsqueeze(-1)
    dy = gy.view(1, 1, out_size, 1) - xy_cells[..., 1].unsqueeze(-1).unsqueeze(-1)
    heat = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
    if valid is not None:
        if valid.shape != xy_cells.shape[:-1]:
            raise ValueError(
                f"valid shape {tuple(valid.shape)} does not match "
                f"xy_cells {tuple(xy_cells.shape[:-1])}"
            )
        heat = heat * valid.to(dtype).unsqueeze(-1).unsqueeze(-1)
    denom = heat.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    return heat / denom


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------
def _camera_centers_from_P(P: torch.Tensor) -> torch.Tensor:
    """Recover camera centres from ``(..., 3, 4)`` projection matrices."""
    M = P[..., :3, :3]
    p4 = P[..., :3, 3]
    return -torch.linalg.solve(M, p4.unsqueeze(-1)).squeeze(-1)


def triangulate_dlt(
    P: torch.Tensor,
    q: torch.Tensor,
    vis: torch.Tensor,
    min_angle_deg: float = KEYPOINT_MIN_TRI_ANGLE_DEG,
    min_depth: float = KEYPOINT_MIN_DEPTH,
    max_depth: float = KEYPOINT_MAX_DEPTH,
    eps: float = 1e-8,
):
    """Weighted-DLT triangulation for ``B`` samples and ``M`` keypoints.

    Args:
        P: ``(B, V, 3, 4)`` projection matrices (see
            :func:`make_projection_matrix`).
        q: ``(B, V, M, 2)`` predicted 2D points in continuous pixel coords.
        vis: ``(B, V, M)`` visibility weights/mask.

    Returns:
        ``(X, valid)`` with ``X`` of shape ``(B, M, 3)`` and ``valid`` of
        shape ``(B, M)``.  Invalid samples have ``X = 0``.
    """
    if P.ndim != 4 or P.shape[-2:] != (3, 4):
        raise ValueError(f"P must be (B, V, 3, 4), got {tuple(P.shape)}")
    if q.ndim != 4 or q.shape[-1] != 2:
        raise ValueError(f"q must be (B, V, M, 2), got {tuple(q.shape)}")
    if vis.shape != q.shape[:-1]:
        raise ValueError(
            f"vis must be {tuple(q.shape[:-1])}, got {tuple(vis.shape)}"
        )
    b, v, m = q.shape[:3]
    if P.shape[:2] != (b, v):
        raise ValueError(
            f"P batch/views {tuple(P.shape[:2])} do not match q {(b, v)}"
        )

    P1 = P[..., 0, :]  # (B,V,4)
    P2 = P[..., 1, :]
    P3 = P[..., 2, :]
    vis_f = vis.to(q.dtype).clamp_min(0.0)
    weight = vis_f.sqrt().unsqueeze(-1)  # (B,V,M,1)

    row_u = q[..., 0].unsqueeze(-1) * P3[:, :, None, :] - P1[:, :, None, :]
    row_v = q[..., 1].unsqueeze(-1) * P3[:, :, None, :] - P2[:, :, None, :]
    row_u = row_u * weight
    row_v = row_v * weight
    A = torch.stack([row_u, row_v], dim=2)  # (B,V,2,M,4)
    A = A.permute(0, 3, 1, 2, 4).reshape(b, m, 2 * v, 4)

    AtA = A.transpose(-1, -2) @ A  # (B,M,4,4)
    eye = torch.eye(4, dtype=AtA.dtype, device=AtA.device)
    # DLT rows scale with the focal length and pixel coordinates, so the old
    # absolute 1e-8 jitter is negligible for the ~1e6 entries this matrix
    # typically has.  Use a scale-aware jitter; otherwise eigh can fail on
    # early, near-degenerate predictions.
    diag_scale = AtA.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1)
    diag_scale = diag_scale.clamp_min(1.0)
    AtA = AtA + (diag_scale * 1e-6)[..., None, None] * eye

    def _safe_eigh(matrix):
        try:
            return torch.linalg.eigh(matrix)[1]
        except RuntimeError:
            pass
        # A single ill-conditioned element aborts the batched decomposition.
        # Retry per element with a stronger jitter and leave only genuinely
        # degenerate elements at zero (they are masked by ``valid`` below).
        flat = matrix.reshape(-1, 4, 4)
        flat_scale = diag_scale.reshape(-1)
        vecs = torch.zeros_like(flat)
        for i in range(flat.shape[0]):
            jitter = flat_scale[i].clamp_min(1.0) * 1e-3
            try:
                vecs[i] = torch.linalg.eigh(flat[i] + jitter * eye)[1]
            except RuntimeError:
                pass
        return vecs.reshape(matrix.shape)

    eigvecs = _safe_eigh(AtA)
    X_h = eigvecs[..., 0]  # (B,M,4)

    # The eigenvector is defined only up to sign; choose w > 0 so the
    # homogeneous depth P3 @ X_h has the physical sign.
    w = X_h[..., 3]
    sign = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    X_h = X_h * sign.unsqueeze(-1)
    w = X_h[..., 3]
    valid_w = w.abs() > eps
    safe_w = torch.where(valid_w, w, torch.ones_like(w))
    X = X_h[..., :3] / safe_w.unsqueeze(-1)
    X = torch.where(valid_w.unsqueeze(-1), X, torch.zeros_like(X))
    X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    vis_bool = vis > 0.5
    depth = torch.einsum("bvk,bmk->bvm", P3, X_h)  # (B,V,M)
    depth_ok = (~vis_bool) | (
        (depth > min_depth) & (depth < max_depth)
    )
    valid = (
        valid_w
        & (vis_bool.sum(dim=1) >= 2)
        & depth_ok.all(dim=1)
        & torch.isfinite(X).all(dim=-1)
        & (X.norm(dim=-1) < 1e4)
    )

    # Triangulation angle: maximum pairwise angle between visible rays.
    C = _camera_centers_from_P(P)  # (B,V,3)
    rays = X[:, :, None, :] - C[:, None, :, :]  # (B,M,V,3)
    norm = rays.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit = rays / norm
    cos = torch.einsum("bmvk,bmwk->bmvw", unit, unit).clamp(-1.0, 1.0)
    cos = cos.permute(0, 2, 3, 1)  # (B,V,V,M)
    pair_vis = vis_bool.unsqueeze(2) & vis_bool.unsqueeze(1)  # (B,V,V,M)
    eye_v = torch.eye(v, dtype=torch.bool, device=vis.device).view(1, v, v, 1)
    pair_vis = pair_vis & (~eye_v)
    angles = torch.acos(cos)
    angles = torch.where(pair_vis, angles, torch.zeros_like(angles))
    max_angle = angles.amax(dim=(1, 2))  # (B,M)
    valid = valid & (max_angle >= float(np.deg2rad(min_angle_deg)))

    return X, valid


def reproject(P: torch.Tensor, X: torch.Tensor, eps: float = 1e-8):
    """Project ``(B,M,3)`` points through ``(B,V,3,4)`` matrices.

    Returns ``(q_hat, depth)`` with shapes ``(B,V,M,2)`` and ``(B,V,M)``.
    """
    if P.ndim != 4 or P.shape[-2:] != (3, 4):
        raise ValueError(f"P must be (B, V, 3, 4), got {tuple(P.shape)}")
    if X.ndim != 3 or X.shape[-1] != 3:
        raise ValueError(f"X must be (B, M, 3), got {tuple(X.shape)}")
    b, m = X.shape[:2]
    if P.shape[0] != b:
        raise ValueError(f"P batch {P.shape[0]} does not match X batch {b}")
    X_h = torch.cat([X, torch.ones_like(X[..., :1])], dim=-1)  # (B,M,4)
    q_h = torch.einsum("bvkj,bmj->bvmk", P, X_h)  # (B,V,M,3)
    depth = q_h[..., 2]
    q = q_h[..., :2] / depth.clamp_min(eps).unsqueeze(-1)
    return q, depth


def huber_reprojection_loss(
    q: torch.Tensor,
    q_hat: torch.Tensor,
    vis: torch.Tensor,
    valid: torch.Tensor,
    delta: float = KEYPOINT_HUBER_DELTA_PX,
    eps: float = 1e-8,
):
    """Visibility-weighted Huber loss over reprojection errors.

    Returns ``(loss, n_valid)``.  Error units are pixels.
    """
    if q.shape != q_hat.shape:
        raise ValueError(
            f"q shape {tuple(q.shape)} does not match q_hat {tuple(q_hat.shape)}"
        )
    err = (q - q_hat).norm(dim=-1)  # (B,V,M)
    abs_err = err.abs()
    huber = torch.where(
        abs_err <= delta,
        0.5 * err * err,
        delta * (abs_err - 0.5 * delta),
    )
    mask = (vis > 0.5) & valid[:, None, :]
    n_valid = mask.sum()
    loss = (huber * mask.to(huber.dtype)).sum() / n_valid.to(huber.dtype).clamp_min(1.0)
    return loss, n_valid


# ---------------------------------------------------------------------------
# Segmentation-based visibility
# ---------------------------------------------------------------------------
def geom_ids_for_body_subtree(model, root_body_id: int) -> Set[int]:
    """All geom ids attached to ``root_body_id`` or any of its descendants."""
    nbody = int(model.nbody)
    parent = np.asarray(model.body_parentid, dtype=np.int64)
    geom_bodyid = np.asarray(model.geom_bodyid, dtype=np.int64)
    if not 0 <= int(root_body_id) < nbody:
        raise ValueError(f"root_body_id {root_body_id} out of range [0, {nbody})")

    children = {i: [] for i in range(nbody)}
    for body_id in range(1, nbody):
        parent_id = int(parent[body_id])
        if 0 <= parent_id < nbody:
            children[parent_id].append(body_id)

    subtree = []
    stack = [int(root_body_id)]
    while stack:
        body_id = stack.pop()
        subtree.append(body_id)
        stack.extend(children.get(body_id, []))
    subtree_ids = set(subtree)
    return {
        int(geom_id)
        for geom_id in np.nonzero(np.isin(geom_bodyid, list(subtree_ids)))[0]
    }


def seg_array_from_render(out, size: int) -> np.ndarray:
    """Extract a 2D/3-channel segmentation array from robosuite render output."""
    candidates = list(out) if isinstance(out, tuple) else [out]
    arrays = [np.asarray(item) for item in candidates]
    # If the renderer returns (rgb, seg), prefer the trailing element.
    for arr in reversed(arrays):
        if arr.shape == (size, size):
            return np.flipud(arr).copy()
    for arr in reversed(arrays):
        if arr.ndim == 3 and arr.shape[:2] == (size, size):
            return np.flipud(arr).copy()
    shapes = [a.shape for a in arrays]
    raise RuntimeError(
        f"could not identify a {size}x{size} segmentation image; got {shapes}"
    )


def seg_to_ids(seg: np.ndarray) -> np.ndarray:
    """Convert a segmentation image to a 2D int64 geom-id map.

    Handles the formats produced by the robosuite/MuJoCo renderers:

    * ``(H, W)`` integer ids;
    * ``(H, W, 2)`` robosuite ``(objtype, objid)`` readback, where background
      is ``-1`` and geoms have ``objtype == mjOBJ_GEOM`` (5);
    * ``(H, W, 3)`` MuJoCo RGB-encoded ids ``R + (G << 8) + (B << 16)``.
    """
    seg = np.asarray(seg)
    if seg.ndim == 3:
        if seg.shape[0] == 3 and seg.shape[-1] != 3:
            seg = np.transpose(seg, (1, 2, 0))
        if seg.shape[-1] == 2:
            objtype = seg[..., 0].astype(np.int64)
            objid = seg[..., 1].astype(np.int64)
            ids = np.full(seg.shape[:2], -1, dtype=np.int64)
            # mujoco.mjtObj.mjOBJ_GEOM == 5
            geom_mask = objtype == 5
            ids[geom_mask] = objid[geom_mask]
            return ids
        if seg.shape[-1] >= 3:
            rgb = seg[..., :3].astype(np.int64)
            return rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)
        if seg.shape[-1] == 1:
            seg = seg[..., 0]
        else:
            raise ValueError(
                "unsupported segmentation shape "
                f"{seg.shape}; expected 2D, (H,W,2) or (H,W,3)"
            )
    if seg.ndim != 2:
        raise ValueError(f"segmentation must be 2D, got shape {seg.shape}")
    return seg.astype(np.int64)


def segmentation_target_ids(
    geom_ids: Iterable[int],
    model=None,
    id_space: str = "geom",
) -> Set[int]:
    """Map geom ids to the id space used by the segmentation renderer.

    ``id_space='geom'`` keeps geom ids; ``'body'`` maps each geom to its
    ``model.geom_bodyid``.  Use the latter if the renderer emits body ids.
    """
    geom_ids = {int(g) for g in geom_ids}
    if id_space == "geom":
        return geom_ids
    if id_space == "body":
        if model is None:
            raise ValueError("model is required for id_space='body'")
        geom_bodyid = np.asarray(model.geom_bodyid, dtype=np.int64)
        if geom_bodyid.size == 0:
            raise ValueError("model has no geoms")
        return {int(geom_bodyid[g]) for g in geom_ids if 0 <= g < len(geom_bodyid)}
    raise ValueError(
        f"unknown segmentation id space {id_space!r}; use 'geom' or 'body'"
    )


def visibility_from_segmentation(
    seg,
    uv: Sequence[float],
    target_geom_ids: Iterable[int],
    radius: int = 1,
    id_offset: int = 0,
) -> bool:
    """Whether the projected point is visible in the segmentation mask.

    A small window is used because the gripper centre lies between the
    fingers; a single pixel can fall on the background even when the gripper
    is visible.

    ``id_offset`` is subtracted from the segmentation value before the
    membership test (use 1 if the renderer emits 1-based geom ids).
    """
    seg = seg_to_ids(seg)
    target = {int(i) for i in target_geom_ids}
    if not target:
        return False
    h, w = seg.shape
    u = float(uv[0])
    v = float(uv[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return False
    u_idx = int(np.floor(u))
    v_idx = int(np.floor(v))
    if u_idx < 0 or u_idx >= w or v_idx < 0 or v_idx >= h:
        return False
    r = max(0, int(radius))
    window = seg[
        max(0, v_idx - r) : min(h, v_idx + r + 1),
        max(0, u_idx - r) : min(w, u_idx + r + 1),
    ]
    values = np.unique(window.astype(np.int64))
    return any(int(value) - int(id_offset) in target for value in values)


# ---------------------------------------------------------------------------
# Task keypoints
# ---------------------------------------------------------------------------
def object_root_body_name(env) -> str:
    """Best-effort name of the manipulated object's root body."""
    candidates = list(getattr(env, "objects", None) or [])
    # Robosuite task envs commonly store the manipulated object on a
    # task-specific attribute instead of a generic ``objects`` list.  The
    # Can/Square Rand envs use ``can``/``square`` (their ``target`` is a
    # visual-only copy and must not be selected).  Lift-style envs use
    # ``cube``.
    for attr in ("can", "square", "cube", "cubeA", "obj", "object"):
        obj = getattr(env, attr, None)
        if obj is not None:
            candidates.append(obj)
    for obj in candidates:
        for attr in ("root_body", "body", "name"):
            value = getattr(obj, attr, None)
            if isinstance(value, str) and value:
                return value
    raise RuntimeError(
        "could not find the object root body; expected env.objects[0].root_body "
        "or a task-specific object attribute (can/square/cube)"
    )


def object_center_from_env(env, mode: str = "body") -> np.ndarray:
    """World-space object centre.

    ``mode='body'`` uses the root-body frame origin (the default; verified via
    previews).  ``mode='geom_mean'`` averages the world positions of all geoms
    in the object body subtree, which is a better geometric centre when the
    body origin is at the object's base.
    """
    root_body = object_root_body_name(env)
    model = env.sim.model
    data = env.sim.data
    try:
        body_id = int(model.body_name2id(root_body))
    except Exception as exc:  # pragma: no cover - simulator-specific
        raise RuntimeError(
            f"could not resolve object root body {root_body!r}"
        ) from exc
    if mode == "body":
        return np.asarray(data.body_xpos[body_id], dtype=np.float32).copy()
    if mode == "geom_mean":
        geom_ids = sorted(geom_ids_for_body_subtree(model, body_id))
        if not geom_ids:
            raise RuntimeError(f"object body {root_body!r} has no geoms")
        return np.asarray(
            data.geom_xpos[np.asarray(geom_ids, dtype=np.int64)].mean(axis=0),
            dtype=np.float32,
        )
    raise ValueError(f"unknown object-center mode {mode!r}; use 'body' or 'geom_mean'")


def gripper_center_from_env(env) -> np.ndarray:
    """World-space gripper centre (the EEF control site)."""
    site_id = find_eef_site_id(env)
    return np.asarray(env.sim.data.site_xpos[site_id], dtype=np.float32).copy()


def keypoint_positions(env, object_center: str = "body") -> np.ndarray:
    """Return the ``(M, 3)`` object-centre / gripper-centre keypoints."""
    return np.stack(
        [
            object_center_from_env(env, mode=object_center),
            gripper_center_from_env(env),
        ],
        axis=0,
    ).astype(np.float32)


def keypoint_geom_ids(env) -> Tuple[Set[int], Set[int]]:
    """``(object_geom_ids, gripper_geom_ids)`` for visibility checks."""
    model = env.sim.model
    root_body = object_root_body_name(env)
    object_body_id = int(model.body_name2id(root_body))
    from baseline_common import find_eef_body_name

    eef_body_name = find_eef_body_name(env)
    eef_body_id = int(model.body_name2id(eef_body_name))
    return (
        geom_ids_for_body_subtree(model, object_body_id),
        geom_ids_for_body_subtree(model, eef_body_id),
    )
