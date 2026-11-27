"""Stage-I keypoint gate: metrics, overlays, and PASS/FAIL report.

Run on the held-out cache before starting expensive Stage-II training::

    python policy_robosuite/eval_keypoint.py \
      --ckpt /data/.../can/seed_0/E_kp.pth \
      --val_cache /data/.../can/val.h5 \
      --out_dir /data/.../can/gate --gate

Metrics:
* PCK@5px and median pixel error on held-out test-pose views;
* the same on target-perturbed (agentview +/- 2 cm / +/- 5 deg) views;
* multi-view triangulation/reprojection error and valid fraction;
* per-keypoint spatial spread and object/gripper separation (collapse check);
* visibility coverage (states with >=2 visible test views per keypoint).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from keypoint_common import (
    KEYPOINT_NAMES,
    heatmap_to_pixel,
    make_projection_matrix,
    reproject,
    triangulate_dlt,
)
from keypoint_data import build_keypoint_loader
from models.keypoint import KeypointEncoder

_GT_COLOR = (40, 220, 80)
_PRED_COLOR = (240, 60, 60)
_UNVISIBLE_COLOR = (150, 150, 150)


def _to_uint8(rgb: torch.Tensor) -> np.ndarray:
    rgb = rgb.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (rgb * 255.0).round().astype(np.uint8)


def save_overlay(
    path: str,
    rgb: torch.Tensor,
    gt_uv: np.ndarray,
    pred_uv: np.ndarray,
    visibility: np.ndarray,
    heatmaps: Optional[torch.Tensor] = None,
    title: str = "",
) -> None:
    """Save RGB with GT (green) and predicted (red) keypoints."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    image = Image.fromarray(_to_uint8(rgb))
    draw = ImageDraw.Draw(image)
    for j, (u, v) in enumerate(gt_uv):
        r = 5
        if visibility[j] > 0.5:
            draw.ellipse([u - r, v - r, u + r, v + r], outline=_GT_COLOR, width=2)
        else:
            draw.line([u - r, v - r, u + r, v + r], fill=_UNVISIBLE_COLOR, width=2)
            draw.line([u - r, v + r, u + r, v - r], fill=_UNVISIBLE_COLOR, width=2)
    for u, v in pred_uv:
        draw.line([u - 4, v, u + 4, v], fill=_PRED_COLOR, width=2)
        draw.line([u, v - 4, u, v + 4], fill=_PRED_COLOR, width=2)
    draw.text((4, 4), title, fill=(255, 255, 0))
    image.save(path)

    if heatmaps is not None:
        hm = heatmaps.detach().cpu()
        if hm.ndim == 3:
            hm = hm.sum(dim=0)
        hm = hm - hm.min()
        hm = hm / hm.max().clamp_min(1e-8)
        hm_img = Image.fromarray((hm.numpy() * 255).astype(np.uint8)).resize(
            image.size, resample=Image.BILINEAR
        )
        rgb_arr = np.asarray(image).astype(np.float32)
        hm_arr = np.asarray(hm_img).astype(np.float32)[..., None]
        blend = (0.65 * rgb_arr + 0.35 * np.concatenate([hm_arr] * 3, -1)).clip(
            0, 255
        ).astype(np.uint8)
        Image.fromarray(blend).save(os.path.splitext(path)[0] + "_heatmap.png")


def _stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "std": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
    }


def _threshold(name, value, op, threshold):
    if value is None:
        return {"name": name, "value": None, "threshold": threshold, "pass": False}
    passed = value >= threshold if op == ">=" else value <= threshold
    return {
        "name": name,
        "value": float(value),
        "threshold": float(threshold),
        "op": op,
        "pass": bool(passed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-I keypoint gate")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--val_cache", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pck_px", type=float, default=5.0)
    parser.add_argument("--min_pck", type=float, default=0.90)
    parser.add_argument("--max_median_px", type=float, default=2.0)
    parser.add_argument("--max_reproj_px", type=float, default=2.0)
    parser.add_argument("--min_tri_frac", type=float, default=0.80)
    parser.add_argument("--min_target_pck", type=float, default=0.80)
    parser.add_argument("--min_separation_px", type=float, default=2.0)
    parser.add_argument("--min_vis_coverage", type=float, default=0.80)
    parser.add_argument("--min_tri_angle", type=float, default=3.0)
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=10.0)
    parser.add_argument("--max_overlays", type=int, default=10)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    overlay_dir = os.path.join(args.out_dir, "overlays")

    model, ckpt = KeypointEncoder.from_checkpoint(args.ckpt, device=device)
    model.eval()
    meta = ckpt.get("keypoint_meta", {})
    num_keypoints = int(model.num_keypoints)
    if num_keypoints != len(KEYPOINT_NAMES):
        raise RuntimeError(
            f"checkpoint has {num_keypoints} keypoints; the gate expects "
            f"{len(KEYPOINT_NAMES)}"
        )

    loader = build_keypoint_loader(
        args.val_cache,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    dataset = loader.dataset
    if dataset.metadata.get("task") != meta.get("task"):
        raise RuntimeError(
            f"val cache task {dataset.metadata.get('task')!r} != checkpoint "
            f"task {meta.get('task')!r}"
        )

    err_test: List[float] = []
    err_target: List[float] = []
    err_test_by_kp = [[] for _ in range(num_keypoints)]
    err_target_by_kp = [[] for _ in range(num_keypoints)]
    reproj_errors: List[float] = []
    separation_pred: List[float] = []
    separation_gt: List[float] = []
    pred_positions = [[] for _ in range(num_keypoints)]
    vis_coverage = [[] for _ in range(num_keypoints)]
    tri_attempts = 0
    tri_valid = 0
    n_states = 0
    overlays_saved = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            b, v = images.shape[:2]
            out = model(images.reshape(b * v, *images.shape[2:]))
            pred_pixels = heatmap_to_pixel(
                out["xy"], image_size=images.shape[-1],
                heatmap_size=out["heatmaps"].shape[-1]
            ).reshape(b, v, num_keypoints, 2)
            heatmaps = out["heatmaps"].reshape(
                b, v, num_keypoints, *out["heatmaps"].shape[-2:]
            )
            gt = batch["keypoints_2d"].to(device)
            vis = batch["visibility"].to(device) > 0.5
            view_type = batch["view_type"].to(device)
            intrinsics = batch["intrinsics"].to(device)
            c2w = batch["c2w"].to(device)

            for i in range(b):
                n_states += 1
                test_idx = (view_type[i] == 1).nonzero(as_tuple=False).flatten()
                target_idx = (view_type[i] == 2).nonzero(as_tuple=False).flatten()
                if target_idx.numel() == 0:
                    raise RuntimeError(
                        "val cache has no view_type=2 (target) views"
                    )
                for j in range(num_keypoints):
                    vis_coverage[j].append(
                        1.0
                        if test_idx.numel()
                        and int(vis[i, test_idx, j].sum()) >= 2
                        else 0.0
                    )

                if test_idx.numel():
                    err = (pred_pixels[i, test_idx] - gt[i, test_idx]).norm(dim=-1)
                    mask = vis[i, test_idx]
                    err_test.extend(err[mask].detach().cpu().tolist())
                    for j in range(num_keypoints):
                        m = mask[:, j]
                        err_test_by_kp[j].extend(
                            err[m, j].detach().cpu().tolist()
                        )
                        if m.any():
                            pred_positions[j].extend(
                                pred_pixels[i, test_idx][m, j]
                                .detach()
                                .cpu()
                                .tolist()
                            )
                    # Collapse check: object/gripper separation where both visible.
                    both = mask[:, 0] & mask[:, 1]
                    if both.any():
                        sep = (
                            pred_pixels[i, test_idx][both, 0]
                            - pred_pixels[i, test_idx][both, 1]
                        ).norm(dim=-1)
                        separation_pred.extend(sep.detach().cpu().tolist())
                        sep_gt = (
                            gt[i, test_idx][both, 0] - gt[i, test_idx][both, 1]
                        ).norm(dim=-1)
                        separation_gt.extend(sep_gt.detach().cpu().tolist())

                    # Triangulate the held-out test views.
                    if test_idx.numel() >= 2:
                        P = make_projection_matrix(
                            intrinsics[i, test_idx], c2w[i, test_idx]
                        ).unsqueeze(0)
                        q = pred_pixels[i, test_idx].unsqueeze(0)
                        vis_t = vis[i, test_idx].float().unsqueeze(0)
                        X, valid = triangulate_dlt(
                            P,
                            q,
                            vis_t,
                            min_angle_deg=args.min_tri_angle,
                            min_depth=args.min_depth,
                            max_depth=args.max_depth,
                        )
                        q_hat, _ = reproject(P, X)
                        reproj = (q_hat - q).norm(dim=-1)
                        candidate = vis_t.sum(dim=1) >= 2  # (1, M)
                        tri_attempts += int(candidate.sum().item())
                        tri_valid += int((candidate & valid).sum().item())
                        mask_tri = (vis_t > 0.5) & valid[:, None, :]
                        reproj_errors.extend(
                            reproj[mask_tri].detach().cpu().tolist()
                        )

                err_t = (pred_pixels[i, target_idx] - gt[i, target_idx]).norm(
                    dim=-1
                )
                mask_t = vis[i, target_idx]
                err_target.extend(err_t[mask_t].detach().cpu().tolist())
                for j in range(num_keypoints):
                    err_target_by_kp[j].extend(
                        err_t[mask_t[:, j], j].detach().cpu().tolist()
                    )

                if overlays_saved < args.max_overlays:
                    for v_idx in list(test_idx.tolist())[:1] + list(
                        target_idx.tolist()
                    )[:1]:
                        kind = "test" if int(view_type[i, v_idx]) == 1 else "target"
                        save_overlay(
                            os.path.join(
                                overlay_dir,
                                f"state_{n_states - 1:04d}_{kind}_view_{v_idx}.png",
                            ),
                            images[i, v_idx],
                            gt[i, v_idx].detach().cpu().numpy(),
                            pred_pixels[i, v_idx].detach().cpu().numpy(),
                            vis[i, v_idx].detach().cpu().numpy(),
                            heatmaps[i, v_idx],
                            title=f"demo={int(batch['demo_id'][i])} "
                            f"t={int(batch['timestep'][i])} {kind}",
                        )
                    overlays_saved += 1

    pck = float(
        np.mean(np.asarray(err_test) <= args.pck_px) if err_test else 0.0
    )
    pck_target = float(
        np.mean(np.asarray(err_target) <= args.pck_px) if err_target else 0.0
    )
    pck_by_kp = {
        name: (
            float(np.mean(np.asarray(vals) <= args.pck_px)) if vals else 0.0
        )
        for name, vals in zip(KEYPOINT_NAMES, err_test_by_kp)
    }
    pck_target_by_kp = {
        name: (
            float(np.mean(np.asarray(vals) <= args.pck_px)) if vals else 0.0
        )
        for name, vals in zip(KEYPOINT_NAMES, err_target_by_kp)
    }
    sep = _stats(separation_pred)
    sep_gt = _stats(separation_gt)
    reproj = _stats(reproj_errors)
    spatial = {}
    for j, name in enumerate(KEYPOINT_NAMES):
        pts = np.asarray(pred_positions[j], dtype=np.float64)
        if len(pts) >= 2:
            spatial[name] = {
                "std_x": float(pts[:, 0].std()),
                "std_y": float(pts[:, 1].std()),
                "std_norm": float(np.linalg.norm(pts.std(axis=0))),
                "count": int(len(pts)),
            }
        else:
            spatial[name] = {"std_x": None, "std_y": None, "std_norm": None}
    coverage = {
        name: float(np.mean(vals)) if vals else 0.0
        for name, vals in zip(KEYPOINT_NAMES, vis_coverage)
    }
    tri_frac = float(tri_valid) / max(1, tri_attempts)

    metrics = {
        "n_states": n_states,
        "pck_at_px": args.pck_px,
        "test": {
            "pck": pck,
            "pck_by_keypoint": pck_by_kp,
            "error_px": _stats(err_test),
            "error_px_by_keypoint": {
                name: _stats(vals)
                for name, vals in zip(KEYPOINT_NAMES, err_test_by_kp)
            },
        },
        "target": {
            "pck": pck_target,
            "pck_by_keypoint": pck_target_by_kp,
            "error_px": _stats(err_target),
            "error_px_by_keypoint": {
                name: _stats(vals)
                for name, vals in zip(KEYPOINT_NAMES, err_target_by_kp)
            },
        },
        "reprojection": {
            "error_px": reproj,
            "tri_attempts": tri_attempts,
            "tri_valid": tri_valid,
            "tri_valid_frac": tri_frac,
        },
        "separation_px": {
            "predicted": sep,
            "ground_truth": sep_gt,
        },
        "spatial_std_px": spatial,
        "visibility_coverage": coverage,
        "overlay_dir": overlay_dir,
        "checkpoint": os.path.abspath(args.ckpt),
        "val_cache": os.path.abspath(args.val_cache),
    }

    checks = [
        _threshold("test_pck", pck, ">=", args.min_pck),
        _threshold(
            "test_median_error_px",
            metrics["test"]["error_px"]["median"],
            "<=",
            args.max_median_px,
        ),
        _threshold(
            "reprojection_median_px",
            reproj["median"],
            "<=",
            args.max_reproj_px,
        ),
        _threshold("tri_valid_frac", tri_frac, ">=", args.min_tri_frac),
        _threshold("target_pck", pck_target, ">=", args.min_target_pck),
        _threshold(
            "separation_median_px",
            sep["median"],
            ">=",
            args.min_separation_px,
        ),
        *[
            _threshold(
                f"visibility_coverage_{name}", coverage[name], ">=",
                args.min_vis_coverage,
            )
            for name in KEYPOINT_NAMES
        ],
    ]
    passed = all(check["pass"] for check in checks)
    report = {
        "passed": passed,
        "checks": checks,
        "metrics": metrics,
        "thresholds": vars(args),
        "keypoint_meta": meta,
    }

    with open(os.path.join(args.out_dir, "gate_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    lines = [
        "# Stage-I keypoint gate",
        "",
        f"Checkpoint: `{metrics['checkpoint']}`",
        f"Val cache: `{metrics['val_cache']}`",
        "",
        "| Metric | Value | Criterion | Pass |",
        "|---|---:|---|---|",
    ]
    for check in checks:
        value = "n/a" if check["value"] is None else f"{check['value']:.4f}"
        lines.append(
            f"| {check['name']} | {value} | "
            f"{check['op']} {check['threshold']} | "
            f"{'PASS' if check['pass'] else 'FAIL'} |"
        )
    lines += [
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        f"Overlays: `{overlay_dir}`",
    ]
    with open(os.path.join(args.out_dir, "gate_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.gate and not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
