"""Stage-I trainer for the semantic keypoint teacher (E_kp).

Consumes the pre-rendered cache from ``keypoint_cache.py`` and trains a
ResNet18 heatmap regressor with:

* supervised Gaussian-heatmap loss against simulator-projected keypoints;
* multi-view triangulation/reprojection consistency (S3K-style).

Example::

    python policy_robosuite/train_keypoint.py \
      --task can \
      --train_cache /data/.../can/train.h5 \
      --val_cache /data/.../can/val.h5 \
      --out_dir /data/.../can/seed_0 \
      --batch_size 16 --lr 1e-4 --num_epochs 200 --seed 0

The final checkpoint is ``E_kp.pth``; it is consumed by ``train.py
--vcrp_enabled 1 --keypoint_ckpt <E_kp.pth>``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from typing import Dict

import numpy as np
import torch

from keypoint_common import (
    KEYPOINT_GAUSSIAN_SIGMA,
    KEYPOINT_HUBER_DELTA_PX,
    KEYPOINT_NAMES,
    gaussian_heatmap,
    heatmap_to_pixel,
    huber_reprojection_loss,
    make_projection_matrix,
    pixel_to_heatmap,
    reproject,
    triangulate_dlt,
)
from keypoint_data import build_keypoint_loader
from models.keypoint import KeypointEncoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_scheduler(optimizer, warmup_steps: int, total_steps: int):
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _move_batch(batch: Dict, device: torch.device) -> Dict:
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def compute_stage1_loss(
    model: KeypointEncoder,
    batch: Dict,
    lambda_sup: float,
    lambda_mv: float,
    sigma: float,
    huber_delta: float,
    min_tri_angle: float,
    min_depth: float,
    max_depth: float,
    lambda_xy: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Supervised + multi-view losses for one cache batch."""
    images = batch["images"]  # (B,V,3,H,W)
    intrinsics = batch["intrinsics"]  # (B,V,3,3)
    c2w = batch["c2w"]  # (B,V,4,4)
    kp2d = batch["keypoints_2d"]  # (B,V,M,2) continuous pixel coords
    visibility = batch["visibility"]  # (B,V,M)
    if images.ndim != 5:
        raise ValueError(f"images must be (B,V,3,H,W), got {tuple(images.shape)}")
    b, v = images.shape[:2]
    m = kp2d.shape[2]
    if kp2d.shape[:3] != (b, v, m):
        raise ValueError(
            f"keypoints_2d shape {tuple(kp2d.shape)} does not match images {(b, v)}"
        )
    if visibility.shape != (b, v, m):
        raise ValueError(
            f"visibility shape {tuple(visibility.shape)} does not match {(b, v, m)}"
        )

    out = model(images.reshape(b * v, *images.shape[2:]))
    heatmaps = out["heatmaps"].reshape(
        b, v, m, *out["heatmaps"].shape[-2:]
    ).float()
    xy_cells = out["xy"].reshape(b, v, m, 2).float()
    pred_pixels = heatmap_to_pixel(
        xy_cells, image_size=images.shape[-1], heatmap_size=heatmaps.shape[-1]
    ).float()
    visibility_f = visibility.float()

    valid = visibility_f > 0.5
    target_cells = pixel_to_heatmap(
        kp2d, image_size=images.shape[-1], heatmap_size=heatmaps.shape[-1]
    ).float()
    target_heatmaps = gaussian_heatmap(
        target_cells,
        out_size=heatmaps.shape[-1],
        sigma=sigma,
        valid=visibility_f,
    )
    per_map = ((heatmaps - target_heatmaps) ** 2).mean(dim=(-1, -2))  # (B,V,M)
    n_vis = valid.sum().clamp_min(1)
    loss_sup = (per_map * valid.to(per_map.dtype)).sum() / n_vis.to(per_map.dtype)

    # Geometric linear algebra stays in float32 even under bf16 autocast.
    with torch.autocast(device_type=pred_pixels.device.type, enabled=False):
        P = make_projection_matrix(intrinsics, c2w)  # (B,V,3,4)
        X, tri_valid = triangulate_dlt(
            P,
            pred_pixels,
            visibility_f,
            min_angle_deg=min_tri_angle,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        q_hat, _ = reproject(P, X)
        loss_mv, n_tri = huber_reprojection_loss(
            pred_pixels,
            q_hat,
            visibility_f,
            tri_valid,
            delta=huber_delta,
        )

    error = (pred_pixels - kp2d).norm(dim=-1)
    pck5 = ((error <= 5.0) & valid).sum().to(error.dtype) / n_vis.to(error.dtype)
    vis_frac = valid.to(error.dtype).mean()
    tri_frac = tri_valid.to(error.dtype).mean()

    # The 32x32 Gaussian heatmap MSE is very tolerant of sub-sigma shifts, and
    # the multi-view loss is zero for any *consistent* 3D point.  Anchor both
    # keypoints directly in pixel space so one head cannot collapse onto the
    # other (observed for the gripper centre).
    huber_xy = torch.where(
        error <= huber_delta,
        0.5 * error * error,
        huber_delta * (error - 0.5 * huber_delta),
    )
    loss_xy = (huber_xy * valid.to(huber_xy.dtype)).sum() / n_vis.to(
        huber_xy.dtype
    )

    loss = (
        lambda_sup * loss_sup
        + lambda_mv * loss_mv
        + lambda_xy * loss_xy
    )
    return {
        "loss": loss,
        "loss_sup": loss_sup,
        "loss_mv": loss_mv,
        "loss_xy": loss_xy,
        "vis_frac": vis_frac,
        "tri_valid_frac": tri_frac,
        "tri_count": n_tri.to(error.dtype),
        "pck5": pck5,
    }


@torch.inference_mode()
def evaluate(model, loader, args, device) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    count = 0
    for batch in loader:
        batch = _move_batch(batch, device)
        losses = compute_stage1_loss(
            model,
            batch,
            lambda_sup=args.lambda_sup,
            lambda_mv=args.lambda_mv,
            lambda_xy=args.lambda_xy,
            sigma=args.sigma,
            huber_delta=args.huber_delta,
            min_tri_angle=args.min_tri_angle,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
        )
        for key, value in losses.items():
            value = torch.nan_to_num(
                value.detach().cpu(), nan=0.0, posinf=0.0, neginf=0.0
            )
            totals[key] = totals.get(key, 0.0) + float(value)
        count += 1
    return {key: value / max(1, count) for key, value in totals.items()}


def _checkpoint_payload(
    model, optimizer, scheduler, epoch, args, cache_meta, val_metrics
):
    return {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": model.config,
        "arch": model.arch,
        "keypoint_meta": {
            "task": args.task,
            "names": list(KEYPOINT_NAMES),
            "num_keypoints": model.num_keypoints,
            "heatmap_size": model.heatmap_size,
            "image_size": model.image_size,
            "gaussian_sigma": args.sigma,
            "object_center": args.object_center,
            "visibility_radius": args.visibility_radius,
            "seg_id_space": args.seg_id_space,
            "seg_id_offset": args.seg_id_offset,
            "dataset_suffix": args.dataset_suffix,
            "lambda_xy": args.lambda_xy,
        },
        "cache_meta": dict(cache_meta),
        "val_metrics": val_metrics,
        "seed": int(args.seed),
    }


def save_checkpoint(payload, out_dir, epoch, final=False):
    os.makedirs(out_dir, exist_ok=True)
    epoch_path = os.path.join(out_dir, f"epoch_{epoch}.pth")
    torch.save(payload, epoch_path)
    torch.save(payload, os.path.join(out_dir, "E_kp.pth"))
    if final:
        print(f"[stage1] saved final checkpoint {os.path.join(out_dir, 'E_kp.pth')}")


def _try_resume(args, model, optimizer, scheduler):
    path = os.path.join(args.out_dir, "E_kp.pth")
    if not args.resume or not os.path.exists(path):
        return 0, None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != model.arch:
        raise RuntimeError(
            f"resume arch mismatch: {ckpt.get('arch')!r} vs {model.arch!r}"
        )
    if ckpt.get("keypoint_meta", {}).get("task") != args.task:
        raise RuntimeError(
            "resume task mismatch: "
            f"{ckpt.get('keypoint_meta', {}).get('task')!r} vs {args.task!r}"
        )
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    epoch = int(ckpt["epoch"]) + 1
    print(f"[stage1] resumed from {path} at epoch {epoch}")
    return epoch, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-I keypoint teacher trainer")
    parser.add_argument("--task", required=True, choices=["can", "square"])
    parser.add_argument("--dataset_suffix", default=None)
    parser.add_argument("--train_cache", required=True)
    parser.add_argument("--val_cache", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_fp16", type=int, default=1)
    parser.add_argument("--lambda_sup", type=float, default=1.0)
    parser.add_argument("--lambda_mv", type=float, default=0.1)
    parser.add_argument(
        "--lambda_xy",
        type=float,
        default=0.01,
        help="weight for the direct soft-argmax pixel Huber loss",
    )
    parser.add_argument("--sigma", type=float, default=KEYPOINT_GAUSSIAN_SIGMA)
    parser.add_argument(
        "--huber_delta", type=float, default=KEYPOINT_HUBER_DELTA_PX
    )
    parser.add_argument("--min_tri_angle", type=float, default=3.0)
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=10.0)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--wandb_name", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--object_center",
        choices=["body", "geom_mean"],
        default="body",
        help="must match the mode used by keypoint_cache.py",
    )
    parser.add_argument("--visibility_radius", type=int, default=1)
    parser.add_argument(
        "--seg_id_space", choices=["geom", "body"], default="geom"
    )
    parser.add_argument("--seg_id_offset", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.dataset_suffix is None:
        args.dataset_suffix = {"can": "canrand_eef_delta", "square": "squarerand_eef_delta"}[
            args.task
        ]

    train_loader = build_keypoint_loader(
        args.train_cache,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = build_keypoint_loader(
        args.val_cache,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        view_types=(1,),  # held-out test poses; target-domain metrics live in the gate
    )
    train_meta = train_loader.dataset.metadata
    val_meta = val_loader.dataset.metadata
    if train_meta.get("task") != args.task:
        raise RuntimeError(
            f"train cache task {train_meta.get('task')!r} != {args.task!r}"
        )
    if val_meta.get("task") != args.task:
        raise RuntimeError(
            f"val cache task {val_meta.get('task')!r} != {args.task!r}"
        )
    if train_meta.get("object_center") not in (None, args.object_center):
        raise RuntimeError(
            f"train cache object_center={train_meta.get('object_center')!r} "
            f"but --object_center={args.object_center!r}"
        )
    if int(train_meta.get("num_keypoints", 2)) != len(KEYPOINT_NAMES):
        raise RuntimeError(
            f"train cache has {train_meta.get('num_keypoints')} keypoints; "
            f"expected {len(KEYPOINT_NAMES)}"
        )
    # The cache is the source of truth for visibility settings.
    if "visibility_radius" in train_meta:
        args.visibility_radius = int(train_meta["visibility_radius"])
    if "seg_id_space" in train_meta:
        args.seg_id_space = str(train_meta["seg_id_space"])
    if "seg_id_offset" in train_meta:
        args.seg_id_offset = int(train_meta["seg_id_offset"])
    print(
        f"[stage1] {len(train_loader.dataset)} train states, "
        f"{len(val_loader.dataset)} val states, device={device}"
    )

    model = KeypointEncoder(
        num_keypoints=int(train_meta.get("num_keypoints", len(KEYPOINT_NAMES))),
        image_size=int(train_meta.get("image_size", 256)),
        heatmap_size=int(train_meta.get("heatmap_size", 32)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, args.num_epochs * len(train_loader))
    scheduler = build_scheduler(optimizer, args.warmup_steps, total_steps)

    start_epoch, _ = _try_resume(args, model, optimizer, scheduler)
    wandb_run = None
    if args.wandb_project:
        try:
            import wandb

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_name or f"{args.task}_keypoint_seed_{args.seed}",
                config=vars(args),
            )
        except ImportError:
            print("[stage1] wandb not installed; logging to stdout only")

    best_val = float("inf")
    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        epoch_start = time.time()
        totals: Dict[str, float] = {}
        n_batches = 0
        skipped_batches = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            autocast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if (args.use_fp16 and device.type == "cuda")
                else nullcontext()
            )
            with autocast_ctx:
                losses = compute_stage1_loss(
                    model,
                    batch,
                    lambda_sup=args.lambda_sup,
                    lambda_mv=args.lambda_mv,
                    lambda_xy=args.lambda_xy,
                    sigma=args.sigma,
                    huber_delta=args.huber_delta,
                    min_tri_angle=args.min_tri_angle,
                    min_depth=args.min_depth,
                    max_depth=args.max_depth,
                )
                loss = losses["loss"]
            if not torch.isfinite(loss).all():
                optimizer.zero_grad(set_to_none=True)
                skipped_batches += 1
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            if not torch.isfinite(grad_norm).all():
                # A single ill-conditioned DLT / eigh backward can produce a
                # non-finite gradient.  Skip that batch instead of poisoning
                # every parameter with NaN.
                optimizer.zero_grad(set_to_none=True)
                skipped_batches += 1
                continue
            optimizer.step()
            scheduler.step()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
            n_batches += 1

        train_metrics = {
            key: value / max(1, n_batches) for key, value in totals.items()
        }
        train_metrics["skipped_batches"] = skipped_batches
        train_metrics["lr"] = optimizer.param_groups[0]["lr"]
        train_metrics["epoch_time_s"] = time.time() - epoch_start

        val_metrics = None
        if epoch % args.eval_every == 0 or epoch == args.num_epochs - 1:
            val_metrics = evaluate(model, val_loader, args, device)
            print(
                f"[stage1] epoch {epoch} "
                f"loss={train_metrics['loss']:.4f} "
                f"sup={train_metrics['loss_sup']:.4f} "
                f"mv={train_metrics['loss_mv']:.4f} "
                f"xy={train_metrics['loss_xy']:.4f} "
                f"pck5={val_metrics['pck5']:.3f} "
                f"tri={val_metrics['tri_valid_frac']:.3f} "
                f"skip={int(train_metrics.get('skipped_batches', 0))}"
            )
            with open(
                os.path.join(args.out_dir, "val_metrics.json"), "w"
            ) as f:
                json.dump(val_metrics, f, indent=2)
        else:
            print(
                f"[stage1] epoch {epoch} "
                f"loss={train_metrics['loss']:.4f} "
                f"sup={train_metrics['loss_sup']:.4f} "
                f"mv={train_metrics['loss_mv']:.4f} "
                f"xy={train_metrics['loss_xy']:.4f} "
                f"skip={int(train_metrics.get('skipped_batches', 0))}"
            )

        if wandb_run is not None:
            wandb_run.log(
                {f"train_{k}": v for k, v in train_metrics.items()}, step=epoch
            )
            if val_metrics is not None:
                wandb_run.log(
                    {f"val_{k}": v for k, v in val_metrics.items()}, step=epoch
                )

        if epoch % args.save_every == 0 or epoch == args.num_epochs - 1:
            payload = _checkpoint_payload(
                model,
                optimizer,
                scheduler,
                epoch,
                args,
                train_meta,
                val_metrics,
            )
            save_checkpoint(payload, args.out_dir, epoch)
            if val_metrics is not None and val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                torch.save(
                    payload, os.path.join(args.out_dir, "E_kp_best.pth")
                )

    payload = _checkpoint_payload(
        model, optimizer, scheduler, args.num_epochs - 1, args, train_meta, None
    )
    save_checkpoint(payload, args.out_dir, args.num_epochs - 1, final=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
