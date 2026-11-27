"""Evaluate a baseline checkpoint on the origin camera-pose sets.

This is the offline counterpart of ``train.py``'s evaluation block: it loads an
existing checkpoint plus its ``dataset_stats.json`` and runs the same
``BaselineEvaluator`` over ``train_cameras.json`` / ``test_cameras.json`` (one
camera pose per episode, matching the origin ``Evaluator`` with
``num_side_cam=1``).

Add ``--eval_num_views 2 --eval_view_sampling random`` to evaluate the K=2
fusion path with two distinct poses drawn uniformly from the pose file per
episode (fixed for that episode; reproducible via ``--eval_pose_seed``).

Run from the repo root, e.g.:

    python policy_robosuite/eval_baseline_checkpoint.py \
      --ckpt /data/zihan/campose_checkpoints/baseline_lift_rand_v2_seed_0/epoch_10000.pth \
      --baseline_pool spatial_softmax \
      --pose_files train_cameras.json test_cameras.json \
      --num_episodes 50 --eval_max_steps 600 \
      --save_dir /data/zihan/campose_eval/v2_epoch10000

Use ``--agentview`` for the old fixed-agentview protocol.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

import robosuite as suite
from robosuite.wrappers.action_wrapper import wrap_env_action_space

from baseline_common import (
    BASELINE_RECON_TAG,
    KEYPOINT_ARCH,
    RECON_MODES,
    VCRP_TAG,
    VCRP_WEIGHT,
    baseline_arch_name,
)
from baseline_eval import BaselineEvaluator
from models.baseline import BaselineDiffusionPolicy
from utils import set_seed


def str2bool(value):
    return str(value) == "1"


def build_env(dataset_path):
    """Create the same wrapped environment as ``train.py``."""
    with h5py.File(dataset_path, "r") as f:
        env_args_raw = f["data"].attrs["env_args"]
        action_space = f["data"].attrs["action_space"]
    if isinstance(action_space, bytes):
        action_space = action_space.decode("utf-8")
    env_config = json.loads(env_args_raw)
    env_kwargs = env_config["env_kwargs"]
    env_kwargs.update(
        {
            "has_renderer": False,
            "has_offscreen_renderer": True,
            "use_camera_obs": False,
            "camera_heights": 256,
            "camera_widths": 256,
        }
    )
    env = suite.make(
        env_name=env_config["env_name"],
        camera_names=["agentview"],
        **env_kwargs,
    )
    if action_space in ("eef_delta", "joint_delta"):
        env = wrap_env_action_space(env, action_space)
    env.reset()

    # Import after suite.make(), as in train.py, so the EGL context exists.
    import OpenGL.GL  # noqa: F401

    return env, action_space


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a baseline checkpoint on camera pose files"
    )
    parser.add_argument("--ckpt", required=True, help="checkpoint .pth path")
    parser.add_argument("--dataset_dir", default=None)
    parser.add_argument("--dataset_suffix", default="liftrand_eef_delta")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument(
        "--pose_files",
        nargs="+",
        default=["train_cameras.json", "test_cameras.json"],
        help="pose JSON files to evaluate",
    )
    parser.add_argument("--agentview", action="store_true",
                        help="evaluate the fixed default agentview instead")
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--eval_max_steps", type=int, default=600)
    parser.add_argument("--eval_save_n_video", type=int, default=2)
    parser.add_argument("--num_side_cam", type=int, default=1, choices=[1])
    parser.add_argument(
        "--eval_num_views",
        type=int,
        default=1,
        choices=[1, 2],
        help="views fed to the policy at eval; 1 is the origin protocol",
    )
    parser.add_argument(
        "--eval_view_sampling",
        type=str,
        default="fixed",
        choices=["fixed", "adjacent", "random"],
        help="with eval_num_views=2: fixed duplicates pose i; adjacent uses "
        "poses[2i], poses[2i+1]; random draws 2 distinct poses from the file",
    )
    parser.add_argument(
        "--eval_pose_seed",
        type=int,
        default=0,
        help="seed for random view sampling (pair = seed + episode)",
    )
    parser.add_argument(
        "--baseline_pool",
        type=str,
        default="spatial_softmax",
        choices=["spatial_softmax", "avgpool"],
    )
    parser.add_argument(
        "--recon_mode",
        type=str,
        default="auto",
        choices=["auto", *RECON_MODES],
        help="reconstruction mode; 'auto' reads it from the checkpoint",
    )
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--use_fp16", type=str2bool, default=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    module_root = Path(__file__).resolve().parent
    if args.dataset_path is None:
        dataset_dir = Path(args.dataset_dir) if args.dataset_dir else module_root / "demos"
        args.dataset_path = str(
            (dataset_dir / (args.dataset_suffix + ".hdf5")).resolve()
        )
    if args.camera_poses_dir is None:
        args.camera_poses_dir = str((module_root / "camera_poses").resolve())

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    # Resolve the auxiliary mode from the checkpoint.  Older checkpoints
    # predate the explicit keys; their marker has no suffix -> plain baseline.
    vcrp_enabled = bool(ckpt.get("vcrp_enabled", False))
    keypoint_meta = dict(ckpt.get("keypoint_meta") or {})
    keypoint_arch = ckpt.get("keypoint_arch")
    saved_marker = ckpt.get("baseline_arch", "")
    if vcrp_enabled and not keypoint_arch and VCRP_TAG in saved_marker:
        keypoint_arch = saved_marker.split(VCRP_TAG, 1)[1]
    keypoint_arch = keypoint_arch or KEYPOINT_ARCH

    saved_mode = ckpt.get("recon_mode")
    if saved_mode is None:
        if BASELINE_RECON_TAG in saved_marker:
            saved_mode = saved_marker.split(BASELINE_RECON_TAG, 1)[1]
        else:
            saved_mode = "none"
    if saved_mode not in RECON_MODES:
        raise RuntimeError(
            f"checkpoint has unknown recon_mode {saved_mode!r}; "
            f"expected one of {RECON_MODES}"
        )
    if vcrp_enabled and saved_mode != "none":
        raise RuntimeError(
            f"checkpoint has vcrp_enabled=True with recon_mode={saved_mode!r}; "
            "the VCRP branch is mutually exclusive with RGB reconstruction"
        )
    if args.recon_mode != "auto" and args.recon_mode != saved_mode:
        raise RuntimeError(
            f"--recon_mode {args.recon_mode!r} does not match the checkpoint's "
            f"{saved_mode!r}"
        )

    marker = baseline_arch_name(
        args.baseline_pool,
        saved_mode,
        vcrp_enabled=vcrp_enabled,
        keypoint_arch=keypoint_arch,
    )
    if saved_marker != marker:
        raise RuntimeError(
            f"checkpoint arch {saved_marker!r} does not match "
            f"--baseline_pool {args.baseline_pool!r} with recon_mode "
            f"{saved_mode!r} and vcrp_enabled={vcrp_enabled} "
            f"(expected {marker!r})"
        )

    ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
    stats_path = os.path.join(ckpt_dir, "dataset_stats.json")
    with open(stats_path, "r") as f:
        norm_stats = json.load(f)

    env, action_space = build_env(args.dataset_path)
    action_dim = 8 if "joint" in args.dataset_path else 7
    policy_args = argparse.Namespace(
        action_dim=action_dim,
        lr=1e-4,
        weight_decay=1e-6,
        baseline_pool=args.baseline_pool,
        recon_mode=saved_mode,
        recon_weight=float(ckpt.get("recon_weight", 0.1)),
        vcrp_enabled=vcrp_enabled,
        vcrp_weight=float(ckpt.get("vcrp_weight", VCRP_WEIGHT)),
        vcrp_base_channels=int(ckpt.get("vcrp_base_channels", 256)),
        keypoint_meta=keypoint_meta,
        num_keypoints=int(keypoint_meta.get("num_keypoints", 2)),
    )
    policy = BaselineDiffusionPolicy(policy_args).cuda()
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    eval_args = argparse.Namespace(
        chunk_size=30,
        eval_max_steps=args.eval_max_steps,
        eval_save_n_video=args.eval_save_n_video,
        camera_poses_dir=args.camera_poses_dir,
        num_side_cam=args.eval_num_views,
        eval_num_views=args.eval_num_views,
        eval_view_sampling=args.eval_view_sampling,
        eval_pose_seed=args.eval_pose_seed,
        default_cam=False,
        pose_files=[] if args.agentview else args.pose_files,
        prob_drop_proprio=1.0,
        use_fp16=args.use_fp16,
        use_plucker=True,
    )
    evaluator = BaselineEvaluator(
        env=env,
        norm_stats=norm_stats,
        dataset_path=args.dataset_path,
        args=eval_args,
    )

    if args.agentview:
        pose_names = ["agentview"]
    else:
        pose_names = [os.path.splitext(f)[0] for f in args.pose_files]

    os.makedirs(args.save_dir, exist_ok=True)
    results = {}
    for pose_name in pose_names:
        save_path = os.path.join(args.save_dir, pose_name)
        os.makedirs(save_path, exist_ok=True)
        evaluator.success_by_seed = {}
        successes = []
        for episode in range(args.num_episodes):
            with torch.no_grad():
                _, success, _ = evaluator.evaluate(
                    policy=policy,
                    save_path=save_path,
                    video_prefix=f"episode_{episode}",
                    pose_name=pose_name,
                    episode_num=episode,
                )
            successes.append(float(success))
        with open(os.path.join(save_path, "success_by_seed.json"), "w") as f:
            json.dump(evaluator.success_by_seed, f, indent=2)
        summary = {
            "pose_name": pose_name,
            "episodes": args.num_episodes,
            "successes": int(sum(successes)),
            "rate": float(np.mean(successes)) if successes else 0.0,
            "baseline_pool": args.baseline_pool,
            "recon_mode": saved_mode,
            "vcrp_enabled": vcrp_enabled,
            "vcrp_weight": float(ckpt.get("vcrp_weight", 0.0)),
            "eval_num_views": args.eval_num_views,
            "eval_view_sampling": args.eval_view_sampling,
            "eval_pose_seed": args.eval_pose_seed,
            "checkpoint": os.path.abspath(args.ckpt),
        }
        with open(os.path.join(save_path, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        results[pose_name] = summary
        print(
            f"[{pose_name}] {summary['successes']}/{summary['episodes']} "
            f"= {summary['rate']:.3f}"
        )

    with open(os.path.join(args.save_dir, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    env.close()


if __name__ == "__main__":
    main()
