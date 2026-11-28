"""Generate the Stage-I multi-view semantic-keypoint cache.

Run this on the training server (it needs robosuite/MuJoCo and an EGL
context).  For each sampled demo/state it renders:

* train split: 3 poses from ``train_cameras.json`` + 1 agentview target pose;
* val split:   4 poses from ``test_cameras.json`` + 4 agentview target poses.

Every view is stored as 256x256 RGB plus the camera parameters, the two
semantic keypoints (object centre, gripper centre), their projected 2D
coordinates, and a segmentation-derived visibility mask.

Example::

    python policy_robosuite/keypoint_cache.py \
      --task can --dataset_path /data/.../canrand_eef_delta.hdf5 \
      --split train --num_demos 200 --timesteps_per_demo 64 \
      --out /data/.../can/train.h5 --seed 0 \
      --preview_dir /data/.../can/preview

The generated file is consumed by ``keypoint_data.KeypointCacheDataset``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

# Load MuJoCo before numpy/PIL/scipy/torch.  On the conda training stack the
# reverse order makes MuJoCo's ID-color segmentation render silently fall back
# to a plain RGB image, which would corrupt every visibility mask.  This import
# is deliberately first; do not move it below the other third-party imports.
import mujoco  # noqa: F401

import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from baseline_common import (
    TARGET_POS_JITTER,
    TARGET_ROT_JITTER_DEG,
    c2w_from_pos_quat,
    sample_target_pose,
)
from keypoint_common import (
    KEYPOINT_GAUSSIAN_SIGMA,
    KEYPOINT_HEATMAP_SIZE,
    KEYPOINT_IMAGE_SIZE,
    KEYPOINT_NAMES,
    keypoint_geom_ids,
    keypoint_positions,
    project_world_to_image_np,
    seg_array_from_render,
    seg_to_ids,
    segmentation_target_ids,
    visibility_from_segmentation,
)

PROJECTION_VERSION = "plucker_uv_center_v1"
VIEW_TYPE_TRAIN = 0
VIEW_TYPE_TEST = 1
VIEW_TYPE_TARGET = 2


# ---------------------------------------------------------------------------
# Simulator helpers
# ---------------------------------------------------------------------------
def build_env(dataset_path: str):
    """Create the same robosuite environment as ``train.py``."""
    import robosuite as suite

    with h5py.File(dataset_path, "r") as f:
        env_args_raw = f["data"].attrs["env_args"]
        action_space = f["data"].attrs["action_space"]
    if isinstance(env_args_raw, bytes):
        env_args_raw = env_args_raw.decode("utf-8")
    if isinstance(action_space, bytes):
        action_space = action_space.decode("utf-8")
    env_config = json.loads(env_args_raw)
    env_kwargs = env_config["env_kwargs"]
    env_kwargs.update(
        {
            "has_renderer": False,
            "has_offscreen_renderer": True,
            "use_camera_obs": False,
            "camera_heights": KEYPOINT_IMAGE_SIZE,
            "camera_widths": KEYPOINT_IMAGE_SIZE,
        }
    )
    env = suite.make(
        env_name=env_config["env_name"],
        camera_names=["agentview"],
        **env_kwargs,
    )
    env.reset()

    # Import after suite.make() so the EGL context exists, as in train.py.
    import OpenGL.GL  # noqa: F401

    return env


def capture_agentview_c2w(env) -> np.ndarray:
    cam_id = env.sim.model.camera_name2id("agentview")
    pos = env.sim.model.cam_pos[cam_id].copy()
    quat_wxyz = env.sim.model.cam_quat[cam_id].copy()
    return c2w_from_pos_quat(pos, quat_wxyz)


def set_camera_pose(env, c2w: np.ndarray) -> None:
    cam_id = env.sim.model.camera_name2id("agentview")
    env.sim.model.cam_pos[cam_id] = np.asarray(c2w, dtype=np.float32)[:3, 3]
    quat = Rotation.from_matrix(np.asarray(c2w, dtype=np.float64)[:3, :3]).as_quat()
    env.sim.model.cam_quat[cam_id] = [quat[3], quat[0], quat[1], quat[2]]


def camera_intrinsics(env, size: int = KEYPOINT_IMAGE_SIZE) -> np.ndarray:
    cam_id = env.sim.model.camera_name2id("agentview")
    fovy = env.sim.model.cam_fovy[cam_id] * np.pi / 180.0
    focal = size / (2.0 * np.tan(fovy / 2.0))
    return np.array(
        [
            [focal, 0.0, size / 2.0],
            [0.0, focal, size / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def render_rgb(env, size: int = KEYPOINT_IMAGE_SIZE) -> np.ndarray:
    rgb = env.sim.render(
        camera_name="agentview", height=size, width=size, depth=False
    )
    return np.flipud(rgb).copy()


def _set_segmentation_flags(env, enabled: bool) -> bool:
    """Toggle MuJoCo's segmentation flags on the offscreen render context.

    Robosuite enables ``mjRND_SEGMENT`` *after* calling ``mjv_updateScene`` in
    its render path, so scene geoms keep ``segid == -1`` and the readback is
    almost entirely background.  Setting the flags before the scene update
    fixes the id assignment.  ``env.sim.render`` clears them afterwards.
    """
    ctx = getattr(env.sim, "_render_context_offscreen", None)
    if ctx is None:
        return False
    value = 1 if enabled else 0
    ctx.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = value
    ctx.scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = value
    return True


def render_segmentation(env, size: int = KEYPOINT_IMAGE_SIZE) -> np.ndarray:
    """Render and normalise a segmentation id map."""
    had_flags = _set_segmentation_flags(env, True)
    try:
        try:
            out = env.sim.render(
                camera_name="agentview",
                height=size,
                width=size,
                depth=False,
                segmentation=True,
            )
        except TypeError:
            out = env.sim.render(
                camera_name="agentview",
                height=size,
                width=size,
                segmentation=True,
            )
    finally:
        if had_flags:
            _set_segmentation_flags(env, False)
    seg = seg_array_from_render(out, size)
    return seg_to_ids(seg)


# ---------------------------------------------------------------------------
# Camera sampling
# ---------------------------------------------------------------------------
def _as_c2w_array(poses) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float32)
    if poses.shape == (4, 4):
        return poses[None]
    if poses.ndim == 3 and poses.shape[1:] == (4, 4):
        return poses
    raise ValueError(f"camera poses must be (P,4,4), got {poses.shape}")


class CameraPoseSampler:
    """Samples pose sets with a minimum baseline and viewing-angle spread."""

    def __init__(
        self,
        poses,
        min_baseline: float = 0.15,
        min_angle_deg: float = 10.0,
    ) -> None:
        self.poses = _as_c2w_array(poses)
        if len(self.poses) == 0:
            raise ValueError("no camera poses available")
        self.centers = self.poses[:, :3, 3]
        forward = -self.poses[:, :3, 2]  # camera looks down -Z
        self.forward = forward / np.linalg.norm(forward, axis=1, keepdims=True)
        self.min_baseline = float(min_baseline)
        self.min_angle = np.radians(float(min_angle_deg))

    def _pairwise(self, indices: np.ndarray):
        centers = self.centers[indices]
        forward = self.forward[indices]
        diff = centers[:, None, :] - centers[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        cos = np.clip(forward @ forward.T, -1.0, 1.0)
        angles = np.arccos(cos)
        n = len(indices)
        mask = ~np.eye(n, dtype=bool)
        min_dist = float(dists[mask].min()) if n > 1 else float("inf")
        min_angle = float(angles[mask].min()) if n > 1 else float("inf")
        return min_dist, min_angle

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        max_tries: int = 10,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        if n > len(self.poses):
            raise ValueError(f"cannot sample {n} poses from {len(self.poses)}")
        best = None
        best_score = -np.inf
        for _ in range(max(1, int(max_tries))):
            indices = rng.choice(len(self.poses), size=n, replace=False)
            min_dist, min_angle = self._pairwise(indices)
            angle_scale = max(self.min_angle, 1e-6)
            score = min(
                min_dist / max(self.min_baseline, 1e-6),
                min_angle / angle_scale,
            )
            if (
                min_dist >= self.min_baseline
                and min_angle >= self.min_angle
            ):
                return indices, {
                    "min_baseline": min_dist,
                    "min_angle_deg": float(np.degrees(min_angle)),
                }
            if score > best_score:
                best_score = score
                best = (indices, min_dist, min_angle)
        indices, min_dist, min_angle = best
        return indices, {
            "min_baseline": min_dist,
            "min_angle_deg": float(np.degrees(min_angle)),
            "below_threshold": True,
        }


# ---------------------------------------------------------------------------
# Cache writer
# ---------------------------------------------------------------------------
class CacheWriter:
    """Append-only HDF5 writer with resume support."""

    def __init__(
        self,
        path: str,
        num_states: int,
        num_views: int,
        num_keypoints: int,
        image_size: int,
        metadata: dict,
        resume: bool = False,
        overwrite: bool = False,
    ) -> None:
        self.path = str(path)
        self.num_states = int(num_states)
        self.num_views = int(num_views)
        self.num_keypoints = int(num_keypoints)
        self.image_size = int(image_size)
        self.metadata = dict(metadata)

        exists = os.path.exists(self.path)
        if exists and overwrite:
            os.remove(self.path)
            exists = False
        if exists and not resume:
            raise FileExistsError(
                f"{self.path} exists; pass --resume to continue or --overwrite"
            )

        if exists:
            self.file = h5py.File(self.path, "r+")
            saved = self._read_metadata()
            for key in (
                "task",
                "split",
                "num_keypoints",
                "image_size",
                "num_views",
                "projection_version",
                "seed",
                "demo_start",
                "num_demos",
                "timesteps_per_demo",
                "timestep_sampling",
                "object_center",
                "seg_id_space",
                "seg_id_offset",
                "visibility_radius",
                "min_cam_baseline",
                "min_cam_angle_deg",
                "target_pos_jitter",
                "target_rot_jitter_deg",
            ):
                if saved.get(key) != self.metadata.get(key):
                    raise RuntimeError(
                        f"cache metadata mismatch for {key!r}: "
                        f"{saved.get(key)!r} vs {self.metadata.get(key)!r}"
                    )
            self.written = int(self.file.attrs.get("written", 0))
            # Re-open the full preallocated extent; only the first `written`
            # rows are valid, and close() truncates back to that count.
            self._resize(self.num_states)
        else:
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
            self.file = h5py.File(self.path, "w")
            self.file.attrs["metadata"] = json.dumps(self.metadata)
            self.file.attrs["written"] = 0
            self.written = 0
            self._create()

    def _read_metadata(self) -> dict:
        raw = self.file.attrs.get("metadata", "{}")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def _create(self) -> None:
        n, v, m, s = (
            self.num_states,
            self.num_views,
            self.num_keypoints,
            self.image_size,
        )
        f = self.file
        f.create_dataset(
            "images",
            shape=(n, v, 3, s, s),
            maxshape=(None, v, 3, s, s),
            dtype=np.uint8,
            chunks=(1, v, 3, s, s),
            compression="gzip",
            compression_opts=4,
        )
        f.create_dataset(
            "intrinsics",
            shape=(n, v, 3, 3),
            maxshape=(None, v, 3, 3),
            dtype=np.float32,
            chunks=(1, v, 3, 3),
        )
        f.create_dataset(
            "c2w",
            shape=(n, v, 4, 4),
            maxshape=(None, v, 4, 4),
            dtype=np.float32,
            chunks=(1, v, 4, 4),
        )
        f.create_dataset(
            "keypoints_3d",
            shape=(n, m, 3),
            maxshape=(None, m, 3),
            dtype=np.float32,
            chunks=(1, m, 3),
        )
        f.create_dataset(
            "keypoints_2d",
            shape=(n, v, m, 2),
            maxshape=(None, v, m, 2),
            dtype=np.float32,
            chunks=(1, v, m, 2),
        )
        f.create_dataset(
            "visibility",
            shape=(n, v, m),
            maxshape=(None, v, m),
            dtype=np.uint8,
            chunks=(1, v, m),
        )
        f.create_dataset(
            "view_type",
            shape=(n, v),
            maxshape=(None, v),
            dtype=np.uint8,
            chunks=(1, v),
        )
        f.create_dataset(
            "demo_id",
            shape=(n,),
            maxshape=(None,),
            dtype=np.int32,
            chunks=(1,),
        )
        f.create_dataset(
            "timestep",
            shape=(n,),
            maxshape=(None,),
            dtype=np.int32,
            chunks=(1,),
        )

    def _resize(self, length: int) -> None:
        for name in self.file.keys():
            ds = self.file[name]
            if ds.shape[0] != length:
                ds.resize(length, axis=0)

    def append(
        self,
        images: np.ndarray,
        intrinsics: np.ndarray,
        c2w: np.ndarray,
        keypoints_3d: np.ndarray,
        keypoints_2d: np.ndarray,
        visibility: np.ndarray,
        view_type: np.ndarray,
        demo_id: int,
        timestep: int,
    ) -> int:
        if self.written >= self.num_states:
            return self.written
        i = self.written
        if i >= self.file["images"].shape[0]:
            # A resumed cache was truncated to `written`; grow by one.
            self._resize(i + 1)
        self.file["images"][i] = images
        self.file["intrinsics"][i] = intrinsics
        self.file["c2w"][i] = c2w
        self.file["keypoints_3d"][i] = keypoints_3d
        self.file["keypoints_2d"][i] = keypoints_2d
        self.file["visibility"][i] = visibility
        self.file["view_type"][i] = view_type
        self.file["demo_id"][i] = int(demo_id)
        self.file["timestep"][i] = int(timestep)
        self.written = i + 1
        self.file.attrs["written"] = self.written
        if self.written % 20 == 0:
            self.file.flush()
        return self.written

    def close(self) -> None:
        self.file.flush()
        self._resize(self.written)
        self.file.attrs["written"] = self.written
        self.file.close()


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------
_KEYPOINT_COLORS = ((255, 64, 64), (64, 220, 64))


def save_preview(
    path: str,
    rgb: np.ndarray,
    seg_ids: np.ndarray,
    keypoints_2d: np.ndarray,
    visibility: np.ndarray,
    label: str,
) -> None:
    """Save RGB + projected keypoints and a colourised segmentation map."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    draw = ImageDraw.Draw(image)
    for j, (u, v) in enumerate(np.asarray(keypoints_2d, dtype=np.float32)):
        color = _KEYPOINT_COLORS[j % len(_KEYPOINT_COLORS)]
        r = 5
        if float(visibility[j]) > 0.5:
            draw.ellipse(
                [u - r, v - r, u + r, v + r], outline=color, width=2
            )
        else:
            draw.line([u - r, v - r, u + r, v + r], fill=(160, 160, 160), width=2)
            draw.line([u - r, v + r, u + r, v - r], fill=(160, 160, 160), width=2)
    draw.text((4, 4), label, fill=(255, 255, 0))
    image.save(path)

    seg = np.asarray(seg_ids, dtype=np.int64)
    rgba = np.zeros((*seg.shape, 3), dtype=np.uint8)
    rgba[..., 0] = (seg * 37) % 256
    rgba[..., 1] = (seg * 91) % 256
    rgba[..., 2] = (seg * 53) % 256
    seg_path = os.path.splitext(path)[0] + "_seg.png"
    Image.fromarray(rgba).save(seg_path)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def _load_pose_file(path: str) -> np.ndarray:
    with open(path, "r") as f:
        raw = json.load(f)
    if "poses" not in raw:
        raise KeyError(f"{path} has no 'poses' key")
    return _as_c2w_array(raw["poses"])


def _timesteps(length: int, count: int, rng: np.random.Generator, mode: str):
    if count <= 0:
        raise ValueError("timesteps_per_demo must be positive")
    if count > length:
        raise ValueError(
            f"timesteps_per_demo={count} exceeds demo length {length}"
        )
    if mode == "even":
        return np.linspace(0, length - 1, count, dtype=np.int64)
    if mode == "random":
        return np.sort(rng.choice(length, size=count, replace=False))
    raise ValueError(f"unknown timestep sampling mode {mode!r}")


def _render_view(env, c2w: np.ndarray, size: int):
    set_camera_pose(env, c2w)
    env.sim.forward()
    rgb = render_rgb(env, size)
    seg = render_segmentation(env, size)
    return rgb, seg


def _project_keypoints(
    keypoints_3d: np.ndarray,
    K: np.ndarray,
    c2w: np.ndarray,
    seg_ids: np.ndarray,
    target_ids: Sequence[Iterable[int]],
    radius: int,
    id_offset: int,
):
    uv = np.zeros((len(keypoints_3d), 2), dtype=np.float32)
    depth = np.zeros((len(keypoints_3d),), dtype=np.float32)
    vis = np.zeros((len(keypoints_3d),), dtype=np.float32)
    for j, point in enumerate(keypoints_3d):
        uv_j, depth_j, valid = project_world_to_image_np(point, K, c2w)
        uv[j] = uv_j
        depth[j] = depth_j
        if valid and visibility_from_segmentation(
            seg_ids,
            uv_j,
            target_ids[j],
            radius=radius,
            id_offset=id_offset,
        ):
            vis[j] = 1.0
    return uv, depth, vis


def generate(args) -> None:
    if args.split == "train":
        num_base, num_target = 3, 1
        default_pose_file = "train_cameras.json"
        default_demo_start = 0
        default_num_demos = 200
    else:
        num_base, num_target = 4, 4
        default_pose_file = "test_cameras.json"
        default_demo_start = 200
        default_num_demos = 10

    pose_file = args.pose_file or default_pose_file
    pose_path = os.path.join(args.camera_poses_dir, pose_file)
    poses = _load_pose_file(pose_path)
    num_views = num_base + num_target
    num_demos = args.num_demos if args.num_demos is not None else default_num_demos
    demo_start = (
        args.demo_start if args.demo_start is not None else default_demo_start
    )

    env = build_env(args.dataset_path)
    default_agentview = capture_agentview_c2w(env)
    K = camera_intrinsics(env, args.image_size)
    object_geom_ids, gripper_geom_ids = keypoint_geom_ids(env)
    if not object_geom_ids or not gripper_geom_ids:
        raise RuntimeError(
            "could not resolve object/gripper geom ids; check the task env "
            "and the robosuite body names"
        )
    seg_target_ids = tuple(
        segmentation_target_ids(ids, env.sim.model, args.seg_id_space)
        for ids in (object_geom_ids, gripper_geom_ids)
    )
    sampler = CameraPoseSampler(
        poses,
        min_baseline=args.min_cam_baseline,
        min_angle_deg=args.min_cam_angle,
    )

    metadata = {
        "task": args.task,
        "split": args.split,
        "dataset_path": os.path.abspath(args.dataset_path),
        "pose_file": pose_file,
        "demo_start": int(demo_start),
        "num_demos": int(num_demos),
        "num_views": num_views,
        "views_per_state": num_views,
        "view_layout": ["base"] * num_base + ["target"] * num_target,
        "num_keypoints": len(KEYPOINT_NAMES),
        "keypoint_names": list(KEYPOINT_NAMES),
        "image_size": args.image_size,
        "heatmap_size": KEYPOINT_HEATMAP_SIZE,
        "gaussian_sigma": KEYPOINT_GAUSSIAN_SIGMA,
        "seed": args.seed,
        "target_pos_jitter": args.pos_jitter,
        "target_rot_jitter_deg": args.rot_jitter_deg,
        "min_cam_baseline": args.min_cam_baseline,
        "min_cam_angle_deg": args.min_cam_angle,
        "object_center": args.object_center,
        "seg_id_space": args.seg_id_space,
        "seg_id_offset": args.seg_id_offset,
        "visibility_radius": args.visibility_radius,
        "projection_version": PROJECTION_VERSION,
        "timesteps_per_demo": args.timesteps_per_demo,
        "timestep_sampling": args.timestep_sampling,
    }
    num_states_total = num_demos * args.timesteps_per_demo
    writer = CacheWriter(
        path=args.out,
        num_states=num_states_total,
        num_views=num_views,
        num_keypoints=len(KEYPOINT_NAMES),
        image_size=args.image_size,
        metadata=metadata,
        resume=args.resume,
        overwrite=args.overwrite,
    )

    with h5py.File(args.dataset_path, "r") as f:
        demo_keys = sorted(
            [k for k in f["data"].keys() if k.startswith("demo_")],
            key=lambda s: int(s.split("_")[-1]),
        )
        if demo_start + num_demos > len(demo_keys):
            raise IndexError(
                f"demo_start={demo_start} + num_demos={num_demos} exceeds "
                f"{len(demo_keys)} demos in {args.dataset_path}"
            )
        demo_ids = list(range(demo_start, demo_start + num_demos))
        all_states = [
            f[f"data/demo_{demo_id}/states"][()].astype(np.float32)
            for demo_id in demo_ids
        ]

    written = writer.written
    if written:
        print(f"[cache] resuming at state {written}/{num_states_total}")
        vis_counts = np.asarray(
            writer.file["visibility"][:written], dtype=np.float64
        ).sum(axis=0)
        n_states = written
    else:
        vis_counts = np.zeros((num_views, len(KEYPOINT_NAMES)), dtype=np.float64)
        n_states = 0
    state_counter = 0
    low_visibility_states = 0
    min_baselines: List[float] = []
    min_angles: List[float] = []

    for demo_pos, demo_id in enumerate(demo_ids):
        states = all_states[demo_pos]
        state_rng = np.random.default_rng(
            np.random.SeedSequence([args.seed, 17, demo_id])
        )
        timesteps = _timesteps(
            len(states), args.timesteps_per_demo, state_rng, args.timestep_sampling
        )
        for t in timesteps:
            if writer.written >= num_states_total:
                break
            state_index = state_counter
            state_counter += 1
            if state_index < written:
                continue
            env.sim.set_state_from_flattened(states[int(t)])
            env.sim.forward()
            keypoints_3d = keypoint_positions(
                env, object_center=args.object_center
            )

            rng = np.random.default_rng(
                np.random.SeedSequence([args.seed, 29, demo_id, int(t)])
            )
            base_indices, diversity = sampler.sample(
                num_base, rng, max_tries=args.max_camera_tries
            )
            base_poses = poses[base_indices]
            target_poses = np.stack(
                [
                    sample_target_pose(
                        default_agentview,
                        rng,
                        pos_jitter=args.pos_jitter,
                        rot_jitter_deg=args.rot_jitter_deg,
                    )
                    for _ in range(num_target)
                ]
            )
            all_poses = np.concatenate([base_poses, target_poses], axis=0)
            view_type = np.array(
                [VIEW_TYPE_TRAIN if args.split == "train" else VIEW_TYPE_TEST]
                * num_base
                + [VIEW_TYPE_TARGET] * num_target,
                dtype=np.uint8,
            )

            images = np.zeros(
                (num_views, 3, args.image_size, args.image_size), dtype=np.uint8
            )
            keypoints_2d = np.zeros(
                (num_views, len(KEYPOINT_NAMES), 2), dtype=np.float32
            )
            visibility = np.zeros(
                (num_views, len(KEYPOINT_NAMES)), dtype=np.uint8
            )
            intrinsics = np.tile(K[None], (num_views, 1, 1)).astype(np.float32)
            seg_images = np.zeros(
                (num_views, args.image_size, args.image_size), dtype=np.int64
            )

            best = None
            best_vis = -1
            for _attempt in range(max(1, args.max_camera_tries)):
                for v, c2w in enumerate(all_poses):
                    rgb, seg = _render_view(env, c2w, args.image_size)
                    images[v] = np.transpose(rgb, (2, 0, 1))
                    seg_images[v] = seg
                    uv, depth, vis = _project_keypoints(
                        keypoints_3d,
                        K,
                        c2w,
                        seg,
                        seg_target_ids,
                        args.visibility_radius,
                        args.seg_id_offset,
                    )
                    keypoints_2d[v] = uv
                    visibility[v] = (vis > 0.5).astype(np.uint8)
                if args.split == "train":
                    multi_view_vis = visibility.sum(axis=0)
                else:
                    multi_view_vis = visibility[:num_base].sum(axis=0)
                score = int(multi_view_vis.min())
                if best is None or score > best_vis:
                    best = (
                        images.copy(),
                        keypoints_2d.copy(),
                        visibility.copy(),
                        all_poses.copy(),
                        view_type.copy(),
                        seg_images.copy(),
                        dict(diversity),
                    )
                    best_vis = score
                if score >= 2:
                    break
                # Resample only the base poses; the target distribution is fixed.
                base_indices, diversity = sampler.sample(
                    num_base, rng, max_tries=args.max_camera_tries
                )
                all_poses[:num_base] = poses[base_indices]

            (
                images,
                keypoints_2d,
                visibility,
                all_poses,
                view_type,
                seg_images,
                best_diversity,
            ) = best
            if best_vis < 2:
                low_visibility_states += 1
                if args.strict_visibility:
                    raise RuntimeError(
                        f"state demo={demo_id} t={t} has <2 visible views; "
                        "lower --min-cam-angle/--min-cam-baseline or rerun "
                        "without --strict-visibility"
                    )
            min_baselines.append(float(best_diversity["min_baseline"]))
            min_angles.append(float(best_diversity["min_angle_deg"]))

            writer.append(
                images=images,
                intrinsics=intrinsics,
                c2w=all_poses.astype(np.float32),
                keypoints_3d=keypoints_3d,
                keypoints_2d=keypoints_2d,
                visibility=visibility,
                view_type=view_type,
                demo_id=demo_id,
                timestep=int(t),
            )
            vis_counts += visibility
            n_states += 1
            if args.preview_dir and (
                writer.written <= args.preview_first
                or writer.written % args.preview_every == 0
            ):
                for v in range(num_views):
                    label = (
                        f"demo={demo_id} t={t} view={v} "
                        f"type={view_type[v]} vis={visibility[v].tolist()}"
                    )
                    save_preview(
                        os.path.join(
                            args.preview_dir, f"state_{writer.written - 1:06d}"
                            f"_view_{v}.png",
                        ),
                        np.transpose(images[v], (1, 2, 0)),
                        seg_images[v],
                        keypoints_2d[v],
                        visibility[v],
                        label,
                    )
            if writer.written % 100 == 0:
                print(
                    f"[cache] {writer.written}/{num_states_total} "
                    f"states ({demo_id=} {t=})"
                )
        if writer.written >= num_states_total:
            break

    writer.close()
    env.close()

    stats = {
        "states_written": int(writer.written),
        "states_requested": int(num_states_total),
        "low_visibility_states": int(low_visibility_states),
        "visibility_rate_by_view": (
            (vis_counts / max(n_states, 1)).round(4).tolist()
        ),
        "mean_visibility_per_keypoint": (
            (vis_counts.sum(axis=0) / max(n_states, 1)).round(4).tolist()
        ),
        "min_baseline_median": float(np.median(min_baselines))
        if min_baselines
        else None,
        "min_angle_deg_median": float(np.median(min_angles))
        if min_angles
        else None,
        "metadata": metadata,
    }
    stats_path = os.path.splitext(args.out)[0] + "_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a Stage-I multi-view keypoint cache"
    )
    parser.add_argument("--task", required=True, choices=["can", "square"])
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--camera_poses_dir", default=None)
    parser.add_argument("--pose_file", default=None)
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--demo_start", type=int, default=None)
    parser.add_argument("--num_demos", type=int, default=None)
    parser.add_argument("--timesteps_per_demo", type=int, default=64)
    parser.add_argument(
        "--timestep_sampling", choices=["even", "random"], default="even"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=KEYPOINT_IMAGE_SIZE)
    parser.add_argument("--pos_jitter", type=float, default=TARGET_POS_JITTER)
    parser.add_argument(
        "--rot_jitter_deg", type=float, default=TARGET_ROT_JITTER_DEG
    )
    parser.add_argument("--min_cam_baseline", type=float, default=0.15)
    parser.add_argument("--min_cam_angle", type=float, default=10.0)
    parser.add_argument("--max_camera_tries", type=int, default=10)
    parser.add_argument(
        "--object_center", choices=["body", "geom_mean"], default="body"
    )
    parser.add_argument(
        "--seg_id_space",
        choices=["geom", "body"],
        default="geom",
        help="segmentation id space: geom ids or MuJoCo body ids",
    )
    parser.add_argument("--seg_id_offset", type=int, default=0)
    parser.add_argument("--visibility_radius", type=int, default=1)
    parser.add_argument("--preview_dir", default=None)
    parser.add_argument("--preview_first", type=int, default=3)
    parser.add_argument("--preview_every", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict_visibility", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.image_size != KEYPOINT_IMAGE_SIZE:
        parser.error(
            f"--image_size must be {KEYPOINT_IMAGE_SIZE} for the keypoint pipeline"
        )
    if args.camera_poses_dir is None:
        args.camera_poses_dir = str(
            (Path(__file__).resolve().parent / "camera_poses").resolve()
        )
    generate(args)


if __name__ == "__main__":
    main()
