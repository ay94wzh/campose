"""Stage-I dataset for the pre-rendered multi-view keypoint cache.

The cache is written by ``keypoint_cache.py``.  This module only needs
``h5py``/``torch``/``numpy``; it does not import ``robosuite`` so the cache
format can be tested on the coding laptop.

Expected HDF5 layout::

    /images        uint8   (N, V, 3, 256, 256)
    /intrinsics    float32 (N, V, 3, 3)
    /c2w           float32 (N, V, 4, 4)
    /keypoints_3d  float32 (N, M, 3)
    /keypoints_2d  float32 (N, V, M, 2)
    /visibility    uint8   (N, V, M)
    /view_type     uint8   (N, V)
    /demo_id       int32   (N,)
    /timestep      int32   (N,)

``attrs['metadata']`` is a JSON string with at least ``task``,
``num_keypoints``, ``image_size`` and ``keypoint_names``.
"""
from __future__ import annotations

import json
from typing import Iterable, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = ["KeypointCacheDataset", "build_keypoint_loader"]


def _decode_metadata(raw) -> dict:
    if raw is None:
        return {}
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        return json.loads(raw) if raw else {}
    if isinstance(raw, dict):
        return dict(raw)
    raise TypeError(f"unsupported HDF5 metadata type: {type(raw)!r}")


class KeypointCacheDataset(Dataset):
    """Read-only view over a Stage-I keypoint cache.

    ``view_types`` optionally restricts the returned views, e.g. ``(1,)`` for
    held-out test poses or ``(2,)`` for target-perturbed validation views.
    """

    def __init__(
        self,
        h5_path: str,
        view_types: Optional[Iterable[int]] = None,
        image_dtype=torch.float32,
    ) -> None:
        self.h5_path = str(h5_path)
        self.view_types = None if view_types is None else tuple(int(v) for v in view_types)
        self.image_dtype = image_dtype
        self._file: Optional[h5py.File] = None
        with h5py.File(self.h5_path, "r") as f:
            self.metadata = _decode_metadata(f.attrs.get("metadata"))
            self.num_states = int(f["images"].shape[0])
            self.num_views = int(f["images"].shape[1])
            image_shape = tuple(int(x) for x in f["images"].shape[2:])
            kp2d_shape = tuple(int(x) for x in f["keypoints_2d"].shape)
            vis_shape = tuple(int(x) for x in f["visibility"].shape)
        self.image_shape = image_shape  # (3, H, W)
        self.image_size = int(self.metadata.get("image_size", image_shape[-1]))
        self.num_keypoints = int(
            self.metadata.get(
                "num_keypoints",
                kp2d_shape[-2] if len(kp2d_shape) >= 2 else 0,
            )
        )
        if kp2d_shape[1:3] != (self.num_views, self.num_keypoints):
            raise ValueError(
                f"keypoints_2d shape {kp2d_shape} does not match "
                f"(N, {self.num_views}, {self.num_keypoints}, 2)"
            )
        if vis_shape[1:3] != (self.num_views, self.num_keypoints):
            raise ValueError(
                f"visibility shape {vis_shape} does not match "
                f"(N, {self.num_views}, {self.num_keypoints})"
            )
        if self.view_types is not None and len(self.view_types) == 0:
            raise ValueError("view_types must not be empty")

    # -- h5py handle management ------------------------------------------------
    def _ensure_open(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_file"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._file = None

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # -- data ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.num_states

    def _select_views(self, view_type: np.ndarray):
        if self.view_types is None:
            return slice(None)
        mask = np.isin(view_type, self.view_types)
        if not mask.any():
            raise IndexError(
                f"no views with view_type in {self.view_types}; "
                f"available {sorted(set(view_type.tolist()))}"
            )
        return np.nonzero(mask)[0]

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += self.num_states
        if not 0 <= index < self.num_states:
            raise IndexError(f"index {index} out of range for {self.num_states}")
        f = self._ensure_open()

        view_type_full = np.asarray(f["view_type"][index], dtype=np.int64)
        sel = self._select_views(view_type_full)

        images = np.asarray(f["images"][index])[sel]  # (V,3,H,W) uint8
        images = torch.as_tensor(images, dtype=self.image_dtype) / 255.0
        intrinsics = torch.as_tensor(
            np.asarray(f["intrinsics"][index])[sel], dtype=torch.float32
        )
        c2w = torch.as_tensor(
            np.asarray(f["c2w"][index])[sel], dtype=torch.float32
        )
        keypoints_2d = torch.as_tensor(
            np.asarray(f["keypoints_2d"][index])[sel], dtype=torch.float32
        )
        visibility = torch.as_tensor(
            np.asarray(f["visibility"][index])[sel], dtype=torch.float32
        )
        view_type = torch.as_tensor(view_type_full[sel], dtype=torch.long)
        keypoints_3d = torch.as_tensor(
            np.asarray(f["keypoints_3d"][index]), dtype=torch.float32
        )
        demo_id = int(f["demo_id"][index])
        timestep = int(f["timestep"][index])

        return {
            "images": images,
            "intrinsics": intrinsics,
            "c2w": c2w,
            "keypoints_2d": keypoints_2d,
            "keypoints_3d": keypoints_3d,
            "visibility": visibility,
            "view_type": view_type,
            "demo_id": demo_id,
            "timestep": timestep,
            "index": index,
        }


def build_keypoint_loader(
    h5_path: str,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0,
    view_types: Optional[Sequence[int]] = None,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader factory with the cache dataset's worker-safe file handles."""
    dataset = KeypointCacheDataset(h5_path, view_types=view_types)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
