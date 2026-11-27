"""CPU-only tests for the Stage-I cache format/dataset.

Run from the repo root::

    /home/zihan-wang/anaconda3/envs/know_your_camera/bin/python \
        tests/test_keypoint_data.py
"""
import json
import os
import sys
import tempfile

import h5py
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_ROOT = os.path.join(REPO_ROOT, "policy_robosuite")
if POLICY_ROOT not in sys.path:
    sys.path.insert(0, POLICY_ROOT)

from keypoint_data import KeypointCacheDataset, build_keypoint_loader  # noqa: E402


def _write_tiny_cache(path, n=2, v=4, m=2, size=8):
    rng = np.random.default_rng(0)
    metadata = {
        "task": "can",
        "split": "val",
        "num_keypoints": m,
        "keypoint_names": ["object_center", "gripper_center"],
        "image_size": size,
        "heatmap_size": 32,
        "num_views": v,
    }
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps(metadata)
        f.create_dataset(
            "images", data=rng.integers(0, 256, (n, v, 3, size, size), dtype=np.uint8)
        )
        f.create_dataset(
            "intrinsics", data=np.tile(np.eye(3, dtype=np.float32), (n, v, 1, 1))
        )
        f.create_dataset(
            "c2w", data=np.tile(np.eye(4, dtype=np.float32), (n, v, 1, 1))
        )
        f.create_dataset(
            "keypoints_3d", data=rng.normal(size=(n, m, 3)).astype(np.float32)
        )
        f.create_dataset(
            "keypoints_2d",
            data=rng.uniform(0, size, size=(n, v, m, 2)).astype(np.float32),
        )
        f.create_dataset(
            "visibility", data=np.ones((n, v, m), dtype=np.uint8)
        )
        f.create_dataset(
            "view_type", data=np.tile(np.array([0, 0, 1, 2], dtype=np.uint8), (n, 1))
        )
        f.create_dataset("demo_id", data=np.arange(n, dtype=np.int32))
        f.create_dataset("timestep", data=np.arange(n, dtype=np.int32) * 10)
    return metadata


def test_dataset_reads_cache():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tiny.h5")
        meta = _write_tiny_cache(path)
        ds = KeypointCacheDataset(path)
        assert len(ds) == 2
        assert ds.num_views == 4
        assert ds.num_keypoints == 2
        assert ds.image_size == 8
        item = ds[0]
        assert item["images"].shape == (4, 3, 8, 8)
        assert item["images"].dtype == torch.float32
        assert float(item["images"].max()) <= 1.0
        assert item["intrinsics"].shape == (4, 3, 3)
        assert item["c2w"].shape == (4, 4, 4)
        assert item["keypoints_2d"].shape == (4, 2, 2)
        assert item["visibility"].shape == (4, 2)
        assert item["view_type"].tolist() == [0, 0, 1, 2]
        assert item["demo_id"] == 0 and item["timestep"] == 0
        assert item["keypoints_3d"].shape == (2, 3)

        test_only = KeypointCacheDataset(path, view_types=(1,))
        item_test = test_only[1]
        assert item_test["images"].shape == (1, 3, 8, 8)
        assert item_test["view_type"].tolist() == [1]

        target_only = KeypointCacheDataset(path, view_types=(2,))
        item_target = target_only[0]
        assert item_target["images"].shape == (1, 3, 8, 8)
        assert item_target["view_type"].tolist() == [2]

        try:
            KeypointCacheDataset(path, view_types=(9,))[0]
        except IndexError:
            pass
        else:
            raise AssertionError("unknown view type did not raise")

        # Worker pickling drops the h5py handle.
        import pickle

        clone = pickle.loads(pickle.dumps(ds))
        assert clone[0]["images"].shape == (4, 3, 8, 8)
        print("ok keypoint cache dataset")


def test_loader():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tiny.h5")
        _write_tiny_cache(path)
        loader = build_keypoint_loader(
            path, batch_size=2, shuffle=False, num_workers=0
        )
        batch = next(iter(loader))
        assert batch["images"].shape == (2, 4, 3, 8, 8)
        assert batch["view_type"].shape == (2, 4)
        assert batch["visibility"].shape == (2, 4, 2)
        print("ok keypoint cache loader")


if __name__ == "__main__":
    test_dataset_reads_cache()
    test_loader()
    print("all keypoint data tests passed")
