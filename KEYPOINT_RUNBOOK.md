# Keypoint VCRP — Server Runbook

This is the operational companion to `KEYPOINT_CODING_PLAN.md`. All commands run
on the remote training server (robosuite/MuJoCo + EGL); the coding laptop only
runs the CPU tests.

Tasks: **Can and Square only**. `M = 2` keypoints: object centre, gripper
centre.

Data: the **fixed-table-setting** demos, stored as `canrand_eef_delta.hdf5`
(Can) and `squarerand_eef_delta.hdf5` (Square). The table configuration lives
inside each file's `data.attrs["env_args"]`; there is no separate fixed-table
suffix.

## 0. CPU tests (coding laptop / server)

```bash
PY=/home/zihan-wang/anaconda3/envs/know_your_camera/bin/python
$PY tests/test_keypoint_geometry.py
$PY tests/test_keypoint_model.py
$PY tests/test_keypoint_data.py
$PY tests/test_keypoint_loss.py
$PY tests/test_baseline_vcrp.py
$PY tests/test_baseline_encoder.py       # regression
```

## 1. Generate the Stage-I cache

Set the task variables. **Use the fixed-table-setting demos**: the table
configuration lives inside the demo file (`data.attrs["env_args"]`), not in a
separate dataset suffix. `keypoint_cache.py` rebuilds the environment from those
`env_args`, so the fixed table is reproduced automatically — keep
`--dataset_path` pointed at these files.

| Task | Demo file | Setting |
|---|---|---|
| Can | `$DEMOS_DIR/canrand_eef_delta.hdf5` | fixed table (`env_args` inside the file) |
| Square | `$DEMOS_DIR/squarerand_eef_delta.hdf5` | fixed table (`env_args` inside the file) |

```bash
TASK=can                    # can | square
SUFFIX=canrand_eef_delta    # squarerand_eef_delta; fixed-table setting inside
DEMOS_DIR=/data/zihan/campose_demos
CACHE=/data/zihan/campose_keypoints/$TASK

python policy_robosuite/keypoint_cache.py \
  --task $TASK --dataset_path $DEMOS_DIR/${SUFFIX}.hdf5 \
  --split train --num_demos 200 --timesteps_per_demo 64 \
  --out $CACHE/train.h5 --seed 0 \
  --preview_dir $CACHE/preview_train --preview_first 5 --preview_every 500

python policy_robosuite/keypoint_cache.py \
  --task $TASK --dataset_path $DEMOS_DIR/${SUFFIX}.hdf5 \
  --split val --num_demos 10 --timesteps_per_demo 64 \
  --out $CACHE/val.h5 --seed 0 \
  --preview_dir $CACHE/preview_val --preview_first 5 --preview_every 500
```

The same fixed-table demo files are used by Stage-II (`--dataset_suffix $SUFFIX`
in §4); do not switch demo variants between stages.

Before generating the full caches, inspect `preview_train/`:

- Do the images show the fixed-table setting (the env is rebuilt from the demo's
  `env_args`)?
- Do the projected keypoints land on the object and between the gripper fingers?
- Does the segmentation preview show sensible ids around those pixels?
- If the object centre is at the object base (likely for Can/Square), rerun with
  `--object_center geom_mean`.
- If projected points are consistently invisible, verify the segmentation id
  convention. Try `--seg_id_space body` if the renderer emits body ids, or
  `--seg_id_offset 1` for 1-based ids. The server may return a 3-channel
  RGB-encoded segmentation, which `seg_to_ids` decodes as
  `R + (G<<8) + (B<<16)`.
- For the gripper site, `--visibility_radius 2` can help when the site falls
  between open fingers.

If a few states have fewer than 2 visible views, keep them (the loss masks
them). Use `--strict_visibility` only for debugging.

## 2. Train the Stage-I teacher

```bash
OUT=/data/zihan/campose_keypoints/$TASK/seed_0
python policy_robosuite/train_keypoint.py \
  --task $TASK --dataset_suffix $SUFFIX \
  --train_cache $CACHE/train.h5 --val_cache $CACHE/val.h5 \
  --out_dir $OUT \
  --batch_size 16 --lr 1e-4 --num_epochs 200 \
  --lambda_sup 1.0 --lambda_mv 0.1 --seed 0 \
  --object_center body          # match the cache; use geom_mean if chosen
```

Outputs: `$OUT/E_kp.pth` (latest), `$OUT/E_kp_best.pth` (best validation loss),
`$OUT/epoch_*.pth`, and `$OUT/val_metrics.json`.

## 3. Run the Stage-I gate (required before Stage-II)

```bash
GATE=/data/zihan/campose_keypoints/$TASK/gate
python policy_robosuite/eval_keypoint.py \
  --ckpt $OUT/E_kp.pth \
  --val_cache $CACHE/val.h5 \
  --out_dir $GATE --gate
```

This writes `gate_report.json`, `gate_report.md`, and `overlays/`.

Gate checks: test-pose PCK@5px and median error, target-perturbed PCK@5px,
multi-view reprojection error/valid fraction, object/gripper separation, and
visibility coverage. If separation fails because the gripper holds the object,
inspect the overlays and lower `--min_separation_px` for that task. **Do not
start Stage-II until the gate passes.**

## 4. Train the Stage-II VCRP policy (Can, then Square)

```bash
RUN=can_vcrp_seed_0
python policy_robosuite/train.py \
  --policy_class baseline --name $RUN \
  --dataset_suffix $SUFFIX \
  --num_side_cam 2 --n 4 --m 2 \
  --batch_size 16 --seed 0 --num_epochs 3001 \
  --eval_start_epoch 2000 --eval_every 500 --eval_max_steps 600 \
  --save_every 500 --baseline_pool spatial_softmax \
  --recon_mode none --vcrp_enabled 1 \
  --keypoint_ckpt $OUT/E_kp.pth --vcrp_weight 0.1 \
  --ckpt_dir /data/zihan/campose_checkpoints/$RUN
```

- `vcrp_enabled=1` is mutually exclusive with `--recon_mode`; the trainer
  refuses to combine them.
- The dataset resamples the target camera pose per demo per epoch.
- The teacher is frozen and is **not** stored in the policy checkpoint.
- Checkpoints store `keypoint_ckpt`, its SHA256, `keypoint_arch`,
  `keypoint_meta`, `vcrp_enabled`, and the VCRP architecture marker.

Resume with the same command; the trainer verifies the teacher hash and the
architecture marker.

## 5. Offline evaluation

The VCRP branch is dormant at inference. Use the existing evaluator:

```bash
python policy_robosuite/eval_baseline_checkpoint.py \
  --ckpt /data/zihan/campose_checkpoints/$RUN/epoch_3000.pth \
  --baseline_pool spatial_softmax \
  --pose_files train_cameras.json test_cameras.json \
  --num_episodes 50 --eval_max_steps 600 \
  --save_dir /data/zihan/campose_eval/vcrp/$RUN
```

The evaluator constructs the student decoder so the checkpoint state dict loads,
does **not** load the teacher, and runs the original rollout path.

## 6. Smoke tests before the full runs

Use a tiny cache (one or two demos, a few timesteps) and:

```bash
python policy_robosuite/train_keypoint.py ... --num_epochs 1 --batch_size 2
python policy_robosuite/eval_keypoint.py ... --max_overlays 2
python policy_robosuite/train.py ... --num_episodes 2 --num_epochs 1 \
  --batch_size 2 --eval_every 100 --save_every 1 --vcrp_enabled 1 ...
```

Check that `loss_sup`, `loss_mv`, and `loss_vcrp` are finite, the target
visibility fraction is non-zero, and `policy(data)` at inference still returns
`(B, 8, 7)` actions.

## 7. Files touched

New:

- `policy_robosuite/keypoint_common.py` — geometry, heatmaps, triangulation,
  segmentation visibility, task keypoints.
- `policy_robosuite/keypoint_cache.py` — multi-view cache generation.
- `policy_robosuite/keypoint_data.py` — cache dataset/loader.
- `policy_robosuite/models/keypoint.py` — `KeypointEncoder`,
  `KeypointDecoder`.
- `policy_robosuite/train_keypoint.py` — Stage-I trainer.
- `policy_robosuite/eval_keypoint.py` — Stage-I gate.
- `tests/test_keypoint_geometry.py`, `tests/test_keypoint_model.py`,
  `tests/test_keypoint_data.py`, `tests/test_baseline_vcrp.py`.

Modified:

- `policy_robosuite/baseline_common.py` — VCRP constants, arch marker,
  epoch-aware target-pose RNG.
- `policy_robosuite/baseline_data.py` — 256² target RGB + segmentation +
  visibility, per-epoch target pose, `set_epoch`.
- `policy_robosuite/models/baseline.py` — student decoder + VCRP loss;
  teacher passed as an argument.
- `policy_robosuite/train.py` — `--vcrp_*` flags, teacher loading/validation,
  `set_epoch`, checkpoint metadata.
- `policy_robosuite/eval_baseline_checkpoint.py` — VCRP checkpoint handling;
  inference unchanged.
