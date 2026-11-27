# S3K-inspired VCRP — Coding Plan

Scope: implement Stage I (semantic keypoint teacher) and Stage II (view-conditioned
keypoint representation prediction), keeping the existing policy encoder, MHA
fusion, diffusion head, inference path, and RGB reconstruction branch unchanged.
Tasks: **Can and Square only** (Lift excluded).

---

## 0. Decisions (confirmed)

- **Keypoint count:** `M = 2` per task (object center + gripper center).
- **Cache size:** `--timesteps-per-demo 64`.
- **Stage-I optimizer:** batch 16, LR 1e-4, 200 epochs, `lambda_sup=1.0`,
  `lambda_mv=0.1` (configurable).
- **Object center definition:** root-body xpos first; if previews show the body
  origin is not the geometric center, switch to the mean of the object's geom
  world positions (or an AABB center).
- **Segmentation ID mapping:** verify the robosuite fork's `segmentation=True`
  output on the server (geom IDs vs. 1-based IDs vs. RGB-encoded); support
  `--seg-id-offset` and a ray-cast fallback.
- **Tasks:** **Can and Square only.** Train a separate `E_kp`
  per task. Run Can first, then Square; each task is gated separately before its
  Stage-II run.
- **Stage-II batch (plan default):** task-dependent and matched to the baseline
  control; start at 16 for Can/Square and reduce only if OOM. If the batch size
  changes, retrain the matched baseline at the same size.

---

## 1. Goals and non-goals

### Goals

1. Train a per-task frozen `KeypointEncoder` (`E_kp`) on semantic labels
   (object center, gripper center) plus multi-view geometric consistency.
2. Add a training-only `KeypointDecoder` (`D_kp`) to the baseline policy:
   `D_kp(z_g, P_a) -> teacher heatmaps on the target view`.
3. Supervise the policy with `L_diffusion + lambda_VCRP * L_VCRP`, with target
   visibility masks from the simulator.
4. Drop the teacher and decoder at inference; rollout behavior is unchanged.
5. Gate Stage-II training on a Stage-I validation report (reprojection error,
   target-domain accuracy, collapse/diversity checks, qualitative overlays).

### Non-goals

- Changing the policy input format (RGB + Plücker, 9 channels, crop, 256²).
- Changing `BaselineEncoder`, the MHA fusion, or the diffusion head.
- Modifying the existing RGB reconstruction branch (`recon_mode`).
- Using a learned visibility/confidence head in Stage I or II.
- Multitask keypoint learning across Can/Square.

---

## 2. Design overview

### Stage I — keypoint teacher

```text
pre-rendered cache: 4 synchronized 256² RGB views + K/c2w + 2D/3D labels + visibility
        |
        v
shared KeypointEncoder E_kp (ResNet18 + GroupNorm + light decoder)
        |
        +--> M x 32 x 32 heatmaps (spatial softmax)
        |
        +--> soft-argmax -> 2D keypoints
                 |
                 +--> L_sup: Gaussian heatmap loss vs. simulator projections
                 +--> L_mv:  triangulate across views -> reproject -> Huber loss

L_StageI = lambda_sup * L_sup + lambda_mv * L_mv
```

### Stage II — policy training

```text
input views {I_k, P_k} -> BaselineEncoder -> z_g (512) -> + proprio -> 519 -> diffusion head
                                                   |
                                                   +--> KeypointDecoder D_kp(z_g, P_a) -> H_hat (M,32,32)

target RGB I_a^GT (256²) -> frozen E_kp -> H_T (M,32,32)
target visibility v (M,) from simulator segmentation

L_total = L_diffusion + lambda_VCRP * L_VCRP
L_VCRP  = sum_j v_j * || Norm(H_hat_j) - Norm(H_T_j) ||^2 / (sum_j v_j + eps)
```

Inference: only the original policy path is used. The teacher, target RGB,
target Plücker map, and decoder are not needed.

---

## 3. File map

| File | Status | Responsibility |
|---|---|---|
| `policy_robosuite/keypoint_common.py` | new | Geometry, heatmaps, soft-argmax, triangulation, visibility helpers. No robosuite/diffusers imports. |
| `policy_robosuite/keypoint_cache.py` | new | Offline multi-view cache generation (RGB + segmentation + labels). |
| `policy_robosuite/keypoint_data.py` | new | Stage-I HDF5 dataset + loader. |
| `policy_robosuite/models/keypoint.py` | new | `KeypointEncoder` (E_kp), `KeypointDecoder` (D_kp). |
| `policy_robosuite/train_keypoint.py` | new | Stage-I trainer, validation, `E_kp.pth` checkpointing. |
| `policy_robosuite/eval_keypoint.py` | new | Stage-I gate: metrics, overlays, PASS/FAIL report. |
| `policy_robosuite/baseline_common.py` | modify | VCRP constants, arch marker, epoch-aware target-pose RNG. |
| `policy_robosuite/baseline_data.py` | modify | 256² target RGB + segmentation + visibility; per-epoch target pose. |
| `policy_robosuite/models/baseline.py` | modify | VCRP student decoder + loss; teacher passed in from trainer. |
| `policy_robosuite/train.py` | modify | `--vcrp_*` flags, teacher loading, `set_epoch`, checkpoint metadata. |
| `policy_robosuite/eval_baseline_checkpoint.py` | modify | Construct VCRP policy without teacher; inference unchanged. |
| `tests/test_keypoint_geometry.py` | new | Projection/Plücker round-trip, triangulation, heatmaps. |
| `tests/test_keypoint_model.py` | new | E_kp / D_kp shapes, normalization, CPU autocast. |
| `tests/test_keypoint_data.py` | new | Tiny synthetic cache read/write. |
| `tests/test_baseline_vcrp.py` | new | Policy loss dict, inference-does-not-call-branch, arch markers. |
| `KEYPOINT_RUNBOOK.md` | new | Commands, cache schema, gate thresholds. |

---

## 4. Shared geometry layer — `keypoint_common.py`

Implement and test this first; everything else depends on the conventions.

### 4.1 Coordinate conventions

The pipeline renders with MuJoCo, applies `np.flipud`, uses intrinsics from
`utils.EpisodicDataset._get_camera_intrinsics()`:
`fx = fy = 256 / (2 tan(fovy/2))`, `cx = cy = 128`, and the
`PluckerEmbedder` camera convention:

```text
d_cam = [ (u - cx + 0.5) / f,  -(v - cy + 0.5) / f,  -1 ]
```

where `u = col + 0.5`, `v = row + 0.5` are continuous pixel-center coordinates.

The matching world-to-image projection is:

```text
X_c = R^T (X_w - C),  depth = -X_c.z
valid iff depth > 0
u = f * X_c.x / depth + cx - 0.5
v = -f * X_c.y / depth + cy - 0.5
```

Define a projection matrix whose third row gives `depth`:

```text
P = [[f, 0, cx-0.5, 0],
     [0, -f, cy-0.5, 0],
     [0, 0, -1, 0]] @ [R^T | -R^T C]
```

so `q_hat = (P1 X / P3 X, P2 X / P3 X)` matches the formula above.

### 4.2 Heatmap coordinate mapping

- 32×32 heatmap cell `c` covers 8×8 pixels in the 256² image.
- Cell center in continuous pixel coords: `u_cont = 8c + 4`.
- A projected pixel `(u_cont, v_cont)` maps to cell coordinate
  `g = (u_cont - 4) / 8`.
- Soft-argmax returns expected cell indices; convert back with
  `u_cont = 8c + 4` before triangulation.
- Use the same convention for GT Gaussians and teacher/student heatmaps so all
  losses are consistent.

### 4.3 Functions

```python
project_world_to_image(X_w, K, c2w) -> (u, v, depth, valid)
make_projection_matrix(K, c2w) -> P                       # (3,4)
soft_argmax(heatmaps) -> xy                               # (B,M,2), cell coords
gaussian_heatmap(xy_cells, out_size=32, sigma=2.0) -> H   # (B,M,out,out), normalized
triangulate_dlt(P, q, vis, min_angle_deg, min_depth, max_depth)
    -> X (B,M,3), valid (B,M)
reproject(P, X) -> q_hat                                  # (B,M,V,2)
huber_reprojection_loss(q, q_hat, vis, valid, delta) -> scalar
visibility_from_segmentation(seg, uv, target_geom_ids, radius=1) -> bool
geom_ids_for_body_subtree(model, root_body_id) -> set[int]
keypoint_positions(env) -> (M,3)                          # object center, gripper center
KEYPOINT_NAMES = ("object_center", "gripper_center")
```

### 4.4 Triangulation details

For each keypoint and sample, with `V` views:

1. Build rows `u * P3 - P1` and `v * P3 - P2`; multiply each row by
   `sqrt(visibility)`.
2. Form `A^T A` (4×4) and take the eigenvector of the smallest eigenvalue via
   `torch.linalg.eigh` (batched, differentiable).
3. Convert the homogeneous vector to `X`; reject if `|X_h[3]| < eps`.
4. Validity checks:
   - depth in front of every visible camera and within `[min_depth, max_depth]`;
   - maximum pairwise triangulation angle between visible rays
     `>= min_angle_deg`;
   - at least 2 visible views.
5. Reproject and compute a Huber loss against the predicted 2D points; mask
   invisible views and invalid triangulations.

### 4.5 Projection validation test

Before any cache generation, add a CPU test that:

1. Instantiates `PluckerEmbedder(img_size=256, device="cpu")` with a synthetic
   `K` and `c2w`.
2. Reads `origins` and `viewdirs`.
3. Picks `X = origin + t * viewdir` for several pixels/depths.
4. Projects `X` with `project_world_to_image`.
5. Asserts the returned pixel matches the original pixel.

This validates the `+0.5` / `-0.5` / y-flip convention against the exact
embedder used by the policy.

---

## 5. Stage-I cache — `keypoint_cache.py`

### 5.1 Sampling protocol

For each demo and each of `--timesteps-per-demo` states:

1. `sim.set_state_from_flattened(state); sim.forward()`.
2. Compute the two 3D keypoints with `keypoint_positions(env)`.
3. Sample **3 distinct poses** from the requested pose file
   (`train_cameras.json` for train, `test_cameras.json` for val).
   - Rejection-sample sets whose pairwise camera-center distance is
     `< --min-cam-baseline` (default 0.15 m) or pairwise viewing angle is
     `< --min-cam-angle` (default 10°).
4. Sample **1 target pose** from
   `sample_target_pose(default_agentview_c2w, rng, 0.02, 5.0)`
   (same distribution as Stage II).
5. Render 4 views at 256²:
   - RGB (`np.flipud`, `rgb/255` for training; store uint8),
   - segmentation.
6. Project both keypoints into each view; compute visibility via
   `visibility_from_segmentation` using the object/gripper geom subtrees.
7. If a keypoint has fewer than 2 visible views, resample the camera set up to
   `--max-camera-tries`; otherwise store with the available visibility and log
   coverage.
8. Append to the cache; write preview images every N states.

### 5.2 Train/val split

- Train cache: demos `0 .. num_episodes-1`, 3 train poses + 1 target pose per
  state, `view_type = 0` for train poses and `2` for the target pose.
- Val cache: held-out demos (`num_episodes .. num_episodes+9`), **8 views/state**:
  - 4 test-pose views (`view_type = 1`) for triangulation / pose generalization;
  - 4 target-perturbed views (`view_type = 2`) for the target-domain metric.
  - The 4 target views have small mutual baselines; evaluate them per view,
    not by triangulation.

### 5.3 HDF5 schema

```text
/images        uint8   (N, V, 3, 256, 256)   gzip
/intrinsics    float32 (N, V, 3, 3)
/c2w           float32 (N, V, 4, 4)
/keypoints_3d  float32 (N, M, 3)
/keypoints_2d  float32 (N, V, M, 2)          # continuous pixel coords (u_cont, v_cont)
/visibility    uint8   (N, V, M)
/view_type     uint8   (N, V)                # 0 train, 1 test, 2 target
/demo_id       int32   (N,)
/timestep      int32   (N,)
```

Attributes / sidecar JSON: task, split, seed, pose files, jitter, min
baseline/angle, image size, keypoint names, object body, gripper site,
projection version, segmentation-id convention. Use `maxshape=(None, ...)` and
`--resume` for interrupted generation.

### 5.4 Visibility helpers

- `geom_ids_for_body_subtree(model, root_body_id)`: collect geoms whose
  `geom_bodyid` is the root body or any descendant (traverse
  `model.body_parentid`).
- Object subtree: `env.objects[0].root_body` (fallback: object name/geom mean).
- Gripper subtree: `find_eef_body_name(env)` from `baseline_common.py`.
- Segmentation lookup: check a small window (default radius 1–2 px) around the
  projected pixel; visible if any id belongs to the target subtree.
- Because the gripper site sits between the fingers, a single-pixel check can
  read background; the window makes it robust. Inspect previews.
- Verify the segmentation ID convention on the server:
  - print unique IDs and compare with `model.geom_bodyid`;
  - support `--seg-id-offset`;
  - optional fallback: ray-cast from the camera to the keypoint and inspect the
    first hit geom.

### 5.5 Preview and sanity checks

Before generating the full cache, render 10–20 states and save:

- RGB with projected GT keypoints drawn;
- segmentation mask with the target geom IDs highlighted;
- visibility flags per keypoint/view;
- camera centers and pairwise baselines/angles.

Abort/warn if visibility coverage is implausible (e.g., 0% gripper visibility or
most states have <2 visible views for the object).

### 5.6 Sizing

- 200 demos × 64 timesteps = 12,800 states × 4 views = 51,200 images
  ≈ 10 GB raw/task (gzip lower).
- Val: 10 demos × 64 states × 8 views ≈ 1 GB.
- `--timesteps-per-demo` is the main knob.

---

## 6. Stage-I model — `models/keypoint.py`

### 6.1 `KeypointEncoder`

```text
RGB (B,3,256,256)
 -> ResNet18 from scratch, BatchNorm replaced by GroupNorm
 -> layer4: (B,512,8,8)
 -> conv 512->256 (3x3, GN, ReLU)
 -> upsample 16
 -> conv 256->128 (3x3, GN, ReLU)
 -> upsample 32
 -> conv 128->128 (3x3, GN, ReLU)
 -> 1x1 conv 128->M
 -> logits (B,M,32,32)
 -> spatial softmax -> heatmaps (B,M,32,32)
 -> soft-argmax -> xy (B,M,2) in cell coords
```

- RGB-only input; no Plücker.
- No random crop or geometry-changing augmentation.
- Arch marker: `resnet18_gn_rgb_m{M}_32x32_v1`.

### 6.2 Losses

Batch: `images (B,V,3,256,256)` → encoder on `(B*V,...)` → heatmaps
`(B,V,M,32,32)`.

- **`L_sup`**: MSE between predicted normalized heatmaps and Gaussian targets
  generated from the projected GT cell coordinates, masked by `visibility`;
  normalize by visible count.
- **`L_mv`**:
  1. soft-argmax predicted 2D keypoints for all `V` views;
  2. convert cell coords to continuous pixel coords;
  3. weighted DLT triangulation with `visibility`;
  4. reproject into visible views;
  5. Huber error (pixel units or normalized by 256), masked by visibility and
     triangulation validity;
  6. normalize by valid terms.
- `loss = lambda_sup * L_sup + lambda_mv * L_mv`.

### 6.3 Defaults

| Setting | Value |
|---|---|
| `M` | 2 (configurable) |
| heatmap size / sigma | 32×32 / 2.0 cells |
| `lambda_sup` / `lambda_mv` | 1.0 / 0.1 (configurable) |
| Huber delta | 5 px at 256² |
| optimizer | AdamW, betas (0.95, 0.999), eps 1e-8 |
| LR / weight decay | 1e-4 / 1e-6 |
| schedule | cosine with 500-step warmup |
| batch / epochs | 16 / 200 (configurable) |
| precision / grad clip | bf16 autocast / 1.0 |
| min triangulation angle | 3–5° (configurable) |

### 6.4 Trainer — `train_keypoint.py`

- HDF5 dataset with lazy per-worker file handles; uint8→float/255.
- Log `loss`, `loss_sup`, `loss_mv`, `vis_frac`, `valid_frac`, `lr`.
- Validate every 10 epochs; write `val_metrics.json` and overlays.
- Save `epoch_*.pth` plus final/best `E_kp.pth`:
  - `model_state_dict`, optimizer/scheduler states, epoch;
  - `config` (`num_keypoints`, `heatmap_size`, `image_size`, `sigma`, `arch`);
  - `keypoint_meta` (task, names, object/gripper definitions);
  - `cache_meta` (schema version, seed, pose files, visibility convention);
  - `val_metrics`, `seed`.
- Resume with arch/cache-compatibility checks.

---

## 7. Stage-I gate — `eval_keypoint.py`

Run on the held-out validation cache **before** any Stage-II training.

| Metric | What it checks | Default gate |
|---|---|---|
| `PCK@5px` on test-pose views | heatmap/keypoint accuracy | ≥ 0.90 |
| median 2D error | same | ≤ 2 px |
| median reprojection error (4 test views) | geometric consistency | ≤ 2 px |
| valid triangulation fraction | geometry coverage | ≥ 0.80 |
| `PCK@5px` on target-perturbed views | teacher works on Stage-II target distribution | ≥ 0.80 |
| keypoint separation / spatial std | collapse detection | report; separation ≥ 2 px |
| visibility coverage | ≥2 visible views per keypoint | ≥ 0.80 |

Artifacts:

- `gate_report.json` and `gate_report.md` with all metrics and thresholds.
- Qualitative overlays: RGB + GT vs predicted keypoints + heatmaps on held-out
  test-pose and target-perturbed views.
- `--gate` exits nonzero on failure. Thresholds are CLI-overridable; the first
  run should be human-reviewed.

---

## 8. Stage-II integration

### 8.1 Flags

```text
--vcrp_enabled 0|1          (default 0)
--keypoint_ckpt <E_kp.pth>
--vcrp_weight 0.1
```

- `vcrp_enabled=1` requires `--recon_mode none` (mutually exclusive with RGB
  reconstruction).
- Reuse `--target_pos_jitter` / `--target_rot_jitter_deg` for the VCRP target
  distribution.
- Arch marker: extend
  `baseline_arch_name(pool, recon_mode, vcrp_enabled=False, keypoint_arch=None)`.
  Old markers unchanged; VCRP appends `_vcrp_<keypoint_arch>`.

### 8.2 `baseline_data.py`

- Enable VCRP target plumbing when `vcrp_enabled`:
  - `_needs_target_plucker = True`;
  - target image rendered at **256²** (not the recon branch's 128²);
  - target segmentation rendered at 256²;
  - compute `target_visibility (M,)` from simulator segmentation;
  - optionally store `target_keypoint_2d (M,2)` for diagnostics.
- **Target pose per demo per epoch:**
  - add `set_epoch(epoch)`: set `self.epoch`, clear `_target_cache`;
  - target-pose RNG: `SeedSequence([seed, demo_id, epoch])`
    (extend `target_pose_rng`; `epoch=None` preserves old recon behavior);
  - one perturbed agentview pose per demo, fixed for all timesteps of that
    epoch;
  - recompute the target Plücker map when the pose changes; cache per demo for
    the epoch.
- Return:
  - `target_image (3,256,256)`,
  - `target_plucker (6,256,256)`,
  - `target_visibility (M,)`,
  - `target_keypoint_2d (M,2)` (optional).
- Keep the RGB recon path at 128² and its fixed-per-demo target pose unchanged.
- Trainer calls `train_dataset.set_epoch(epoch)` at the start of each epoch and
  `val_dataset.set_epoch(0)` (fixed validation target poses) before validation.

### 8.3 `models/keypoint.py` — `KeypointDecoder`

Reuse `PluckerPyramidEncoder` and `_conv_block` from
`models/baseline_recon.py`.

```text
z_g (B,512) -> Linear(512, 256*8*8) -> (B,256,8,8)
 -> upsample 16 -> concat g1 (64) -> conv 320->128
 -> upsample 32 -> concat g2 (64) -> conv 192->64
 -> 1x1 conv 64->M -> logits (B,M,32,32)
```

- Output logits; the loss applies spatial softmax.
- Base channels are configurable (256 default; 128 for a lighter decoder).
- The Plücker pyramid is shared with the RGB recon branch if both are ever
  active; in this version VCRP replaces recon, so no sharing is needed.

### 8.4 `models/baseline.py`

- Build `vcrp_decoder` when `vcrp_enabled`; do not build `recon_branch`.
- `__call__(data_dict, generator=None, teacher=None)`:
  - Training (actions present):
    - diffusion loss as now;
    - if VCRP:
      - require `teacher`, `target_image`, `target_plucker`,
        `target_visibility`;
      - `with torch.no_grad(): H_T = teacher(target_image)` (normalized
        heatmaps);
      - `H_hat = vcrp_decoder(z_global, target_plucker)` (normalized heatmaps);
      - `L_vcrp = sum_j v_j * mean_pixels((H_hat_j - H_T_j)^2) / (sum_j v_j + eps)`;
      - `loss = loss_diffusion + vcrp_weight * L_vcrp`;
      - return `loss`, `loss_diffusion`, `loss_vcrp`, `vcrp_valid_frac`.
  - Inference (actions absent): unchanged; never calls teacher/decoder.
- The teacher is **not** an `nn.Module` child of the policy, so it never enters
  `state_dict`, the optimizer, or checkpoints.

### 8.5 `train.py`

- Validate flags: `vcrp_enabled` + `recon_mode != none` is an error;
  `keypoint_ckpt` must exist when enabled.
- Load `E_kp.pth`:
  - construct `KeypointEncoder` from its `config`;
  - `load_state_dict`, `.cuda().eval()`, `requires_grad_(False)`;
  - verify task, `M`, arch, and keypoint names against the dataset/decoder.
- Pass `teacher=teacher` to `policy(...)` in training and validation.
- Call `set_epoch` on the datasets as described above.
- Checkpoint metadata:
  - `vcrp_enabled`, `vcrp_weight`,
  - `keypoint_ckpt`, `keypoint_ckpt_sha256`, `keypoint_arch`, `keypoint_meta`,
  - `vcrp_target_render_size=256`,
  - VCRP arch marker.
- Resume raises on VCRP/keypoint-checkpoint mismatch.
- Log `loss_vcrp`, `loss_vcrp_valid_frac`, plus diffusion losses.
- W&B config records all VCRP settings.

### 8.6 `eval_baseline_checkpoint.py`

- Read `vcrp_enabled` / `keypoint_meta` from the checkpoint.
- Construct the policy with the student decoder so the state dict loads strictly.
- **Do not load the teacher.** Inference uses only the original path.
- The `keypoint_ckpt` path may be absent on the eval machine; do not error.
- Old checkpoints default to `vcrp_enabled=False` and behave exactly as before.
- Rollout, pose protocol, seeds, and success metrics are unchanged.

---

## 9. Tests

### `tests/test_keypoint_geometry.py`

- Projection ↔ Plücker round-trip at center/corners/depths.
- Known-point triangulation from four synthetic cameras; error < 1e-3.
- Visibility masking; all-invisible → invalid; degenerate/parallel rays →
  invalid.
- Gaussian normalization and soft-argmax recovery.
- Cell ↔ pixel coordinate conversion.

### `tests/test_keypoint_model.py`

- `KeypointEncoder` output `(B*V, M, 32, 32)`, heatmaps sum to 1.
- `KeypointDecoder` output `(B, M, 32, 32)` with a synthetic Plücker map.
- CPU autocast finite.
- No robosuite/diffusers imports.

### `tests/test_keypoint_data.py`

- Write a tiny synthetic HDF5 cache (2 states, 4 views, M=2) matching the schema.
- Read with `KeypointCacheDataset`; check shapes/dtypes/view-type filtering.
- No simulator required.

### `tests/test_baseline_vcrp.py`

- VCRP policy with a fake teacher:
  - loss dict (`loss`, `loss_diffusion`, `loss_vcrp`);
  - `loss = loss_diffusion + 0.1 * loss_vcrp`;
  - visibility masking (all-zero visibility → `loss_vcrp == 0`).
- Monkeypatch decoder/teacher to raise; confirm inference does not call them.
- Arch marker `_vcrp_<keypoint_arch>`.
- Epoch-aware target-pose determinism.
- Old baseline checkpoint compatibility.

Re-run `tests/test_baseline_encoder.py` unchanged.

---

## 10. Implementation order

| Milestone | Deliverable | Exit check |
|---|---|---|
| M0 | `keypoint_common.py` + geometry tests | Projection round-trip and triangulation tests pass on CPU |
| M1 | `models/keypoint.py` + model tests | E_kp/D_kp shape/normalization tests pass |
| M2 | `keypoint_cache.py` + preview on 1–2 demos (server) | Projected keypoints/visibility overlays look correct |
| M3 | Full train/val caches; `keypoint_data.py`; `train_keypoint.py`; short overfit | Loss decreases; cache loads; checkpoint saves/resumes |
| M4 | Full Stage-I training on Can, then Square + `eval_keypoint.py` gate | Gate PASS + human review of overlays; **stop before Stage II** |
| M5 | Stage-II decoder + policy loss + tests | `tests/test_baseline_vcrp.py` passes |
| M6 | Dataset/trainer/eval integration + 1-epoch smoke test | Finite losses; teacher loaded; inference unchanged |
| M7 | Full Stage-II training on Can, then Square + matched baselines + docs | Same 10k schedule; VCRP branch dropped at inference |

---

## 11. Command templates

```bash
# Set per task (Can first, then Square):
TASK=can                      # can | square
SUFFIX=canrand_eef_delta      # squarerand_eef_delta
K=2; WIN_N=4; WIN_M=2
EVAL_EVERY=1000

# Stage-I cache (per task, on the server)
python policy_robosuite/keypoint_cache.py \
  --task $TASK --dataset_path /data/.../${SUFFIX}.hdf5 \
  --camera_poses_dir policy_robosuite/camera_poses \
  --split train --num_demos 200 --timesteps_per_demo 64 \
  --out /data/zihan/campose_keypoints/$TASK/train.h5 \
  --seed 0 --preview_dir /data/zihan/campose_keypoints/$TASK/preview

python policy_robosuite/keypoint_cache.py \
  --task $TASK --dataset_path /data/.../${SUFFIX}.hdf5 \
  --camera_poses_dir policy_robosuite/camera_poses \
  --split val --num_demos 10 --timesteps_per_demo 64 \
  --out /data/zihan/campose_keypoints/$TASK/val.h5 \
  --seed 0 --preview_dir /data/zihan/campose_keypoints/$TASK/preview_val

# Stage-I training
python policy_robosuite/train_keypoint.py \
  --task $TASK \
  --train_cache /data/.../$TASK/train.h5 \
  --val_cache /data/.../$TASK/val.h5 \
  --out_dir /data/zihan/campose_keypoints/$TASK/seed_0 \
  --batch_size 16 --lr 1e-4 --num_epochs 200 \
  --lambda_sup 1.0 --lambda_mv 0.1 --seed 0

# Stage-I gate
python policy_robosuite/eval_keypoint.py \
  --ckpt /data/.../$TASK/seed_0/E_kp.pth \
  --val_cache /data/.../$TASK/val.h5 \
  --out_dir /data/.../$TASK/gate --gate

# Stage-II training (only after the gate passes; batch matched to baseline)
python policy_robosuite/train.py \
  --policy_class baseline --name ${TASK}_vcrp_seed_0 \
  --dataset_suffix $SUFFIX --num_side_cam $K --n $WIN_N --m $WIN_M \
  --batch_size 16 --seed 0 --num_epochs 10001 \
  --eval_start_epoch 7000 --eval_every $EVAL_EVERY --eval_max_steps 600 \
  --save_every $EVAL_EVERY --baseline_pool spatial_softmax \
  --recon_mode none --vcrp_enabled 1 \
  --keypoint_ckpt /data/.../$TASK/seed_0/E_kp.pth --vcrp_weight 0.1 \
  --ckpt_dir /data/zihan/campose_checkpoints/${TASK}_vcrp_seed_0

# Offline evaluation (unchanged protocol; branch is dormant)
python policy_robosuite/eval_baseline_checkpoint.py \
  --ckpt /data/zihan/campose_checkpoints/${TASK}_vcrp_seed_0/epoch_10000.pth \
  --baseline_pool spatial_softmax \
  --pose_files train_cameras.json test_cameras.json \
  --num_episodes 50 --eval_max_steps 600 \
  --save_dir /data/zihan/campose_eval/vcrp/${TASK}_vcrp_seed_0
```

---

## 12. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Projection convention mismatch | Plücker round-trip test + preview overlays before full cache generation |
| Segmentation IDs not geom IDs / 1-based | Debug print + `--seg-id-offset`; ray-cast fallback |
| Object body origin not geometric center | Preview overlays; per-task body/site override or geom-mean center |
| Gripper site between fingers → false invisibility | Small pixel window; inspect previews; ray-cast fallback |
| Cache too large / generation too slow | `--timesteps-per-demo`; gzip; shard or downscale if needed |
| Stage-I collapse despite labels | Gate reports keypoint separation/spatial std; inspect overlays |
| Target visibility too low | Report coverage; adjust jitter or visibility window; do not start Stage II if poor |
| Stage-II target render cost | Profile; branch is dropped at inference; target RGB/seg at 256² |
| Teacher OOD on target views | Stage-I cache includes agentview ±2 cm / ±5° views; gate target-domain metric |
| Resume with wrong teacher | Store `keypoint_ckpt_sha256` + arch marker; raise on mismatch |
| Batch-size confound vs baseline | Match batch size; retrain baseline control if needed (AGENTPLAN) |

---

## 13. Acceptance criteria

Stage I (Can and Square, each gated separately):

- Geometry unit tests pass; preview overlays show correctly projected keypoints.
- Gate report passes all thresholds and overlays show both keypoints localized on
  held-out test-pose and target-perturbed views.
- `E_kp.pth` loads in Stage II with matching task/M/arch.

Stage II:

- `tests/test_baseline_vcrp.py` passes; inference path does not call teacher or
  decoder.
- Checkpoint stores `vcrp_enabled`, `keypoint_ckpt`, hash, arch, and metadata.
- Offline eval loads a VCRP checkpoint and reproduces the original rollout
  protocol without the branch.
- Full training uses the same 10k schedule as the baseline, from scratch, with
  matched batch size.

---

## 14. Implementation status (2026-11-26)

Implemented:

- `keypoint_common.py`: projection matching `PluckerEmbedder`, 32×32 heatmaps,
  soft-argmax, batched weighted-DLT triangulation with validity filtering,
  Huber reprojection loss, segmentation visibility, body-subtree geom ids,
  object/gripper keypoints.
- `keypoint_cache.py`: train (3 train + 1 target pose) and val (4 test + 4
  target poses) caches, HDF5 schema, resume, previews, visibility stats.
  Added `--seg_id_space {geom,body}` for renderer-id verification.
- `keypoint_data.py`, `models/keypoint.py`, `train_keypoint.py`,
  `eval_keypoint.py`: Stage-I dataset, E_kp, supervised + multi-view trainer,
  `E_kp.pth`/`E_kp_best.pth`, and the gate report/overlays.
- `baseline_data.py`, `models/baseline.py`, `train.py`,
  `eval_baseline_checkpoint.py`: 256² target RGB + segmentation + visibility,
  per-demo/per-epoch target pose via `set_epoch`, frozen teacher loading,
  VCRP loss, checkpoint metadata/hash checks, dormant branch at inference.
- CPU tests: `tests/test_keypoint_geometry.py`, `test_keypoint_model.py`,
  `test_keypoint_data.py`, `test_keypoint_loss.py`,
  `test_baseline_vcrp.py`; the existing baseline regression test still passes.

Pending on the server (cannot be validated on the coding laptop):

- Segmentation render output/ID convention (`geom` vs `body`, 1-based, or
  RGB-encoded) and the object-centre definition; inspect cache previews first.
- Stage-I cache generation for Can/Square and the Stage-I gate.
- Stage-II smoke run and full training after the gate passes.

