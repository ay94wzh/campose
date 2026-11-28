import os

import hashlib
import json
import time
import torch
import argparse
import tqdm
import robosuite as suite
from robosuite.wrappers.action_wrapper import wrap_env_action_space
from contextlib import nullcontext
import h5py
from pathlib import Path

from utils import load_data, compute_dict_mean, set_seed, detach_dict, constant_schedule, cleanup_ckpt, get_last_ckpt, cosine_schedule_with_warmup
from models.act import ACTPolicy
from eval import Evaluator
from models.dp import DiffusionPolicy
from models.smolvla import SmolVLAPolicyWrapper
from baseline_common import (
    KEYPOINT_ARCH,
    RECON_MODES,
    RECON_WEIGHT,
    TARGET_POS_JITTER,
    TARGET_ROT_JITTER_DEG,
    VCRP_TARGET_IMAGE_SIZE,
    VCRP_WEIGHT,
    baseline_arch_name,
)
from baseline_data import load_baseline_data
from baseline_eval import BaselineEvaluator
from models.baseline import BaselineDiffusionPolicy
from models.keypoint import KeypointEncoder

import wandb

torch.backends.cuda.enable_flash_sdp(True)
print(torch.backends.cuda.is_flash_attention_available())


def _framebuffer_ok():
    """Whether the offscreen framebuffer looks healthy.

    The PyOpenGL check targets robosuite's EGL context.  OSMesa contexts do
    not expose a valid default framebuffer and raise ``invalid framebuffer
    operation``; there the software renderer is stable, so treat it as OK.
    """
    if os.environ.get("MUJOCO_GL", "").strip().lower() == "osmesa":
        return True
    try:
        return gl.GL_FRAMEBUFFER_COMPLETE == gl.glCheckFramebufferStatus(
            gl.GL_FRAMEBUFFER
        )
    except Exception:
        # Backends without a default framebuffer (e.g. OSMesa) are fine.
        return True


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _peek_keypoint_arch(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("arch") or KEYPOINT_ARCH


def _load_keypoint_teacher(path, device="cuda"):
    """Load and freeze the Stage-I E_kp checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config")
    if not isinstance(config, dict):
        raise KeyError(f"{path} has no 'config'; not a Stage-I keypoint checkpoint")
    teacher = KeypointEncoder(**config)
    teacher.load_state_dict(ckpt["model_state_dict"])
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    return teacher, ckpt


def _sync_vcrp_metadata(args, keypoint_ckpt):
    """Copy teacher metadata into args and validate task/dataset consistency."""
    config = keypoint_ckpt.get("config") or {}
    cache_meta = dict(keypoint_ckpt.get("cache_meta") or {})
    meta = dict(keypoint_ckpt.get("keypoint_meta") or {})
    if meta.get("task") is None:
        meta["task"] = cache_meta.get("task")
    if meta.get("object_center") is None:
        meta["object_center"] = cache_meta.get("object_center") or "body"
    if meta.get("visibility_radius") is None:
        meta["visibility_radius"] = cache_meta.get("visibility_radius", 1)
    if meta.get("seg_id_space") is None:
        meta["seg_id_space"] = cache_meta.get("seg_id_space", "geom")
    if meta.get("seg_id_offset") is None:
        meta["seg_id_offset"] = cache_meta.get("seg_id_offset", 0)
    if meta.get("num_keypoints") is None:
        meta["num_keypoints"] = config.get("num_keypoints", 2)
    if getattr(args, "keypoint_object_center", "auto") != "auto":
        teacher_mode = meta.get("object_center")
        if teacher_mode and teacher_mode != args.keypoint_object_center:
            raise RuntimeError(
                "--keypoint_object_center="
                f"{args.keypoint_object_center!r} does not match the teacher "
                f"metadata {teacher_mode!r}; the target visibility would use a "
                "different object keypoint than Stage I."
            )
        meta["object_center"] = args.keypoint_object_center
    args.keypoint_meta = meta
    args.num_keypoints = int(meta["num_keypoints"])
    args.keypoint_arch = keypoint_ckpt.get("arch") or KEYPOINT_ARCH

    task = meta.get("task")
    if task:
        if task not in ("can", "square"):
            raise RuntimeError(
                f"keypoint checkpoint task {task!r} is not can/square"
            )
        if not args.dataset_suffix.startswith(task):
            raise RuntimeError(
                f"keypoint checkpoint task {task!r} does not match "
                f"--dataset_suffix {args.dataset_suffix!r}"
            )
    dataset_path = cache_meta.get("dataset_path")
    if dataset_path and os.path.basename(dataset_path) != os.path.basename(
        args.dataset_path
    ):
        raise RuntimeError(
            "keypoint checkpoint was trained on a different dataset: "
            f"{dataset_path!r} vs {args.dataset_path!r}"
        )


def main(args, ckpt=None):
    set_seed(args.seed)
    start_time = time.time()

    args.action_dim = 8 if 'joint' in args.dataset_path else 7

    # Build environment from dataset metadata
    with h5py.File(args.dataset_path, 'r') as f:
        env_args_raw = f['data'].attrs['env_args']
        action_space = f['data'].attrs['action_space']
    env_config = json.loads(env_args_raw)
    env_name = env_config['env_name']
    env_kwargs = env_config['env_kwargs']

    env_kwargs.update({
        'has_renderer': False,
        'has_offscreen_renderer': True,
        'use_camera_obs': False,
        'camera_heights': 256,
        'camera_widths': 256,
    })

    if args.original and 'Rand' in env_name:
        env_kwargs['original'] = True

    env = suite.make(env_name=env_name, camera_names=["agentview"], **env_kwargs)
    if action_space in ('eef_delta', 'joint_delta'):
        env = wrap_env_action_space(env, action_space) 
    env.reset()
    
    # IMPORTANT: Import after suite.make()
    import OpenGL.GL as gl

    teacher = None
    if args.vcrp_enabled and args.policy_class != 'baseline':
        raise RuntimeError("--vcrp_enabled is only supported for --policy_class baseline")
    if args.policy_class == 'baseline' and args.vcrp_enabled:
        if not args.keypoint_ckpt:
            raise RuntimeError("--vcrp_enabled requires --keypoint_ckpt")
        if args.recon_mode != 'none':
            raise RuntimeError(
                "--vcrp_enabled is mutually exclusive with --recon_mode"
            )
        teacher, keypoint_ckpt = _load_keypoint_teacher(args.keypoint_ckpt)
        _sync_vcrp_metadata(args, keypoint_ckpt)
        args.keypoint_ckpt_sha256 = _sha256_file(args.keypoint_ckpt)
        if ckpt is not None:
            saved_meta = ckpt.get("keypoint_meta") or {}
            for key in (
                "task",
                "num_keypoints",
                "object_center",
                "visibility_radius",
                "seg_id_space",
                "seg_id_offset",
            ):
                if saved_meta.get(key) != args.keypoint_meta.get(key):
                    raise RuntimeError(
                        f"resume keypoint metadata mismatch for {key!r}: "
                        f"{saved_meta.get(key)!r} vs "
                        f"{args.keypoint_meta.get(key)!r}"
                    )
        print(
            f"[vcrp] loaded teacher {args.keypoint_ckpt} "
            f"(arch={args.keypoint_arch}, M={args.num_keypoints})"
        )

    if args.policy_class == 'baseline':
        train_dataloader, val_dataloader, stats = load_baseline_data(
            args=args,
            env=env
        )
    else:
        train_dataloader, val_dataloader, stats = load_data(
            args=args,
            env=env
        )

    # Save stats
    os.makedirs(args.ckpt_dir, exist_ok=True)
    stats_path = os.path.join(args.ckpt_dir, 'dataset_stats.json')
    with open(stats_path, 'w') as f:
        json.dump({k: v.tolist() for k, v in stats.items()}, f, indent=4)

    if args.policy_class == 'baseline':
        evaluator = BaselineEvaluator(env=env, norm_stats=stats, dataset_path=args.dataset_path, args=args)
    else:
        evaluator = Evaluator(env=env, norm_stats=stats, dataset_path=args.dataset_path, args=args)

    if args.policy_class == 'act':
        policy = ACTPolicy(args).cuda()
    elif args.policy_class == 'dp':
        policy = DiffusionPolicy(args).cuda()
    elif args.policy_class == 'smolvla':
        policy = SmolVLAPolicyWrapper(args).cuda()
    elif args.policy_class == 'baseline':
        policy = BaselineDiffusionPolicy(args).cuda()

    optimizer = policy.configure_optimizers()
    if args.policy_class == 'smolvla':
        steps_per_epoch = len(train_dataloader)
        total_steps = args.num_epochs * steps_per_epoch
        scheduler = cosine_schedule_with_warmup(optimizer, 0.05 * total_steps, total_steps)
    elif args.policy_class == 'baseline':
        steps_per_epoch = len(train_dataloader)
        total_steps = args.num_epochs * steps_per_epoch
        scheduler = cosine_schedule_with_warmup(optimizer, 500, total_steps)
    else:
        scheduler = constant_schedule(optimizer)
    
    
    epoch = 0
    if ckpt is not None:
        policy.load_state_dict(ckpt['model_state_dict'])
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        epoch = ckpt['epoch'] + 1
        print(f"Resumed from checkpoint at epoch {ckpt['epoch']}")
    
    pbar = tqdm.tqdm(total=args.num_epochs, desc="Training")
    pbar.update(epoch)

    epoch_summary = None       # set by validation, then by training
    last_train_summary = None  # survives a resume; None before the first epoch
    while epoch < args.num_epochs:
        
        # Check OpenGL framebuffer. This is a hack to fix the renderer issue in robosuite.
        if not _framebuffer_ok():
            print("⚠️  Render fault detected; rebuilding context")
            env.reset()

        # Validation
        if epoch % 10 == 0:
            with torch.inference_mode():
                policy.eval()
                if hasattr(val_dataloader.dataset, "set_epoch"):
                    val_dataloader.dataset.set_epoch(0)
                epoch_dicts = []
                for data in val_dataloader:
                    with torch.autocast("cuda", dtype=torch.bfloat16) if args.use_fp16 else nullcontext():
                        if args.policy_class == 'baseline':
                            forward_dict = policy(data, teacher=teacher)
                        else:
                            forward_dict = policy(data)
                    epoch_dicts.append(forward_dict)
                epoch_summary = compute_dict_mean(epoch_dicts)
                for k, v in epoch_summary.items():
                    wandb.log({f'val_{k}': v.item()}, step=epoch)

        # Evaluation
        if epoch % args.eval_every == 0:
            policy.eval()
            if args.policy_class == 'baseline':
                # Origin protocol: one camera pose per episode from each pose
                # file (train_cameras, test_cameras).  Agentview is an explicit
                # fallback for the old protocol.
                if args.baseline_eval_agentview or args.default_cam:
                    eval_pose_names = ['agentview']
                else:
                    eval_pose_names = [
                        os.path.splitext(pose_file)[0] for pose_file in args.pose_files
                    ]
            else:
                eval_pose_names = [pose_file[:-5] for pose_file in args.pose_files]
            for pose_name in eval_pose_names:
                eval_save_path = os.path.join(args.ckpt_dir, f"eval_epoch_{epoch}_{pose_name}")
                os.makedirs(eval_save_path, exist_ok=True)
                evaluator.success_by_seed = {}
            
                n_eval_episodes = (
                    args.eval_final_episodes
                    if epoch > args.eval_start_epoch
                    else args.eval_episodes
                )
                success_rates = []
                for episode_idx in range(n_eval_episodes):
                    with torch.no_grad():
                        _, success_rate, _ = evaluator.evaluate(
                            policy=policy, 
                            save_path=eval_save_path,
                            video_prefix=f"epoch_{epoch}_episode_{episode_idx}", 
                            pose_name=pose_name, 
                            episode_num=episode_idx
                        )
                    success_rates.append(success_rate)
                avg_success_rate = sum(success_rates) / len(success_rates)
                wandb.log({f'success_rate_{pose_name}': avg_success_rate}, step=epoch)
        
                with open(os.path.join(eval_save_path, 'success_by_seed.json'), 'w') as f:
                    json.dump(evaluator.success_by_seed, f, indent=2)

        # Save checkpoint
        if epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.ckpt_dir, f'epoch_{epoch}.pth')
            # Prefer the last training loss; before the first training step
            # (epoch 0, or right after a resume) fall back to validation.
            summary = (
                last_train_summary
                if last_train_summary is not None
                else epoch_summary
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': policy.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': summary['loss'] if summary is not None else None,
                'wandb_id': wandb.run.id,
                'eef_hist_norm': True,
                'baseline_arch': baseline_arch_name(
                    args.baseline_pool,
                    args.recon_mode,
                    bool(getattr(args, "vcrp_enabled", False)),
                    getattr(args, "keypoint_arch", None),
                ),
                'recon_mode': args.recon_mode,
                'recon_weight': args.recon_weight,
                'vcrp_enabled': bool(getattr(args, "vcrp_enabled", False)),
                'vcrp_weight': getattr(args, "vcrp_weight", VCRP_WEIGHT),
                'vcrp_xy_weight': getattr(args, "vcrp_xy_weight", 0.01),
                'vcrp_base_channels': getattr(args, "vcrp_base_channels", 256),
                'keypoint_ckpt': getattr(args, "keypoint_ckpt", None),
                'keypoint_ckpt_sha256': getattr(args, "keypoint_ckpt_sha256", None),
                'keypoint_arch': getattr(args, "keypoint_arch", None),
                'keypoint_meta': getattr(args, "keypoint_meta", None),
                'vcrp_target_render_size': VCRP_TARGET_IMAGE_SIZE,
                'target_pos_jitter': args.target_pos_jitter,
                'target_rot_jitter_deg': args.target_rot_jitter_deg,
                'seed': args.seed,
            }, checkpoint_path)
            cleanup_ckpt(args.ckpt_dir, keep=3)  # Keep last 3 checkpoints

            if time.time() - start_time > 7.5 * 60 * 60:
                print(f"⏰ Time limit reached ({(time.time() - start_time)/3600:.1f} hours). Exiting...")
                break

        # Check OpenGL framebuffer. This is a hack to fix the renderer issue in robosuite.
        if not _framebuffer_ok():
            print("⚠️  Render fault detected; rebuilding context")
            env.reset()

        # Training
        train_history = []
        policy.train()
        if hasattr(train_dataloader.dataset, "set_epoch"):
            train_dataloader.dataset.set_epoch(epoch)
        for data in train_dataloader:
            with torch.autocast("cuda", dtype=torch.bfloat16) if args.use_fp16 else nullcontext():
                if args.policy_class == 'baseline':
                    forward_dict = policy(data, teacher=teacher)
                else:
                    forward_dict = policy(data)
                loss = forward_dict['loss']
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            wandb.log({'lr': optimizer.param_groups[0]['lr']}, step=epoch)
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            train_history.append(detach_dict(forward_dict))
        
        epoch_summary = compute_dict_mean(train_history)
        last_train_summary = epoch_summary
        for k, v in epoch_summary.items():
            wandb.log({f'train_{k}': v.item()}, step=epoch)

        pbar.update(1)
        epoch += 1

    pbar.close()
    env.close()
    wandb.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train ACT policy for robosuite environments")
    def str2bool(v): return str(v) == "1"

    # General config
    parser.add_argument('--name', type=str, default='oct16_open_source', help='name for the run')
    parser.add_argument('--dataset_dir', type=str, default=None,
                        help='Path to dataset directory (absolute). If None, defaults to policy_robosuite/demos')
    parser.add_argument('--dataset_suffix', type=str, default='liftrand_eef_delta')
    parser.add_argument('--dataset_path', type=str, default=None)
    parser.add_argument('--camera_poses_dir', type=str, default=None,
                        help='Path to camera poses directory (absolute). If None, defaults to policy_robosuite/camera_poses')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Path to checkpoints directory (absolute). If None, defaults to policy_robosuite/checkpoints/<name>')
    parser.add_argument('--policy_class', type=str, default='act', choices=['dp','act','smolvla','baseline'], help='policy class')
    parser.add_argument('--baseline_pool', type=str, default='spatial_softmax',
                        choices=['spatial_softmax', 'avgpool'],
                        help='baseline encoder per-view pooling; avgpool is the v1-parity ablation')
    parser.add_argument('--baseline_eval_agentview', type=str2bool, default=False,
                        help='baseline only: evaluate on the fixed agentview instead of the pose files')
    parser.add_argument('--recon_mode', type=str, default='none',
                        choices=list(RECON_MODES),
                        help='baseline only: training-time target-view reconstruction mode '
                             '(none=baseline, z_only=Exp A, single_plucker=Exp B, '
                             'multi_plucker=Exp C)')
    parser.add_argument('--recon_weight', type=float, default=RECON_WEIGHT,
                        help='lambda_a: weight of the L1 target-view reconstruction loss')
    parser.add_argument('--vcrp_enabled', type=str2bool, default=False,
                        help='baseline only: enable the training-only VCRP branch '
                             '(mutually exclusive with --recon_mode)')
    parser.add_argument('--keypoint_ckpt', type=str, default=None,
                        help='Stage-I E_kp.pth used as the frozen VCRP teacher')
    parser.add_argument('--vcrp_weight', type=float, default=VCRP_WEIGHT,
                        help='lambda_VCRP: weight of the keypoint heatmap loss')
    parser.add_argument('--vcrp_xy_weight', type=float, default=0.01,
                        help='weight of the direct student soft-argmax pixel '
                             'Huber anchor to the projected target keypoints')
    parser.add_argument('--vcrp_base_channels', type=int, default=256,
                        help='base channel width of the VCRP student decoder')
    parser.add_argument('--keypoint_object_center', type=str, default='auto',
                        choices=['auto', 'body', 'geom_mean'],
                        help='override the teacher metadata object-centre mode')
    parser.add_argument('--target_pos_jitter', type=float, default=TARGET_POS_JITTER,
                        help='target camera translation jitter in metres (camera-local, uniform +/-)')
    parser.add_argument('--target_rot_jitter_deg', type=float, default=TARGET_ROT_JITTER_DEG,
                        help='target camera per-axis rotation jitter in degrees')

    parser.add_argument('--num_episodes', default=200, type=int, help='num_episodes')
    parser.add_argument('--use_plucker', default=False, type=str2bool, help='use Plucker embeddings')

    # Camera pose config
    parser.add_argument('--train_poses_file', type=str, default='train_cameras.json', help='Path to training camera poses JSON (old flat format)')
    parser.add_argument('--test_poses_file', type=str, default='test_cameras.json', help='Path to test camera poses JSON (old flat format)')
    parser.add_argument('--pose_files', nargs='+', default=['train_cameras.json', 'test_cameras.json'], help='Pose files to evaluate on (default: test only)')
    parser.add_argument('--n', type=int, default=3, help='Number of cameras per window W(i) = [m*i, m*i + n)')
    parser.add_argument('--m', type=int, default=1, help='Stride for camera window W(i) = [m*i, m*i + n)')
    parser.add_argument('--num_side_cam', type=int, default=1, choices=[1,2], help='Number of side cams to use (1 or 2)')
    parser.add_argument('--default_cam', type=str2bool, default=False, help='When true, use default agentview pose for all cameras (duplicate if >1)')

    # Training config
    parser.add_argument('--batch_size', default=70, type=int, help='batch_size')
    parser.add_argument('--seed', default=0, type=int, help='seed')
    parser.add_argument('--num_epochs', default=30_001, type=int, help='num_epochs')
    parser.add_argument('--eval_start_epoch', type=int, default=20_000, help='start evaluating 50 at this epoch')
    parser.add_argument('--lr', type=float, default=2e-5, help='lr')
    parser.add_argument('--save_every', type=int, default=1000, help='save checkpoint every N epochs')
    parser.add_argument('--use_fp16', default=True, type=str2bool, help='use mixed precision bf16 training')
    
    # Dataloader config
    parser.add_argument('--transform', type=str, default='crop', choices=['crop', 'id', 'crop_jitter'], 
                        help='Image transformation type')
    parser.add_argument('--prob_drop_proprio', default=1., type=float, help='probability to drop proprio')
    parser.add_argument('--use_cam_pose', default=False, type=str2bool, help='otherwise mask to 0')
    parser.add_argument('--original', default=False, type=str2bool, help='visually same as original lift')


    # ACT model config
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--latent_drop_prob', type=float, default=0.0, help='drop probability for RGB latents in backbone')
    parser.add_argument('--kl_weight', type=float, default=1.0, help='KL Weight')
    parser.add_argument('--chunk_size', type=int, default=30, help='chunk_size')
    parser.add_argument('--hidden_dim', type=int, default=512, help='hidden_dim')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight_decay')
    parser.add_argument('--obs_dim', type=int, default=7, help='observation dimension')
    
    
    parser.add_argument('--nheads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--ffn_dim', type=int, default=2048, help='feedforward network dimension')
    parser.add_argument('--enc_layers', type=int, default=4, help='number of encoder layers')
    parser.add_argument('--dec_layers', type=int, default=7, help='number of decoder layers')
    parser.add_argument('--pre_norm', type=bool, default=True, help='use pre-normalization')
    parser.add_argument('--activation', default='relu', help='activation function')

    # Backbone config
    parser.add_argument('--backbone', default='late_imagenet', help='backbone: resnet, linear')
    parser.add_argument('--patch_size', type=int, default=8, help='patch size')

    # Evaluation config
    parser.add_argument('--eval_every', type=int, default=1000, help='evaluate every N epochs')
    parser.add_argument('--eval_episodes', type=int, default=10, help='number of evaluation episodes')
    parser.add_argument('--eval_final_episodes', type=int, default=50,
                        help='episodes per pose set once epoch > eval_start_epoch')
    parser.add_argument('--eval_max_steps', type=int, default=300, help='max steps per evaluation episode')
    parser.add_argument('--eval_save_n_video', type=int, default=10, help='save the first n videos for each evaluation epoch')

    # SmolVLA finetuning flags
    parser.add_argument('--freeze_vision_encoder', type=str2bool, default=False, help='freeze the vision encoder (SigLIP)')
    parser.add_argument('--train_expert_only', type=str2bool, default=False, help='train only the action expert; freeze VLM')

    args = parser.parse_args()

    group = args.name[:-7] # remove the seed from the name

    # Anchor paths under the module root (policy_robosuite)
    MODULE_ROOT = Path(__file__).resolve().parent

    # dataset_dir -> dataset_path
    if args.dataset_dir is None:
        args.dataset_dir = str((MODULE_ROOT / "demos").resolve())
    args.dataset_path = os.path.join(args.dataset_dir, args.dataset_suffix + ".hdf5")

    # camera poses dir
    if args.camera_poses_dir is None:
        args.camera_poses_dir = str((MODULE_ROOT / "camera_poses").resolve())
    if not hasattr(args, 'ckpt_dir') or args.ckpt_dir is None:
        args.ckpt_dir = str((MODULE_ROOT / "checkpoints" / args.name).resolve())
    os.makedirs(args.ckpt_dir, exist_ok=True)
    
    # Save config
    config_path = os.path.join(args.ckpt_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    # Check for existing checkpoint to resume
    ckpt_path = get_last_ckpt(args.ckpt_dir)
    
    if ckpt_path is not None:
        print(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path)
        if args.policy_class == 'baseline' and not ckpt.get('eef_hist_norm', False):
            raise RuntimeError(
                "This baseline checkpoint predates EEF-history normalisation; "
                "resuming would silently change the FiLM input scale. "
                "Retrain with a fresh --name."
            )
        if args.policy_class == 'baseline' and args.vcrp_enabled:
            if not args.keypoint_ckpt:
                raise RuntimeError("--vcrp_enabled requires --keypoint_ckpt")
            if args.recon_mode != 'none':
                raise RuntimeError(
                    "--vcrp_enabled is mutually exclusive with --recon_mode"
                )
            args.keypoint_arch = _peek_keypoint_arch(args.keypoint_ckpt)
        selected_arch = baseline_arch_name(
            args.baseline_pool,
            args.recon_mode,
            bool(getattr(args, "vcrp_enabled", False)),
            getattr(args, "keypoint_arch", None),
        )
        if args.policy_class == 'baseline' and ckpt.get('baseline_arch') != selected_arch:
            raise RuntimeError(
                "This baseline checkpoint was trained with a different encoder "
                "architecture (checkpoint 'baseline_arch' != "
                f"{selected_arch!r}); its state_dict is incompatible. Retrain "
                "with a fresh --name."
            )
        if (
            args.policy_class == 'baseline'
            and ckpt.get('recon_mode', 'none') != args.recon_mode
        ):
            raise RuntimeError(
                "This baseline checkpoint was trained with recon_mode="
                f"{ckpt.get('recon_mode', 'none')!r}, but --recon_mode is "
                f"{args.recon_mode!r}; retrain or resume with the matching mode."
            )
        if (
            args.policy_class == 'baseline'
            and bool(ckpt.get('vcrp_enabled', False)) != bool(args.vcrp_enabled)
        ):
            raise RuntimeError(
                "This baseline checkpoint was trained with vcrp_enabled="
                f"{ckpt.get('vcrp_enabled', False)!r}, but --vcrp_enabled is "
                f"{args.vcrp_enabled!r}; retrain or resume with the matching mode."
            )
        if args.policy_class == 'baseline' and args.vcrp_enabled:
            saved_hash = ckpt.get('keypoint_ckpt_sha256')
            current_hash = _sha256_file(args.keypoint_ckpt)
            if saved_hash and saved_hash != current_hash:
                raise RuntimeError(
                    "The Stage-I keypoint checkpoint changed since this run "
                    "started; refusing to resume with a different teacher "
                    f"({args.keypoint_ckpt})."
                )
        wandb_id = ckpt['wandb_id']
        wandb.init(project='test', id=wandb_id, resume='must', group=group)
        main(args, ckpt)
    else:
        print(f"Starting new training run: {args.name}")
        wandb.init(project='test', name=args.name, config=vars(args), group=group)
        main(args)
