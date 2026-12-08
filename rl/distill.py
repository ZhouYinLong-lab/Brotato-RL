from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from rl.env.brotato_env import BrotatoEnv
from rl.models.entity_attention import EntityAttentionActorCritic, ModelConfig
from rl.models.student_mlp import StudentConfig, StudentMLP
from rl.protocol import ProtocolSpec


def collect_teacher_dataset(
    *,
    teacher: EntityAttentionActorCritic,
    student_ref: StudentMLP,
    godot_exe: str,
    project_dir: str,
    port: int,
    wave: int,
    through_wave: int | None = None,
    character_id: str,
    weapon_id: str,
    frame_skip: int,
    num_steps: int,
    explore_eps: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    action_mode = teacher.cfg.action_mode
    env = BrotatoEnv(
        godot_exe=godot_exe,
        project_dir=project_dir,
        port=port,
        launch_godot=True,
        render_mode="none",
        action_mode=action_mode,
        frame_skip=frame_skip,
        wave=wave,
        multi_wave=through_wave is not None,
        character_id=character_id,
        weapon_id=weapon_id,
    )
    xs = np.zeros((num_steps, student_ref.input_dim), dtype=np.float32)
    out_dim = student_ref.output_dim
    ys = np.zeros((num_steps, out_dim), dtype=np.float32)
    wave_ids = np.empty(num_steps, dtype=np.int32)
    episode_ids = np.empty(num_steps, dtype=np.int32)

    try:
        obs, info = env.reset(seed=777)
        rng = np.random.default_rng(777)
        episodes = 0
        for i in range(num_steps):
            obs_t = {
                k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                for k, v in obs.items()
            }
            with torch.no_grad():
                flat_x = student_ref.flatten_obs(obs_t).squeeze(0).cpu().numpy()
                raw_out = teacher.get_policy_logits(obs_t).squeeze(0)
                if action_mode == "continuous":
                    target = torch.tanh(raw_out)
                else:
                    target = raw_out

            xs[i] = flat_x
            ys[i] = target.cpu().numpy()
            wave_ids[i] = info.get("wave", wave)
            episode_ids[i] = episodes

            # 以小概率注入随机动作，覆盖偏离轨道后的恢复状态
            if rng.random() < explore_eps:
                if action_mode == "discrete":
                    step_action = int(rng.integers(out_dim))
                else:
                    step_action = rng.uniform(-1.0, 1.0, size=out_dim).astype(np.float32)
            elif action_mode == "discrete":
                step_action = int(torch.argmax(target).item())
            else:
                step_action = target.cpu().numpy()

            obs, _, terminated, truncated, info = env.step(step_action)
            target_cleared = through_wave is not None and info.get("cleared_wave") == through_wave
            if terminated or truncated or target_cleared:
                episodes += 1
                if i + 1 < num_steps:
                    obs, info = env.reset(seed=777 + episodes)

            if (i + 1) % 5000 == 0 or (i + 1) == num_steps:
                print(f"[Collect] {i + 1:,}/{num_steps:,} steps ({episodes} episodes)")
    finally:
        env.close()

    waves, counts = np.unique(wave_ids, return_counts=True)
    samples_per_wave = dict(zip(waves.tolist(), counts.tolist()))
    print("[Collect] Samples per wave:", samples_per_wave)
    if through_wave is not None:
        missing_waves = sorted(set(range(wave, through_wave + 1)) - samples_per_wave.keys())
        if missing_waves:
            raise ValueError(f"Teacher rollouts did not sample requested waves: {missing_waves}")
    return xs, ys, wave_ids, episode_ids


def train_student(
    *,
    xs: np.ndarray,
    ys: np.ndarray,
    spec: ProtocolSpec,
    student_cfg: StudentConfig,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
    ce_weight: float,
    device: torch.device,
    episode_ids: np.ndarray | None = None,
) -> tuple[StudentMLP, dict[str, float]]:
    rng = np.random.default_rng(42)
    episodes = np.unique(episode_ids) if episode_ids is not None else []
    if len(episodes) >= 2:
        validation_episodes = rng.permutation(episodes)[:max(1, len(episodes) // 10)]
        validation_mask = np.isin(episode_ids, validation_episodes)
        val_idx = np.flatnonzero(validation_mask)
        train_idx = np.flatnonzero(~validation_mask)
    else:
        perm = rng.permutation(len(xs))
        n_val = max(1, len(xs) // 10)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

    train_ds = TensorDataset(
        torch.from_numpy(xs[train_idx]),
        torch.from_numpy(ys[train_idx]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(xs[val_idx]),
        torch.from_numpy(ys[val_idx]),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    student = StudentMLP(spec, student_cfg).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_loss = float("inf")
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        student.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            pred = student.forward_flat(bx)

            if student_cfg.action_mode == "discrete":
                log_p = F.log_softmax(pred / temperature, dim=-1)
                q = F.softmax(by / temperature, dim=-1)
                kl = F.kl_div(log_p, q, reduction="batchmean") * (temperature * temperature)
                hard_targets = torch.argmax(by, dim=-1)
                ce = F.cross_entropy(pred, hard_targets)
                loss = kl + ce_weight * ce
            else:
                loss = F.mse_loss(pred, by)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * bx.size(0)

        scheduler.step()

        # 验证集评估
        student.eval()
        val_loss_sum = 0.0
        val_agree = 0
        val_count = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = by.to(device)
                pred = student.forward_flat(bx)
                if student_cfg.action_mode == "discrete":
                    log_p = F.log_softmax(pred / temperature, dim=-1)
                    q = F.softmax(by / temperature, dim=-1)
                    kl = F.kl_div(log_p, q, reduction="batchmean") * (temperature * temperature)
                    ce = F.cross_entropy(pred, torch.argmax(by, dim=-1))
                    loss = kl + ce_weight * ce
                    val_agree += int((torch.argmax(pred, dim=-1) == torch.argmax(by, dim=-1)).sum().item())
                else:
                    loss = F.mse_loss(pred, by)
                val_loss_sum += loss.item() * bx.size(0)
                val_count += bx.size(0)

        train_loss = train_loss_sum / max(1, len(train_ds))
        val_loss = val_loss_sum / max(1, val_count)
        agree_pct = (100.0 * val_agree / max(1, val_count)) if student_cfg.action_mode == "discrete" else 0.0

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            best_metrics = {"val_loss": val_loss, "val_agree_pct": agree_pct}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            extra = f" | top1_agree={agree_pct:.1f}%" if student_cfg.action_mode == "discrete" else ""
            print(f"[Epoch {epoch:02d}/{epochs}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f}{extra}")

    assert best_state is not None
    student.load_state_dict(best_state)
    return student, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Teacher Attention policy into lightweight StudentMLP")
    parser.add_argument("--teacher-ckpt", type=str, default=None, help="Path to PPO teacher checkpoint (.pt)")
    parser.add_argument("--godot-exe", type=str, default=None, help="Path to Godot 3.5 executable")
    parser.add_argument("--project-dir", type=str, default=None, help="Path to unpacked brotato_src")
    parser.add_argument("--collect-steps", type=int, default=60000, help="Teacher rollout steps to collect")
    parser.add_argument("--explore-eps", type=float, default=0.08, help="Random exploration rate during collection")
    parser.add_argument("--save-dataset", type=str, default=None, help="Optional path to cache .npz dataset")
    parser.add_argument("--load-dataset", type=str, default=None, help="Load cached .npz dataset instead of running Godot")
    parser.add_argument("--action-mode", type=str, default="discrete", choices=["discrete", "continuous"])
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[96, 64])
    parser.add_argument("--k-enemies", type=int, default=12)
    parser.add_argument("--k-projectiles", type=int, default=12)
    parser.add_argument("--k-spawns", type=int, default=6)
    parser.add_argument("--k-pickups", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--ce-weight", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=5200)
    parser.add_argument("--wave", type=int, default=1)
    parser.add_argument(
        "--through-wave", type=int,
        help="Collect from --wave through this wave, carrying shop purchases forward",
    )
    parser.add_argument("--frame-skip", type=int, default=3)
    parser.add_argument("--character-id", type=str, default="character_well_rounded")
    parser.add_argument("--weapon-id", type=str, default="weapon_smg_1")
    parser.add_argument("--output", type=str, default="checkpoints/student_best.pt")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.through_wave is not None and not (1 <= args.wave <= args.through_wave <= 20):
        parser.error("--through-wave requires 1 <= --wave <= --through-wave <= 20")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    spec = ProtocolSpec.load()

    if args.load_dataset:
        data = np.load(args.load_dataset)
        xs = data["xs"]
        ys = data["ys"]
        episode_ids = data["episode_ids"] if "episode_ids" in data else None
        action_mode = str(data["action_mode"].item()) if "action_mode" in data else args.action_mode
        student_cfg = StudentConfig(
            k_enemies=int(data["k_enemies"].item()) if "k_enemies" in data else args.k_enemies,
            k_projectiles=int(data["k_projectiles"].item()) if "k_projectiles" in data else args.k_projectiles,
            k_spawns=int(data["k_spawns"].item()) if "k_spawns" in data else args.k_spawns,
            k_pickups=int(data["k_pickups"].item()) if "k_pickups" in data else args.k_pickups,
            hidden_dims=tuple(args.hidden_dims),
            action_mode=action_mode,
        )
        print(f"[Load] Loaded dataset {args.load_dataset} | samples={len(xs):,}")
    else:
        if not args.teacher_ckpt or not args.godot_exe or not args.project_dir:
            raise ValueError("Provide --teacher-ckpt, --godot-exe, and --project-dir (or use --load-dataset)")

        ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        teacher_cfg = ModelConfig(**ckpt["model_cfg"])
        teacher = EntityAttentionActorCritic(spec, teacher_cfg).to(device)
        teacher.load_state_dict(ckpt["model_state_dict"])
        teacher.eval()

        student_cfg = StudentConfig(
            k_enemies=args.k_enemies,
            k_projectiles=args.k_projectiles,
            k_spawns=args.k_spawns,
            k_pickups=args.k_pickups,
            hidden_dims=tuple(args.hidden_dims),
            action_mode=teacher_cfg.action_mode,
        )
        student_ref = StudentMLP(spec, student_cfg).to(device)

        xs, ys, wave_ids, episode_ids = collect_teacher_dataset(
            teacher=teacher,
            student_ref=student_ref,
            godot_exe=args.godot_exe,
            project_dir=args.project_dir,
            port=args.port,
            wave=args.wave,
            through_wave=args.through_wave,
            character_id=args.character_id,
            weapon_id=args.weapon_id,
            frame_skip=args.frame_skip,
            num_steps=args.collect_steps,
            explore_eps=args.explore_eps,
            device=device,
        )

        if args.save_dataset:
            save_p = Path(args.save_dataset)
            save_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                save_p,
                xs=xs,
                ys=ys,
                wave_ids=wave_ids,
                episode_ids=episode_ids,
                action_mode=np.array(student_cfg.action_mode),
                k_enemies=np.array(student_cfg.k_enemies),
                k_projectiles=np.array(student_cfg.k_projectiles),
                k_spawns=np.array(student_cfg.k_spawns),
                k_pickups=np.array(student_cfg.k_pickups),
            )
            print(f"[Saved] Dataset written to {save_p}")

    student, metrics = train_student(
        xs=xs,
        ys=ys,
        spec=spec,
        student_cfg=student_cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        ce_weight=args.ce_weight,
        device=device,
        episode_ids=episode_ids,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "protocol_version": spec.version,
            "student_cfg": student_cfg.to_dict(),
            "model_state_dict": student.state_dict(),
            "metrics": metrics,
            "teacher_ckpt": args.teacher_ckpt,
        },
        out_path,
    )
    print(f"[OK] Saved distilled student ({student.count_parameters():,} params) -> {out_path} | {metrics}")


if __name__ == "__main__":
    main()
