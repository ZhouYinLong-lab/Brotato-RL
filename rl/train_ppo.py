from __future__ import annotations

import argparse
import random
import time
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.tensorboard import SummaryWriter

from rl.env.brotato_env import BrotatoEnv
from rl.models.entity_attention import EntityAttentionActorCritic, ModelConfig
from rl.protocol import ProtocolSpec


def make_env_fn(
    godot_exe: str,
    project_dir: str,
    port: int,
    env_cfg: dict[str, Any],
    reward_cfg: dict[str, Any],
    render_mode: str = "none",
    worker_index: int = 0,
) -> gym.Env:
    env = BrotatoEnv(
        godot_exe=godot_exe,
        project_dir=project_dir,
        port=port,
        launch_godot=True,
        render_mode=render_mode,
        action_mode=str(env_cfg.get("action_mode", "discrete")),
        frame_skip=int(env_cfg.get("frame_skip", 3)),
        wave=env_cfg.get("wave", 1),
        character_id=env_cfg.get("character_id", "character_well_rounded"),
        weapon_id=env_cfg.get("weapon_id", "weapon_smg_1"),
        zone=env_cfg.get("zone", 0),
        reward_config=reward_cfg,
        startup_timeout=float(env_cfg.get("startup_timeout", 60.0)),
        startup_delay=worker_index * float(env_cfg.get("worker_startup_delay", 0.0)),
        fast_simulation=bool(env_cfg.get("fast_simulation", True)),
        scaled_loadout=bool(env_cfg.get("scaled_loadout", False)),
        multi_wave=bool(env_cfg.get("multi_wave", False)),
    )
    return gym.wrappers.RecordEpisodeStatistics(env)


def _dict_obs_to_torch(obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in obs.items()}


def _extract_episode_stats(infos: dict[str, Any]) -> list[dict[str, float]]:
    """兼容 Gymnasium 0.29 (final_info) 与 1.0+ (_episode / episode) 的统计提取。"""
    results: list[dict[str, float]] = []
    if "final_info" in infos:
        for item in infos["final_info"]:
            if isinstance(item, dict) and "episode" in item:
                ep = item["episode"]
                results.append(
                    {
                        "return": float(np.asarray(ep["r"]).item()),
                        "length": float(np.asarray(ep["l"]).item()),
                        "materials": float(item.get("ep_materials", 0.0)),
                        "damage": float(item.get("ep_damage", 0.0)),
                        "kills": float(item.get("ep_kills", 0.0)),
                    }
                )
    elif "episode" in infos:
        ep = infos["episode"]
        mask = infos.get("_episode", np.ones_like(ep["r"], dtype=bool))
        for idx, flag in enumerate(mask):
            if flag:
                results.append(
                    {
                        "return": float(ep["r"][idx]),
                        "length": float(ep["l"][idx]),
                        "materials": float(infos["ep_materials"][idx]) if "ep_materials" in infos else 0.0,
                        "damage": float(infos["ep_damage"][idx]) if "ep_damage" in infos else 0.0,
                        "kills": float(infos["ep_kills"][idx]) if "ep_kills" in infos else 0.0,
                    }
                )
    return results


def evaluate_checkpoint(
    ckpt_path: Path,
    cfg: dict[str, Any],
    godot_exe: str,
    project_dir: str,
    episodes: int,
    device: torch.device,
) -> None:
    spec = ProtocolSpec.load()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    agent = EntityAttentionActorCritic(spec, model_cfg).to(device)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()

    env = make_env_fn(
        godot_exe=godot_exe,
        project_dir=project_dir,
        port=int(cfg["env"].get("base_port", 5100)),
        env_cfg=cfg["env"],
        reward_cfg=cfg["reward"],
        render_mode="human",
    )
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=1000 + ep)
            done = False
            ep_ret = 0.0
            steps = 0
            while not done:
                obs_t = {
                    k: torch.as_tensor(v, dtype=torch.float32, device=device).unsqueeze(0)
                    for k, v in obs.items()
                }
                with torch.no_grad():
                    action, _, _, _ = agent.get_action_and_value(obs_t, deterministic=True)
                act_np = action.squeeze(0).cpu().numpy()
                obs, reward, terminated, truncated, info = env.step(
                    int(act_np) if model_cfg.action_mode == "discrete" else act_np
                )
                ep_ret += float(reward)
                steps += 1
                done = terminated or truncated
            print(
                f"[Eval {ep + 1}/{episodes}] return={ep_ret:.2f} | steps={steps} | "
                f"cleared={info.get('wave_cleared', False)} | "
                f"mat={info.get('ep_materials', 0.0):.0f} | dmg={info.get('ep_damage', 0.0):.1f}"
            )
    finally:
        env.close()


def train(args: argparse.Namespace) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.num_envs is not None:
        cfg["env"]["num_envs"] = args.num_envs
    if args.total_timesteps is not None:
        cfg["ppo"]["total_timesteps"] = args.total_timesteps

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    if args.eval_checkpoint:
        evaluate_checkpoint(
            Path(args.eval_checkpoint),
            cfg,
            args.godot_exe,
            args.project_dir,
            args.eval_episodes,
            device,
        )
        return

    env_cfg = cfg["env"]
    reward_cfg = cfg["reward"]
    ppo_cfg = cfg["ppo"]
    action_mode = str(env_cfg.get("action_mode", "discrete"))
    num_envs = int(env_cfg["num_envs"])
    num_steps = int(ppo_cfg["num_steps"])
    batch_size = num_envs * num_steps
    num_minibatches = int(ppo_cfg["num_minibatches"])
    minibatch_size = batch_size // num_minibatches
    total_timesteps = int(ppo_cfg["total_timesteps"])
    num_updates = max(1, total_timesteps // batch_size)

    run_name = f"{cfg.get('exp_name', 'neurotato')}_{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    ckpt_dir = Path("checkpoints") / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    spec = ProtocolSpec.load()
    model_cfg = ModelConfig.from_dict(cfg.get("model"), action_mode=action_mode)
    agent = EntityAttentionActorCritic(spec, model_cfg).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=float(ppo_cfg["learning_rate"]), eps=1e-5)

    start_global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_global_step = int(ckpt.get("global_step", 0))
        print(f"[Resume] Loaded checkpoint from {args.resume} (step={start_global_step})")

    print(
        f"[NeuroTato PPO] device={device} | params={agent.count_parameters():,} | "
        f"envs={num_envs} | batch={batch_size} | updates={num_updates}"
    )

    base_port = int(env_cfg.get("base_port", 5100))
    env_fns = [
        partial(
            make_env_fn,
            args.godot_exe,
            args.project_dir,
            base_port + i,
            env_cfg,
            reward_cfg,
            "human" if (args.render_first and i == 0) else "none",
            worker_index=i,
        )
        for i in range(num_envs)
    ]
    envs = gym.vector.AsyncVectorEnv(env_fns)

    try:
        # Rollout 缓冲区（按 Dict 键预分配）
        obs_buf: dict[str, torch.Tensor] = {
            k: torch.zeros((num_steps, num_envs, *space.shape), dtype=torch.float32, device=device)
            for k, space in envs.single_observation_space.spaces.items()
        }
        if action_mode == "discrete":
            actions_buf = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
        else:
            actions_buf = torch.zeros((num_steps, num_envs, 2), dtype=torch.float32, device=device)
        logprobs_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        rewards_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        dones_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        values_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)

        global_step = start_global_step
        start_time = time.perf_counter()
        next_obs_np, _ = envs.reset(seed=seed)
        next_obs = _dict_obs_to_torch(next_obs_np, device)
        next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

        best_return = -1e9
        recent_returns: list[float] = []

        for update in range(1, num_updates + 1):
            if bool(ppo_cfg.get("anneal_lr", True)):
                frac = 1.0 - (update - 1.0) / num_updates
                optimizer.param_groups[0]["lr"] = frac * float(ppo_cfg["learning_rate"])

            for step in range(num_steps):
                global_step += num_envs
                for k in obs_buf:
                    obs_buf[k][step] = next_obs[k]
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                values_buf[step] = value
                actions_buf[step] = action
                logprobs_buf[step] = logprob

                step_action = action.cpu().numpy()
                next_obs_np, reward_np, term_np, trunc_np, infos = envs.step(step_action)
                done_np = np.logical_or(term_np, trunc_np)

                rewards_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
                next_obs = _dict_obs_to_torch(next_obs_np, device)
                next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

                for ep in _extract_episode_stats(infos):
                    recent_returns.append(ep["return"])
                    if len(recent_returns) > 50:
                        recent_returns.pop(0)
                    writer.add_scalar("charts/episodic_return", ep["return"], global_step)
                    writer.add_scalar("charts/episodic_length", ep["length"], global_step)
                    writer.add_scalar("eval/materials", ep["materials"], global_step)
                    writer.add_scalar("eval/damage_taken", ep["damage"], global_step)
                    writer.add_scalar("eval/kills", ep["kills"], global_step)

            # GAE Advantage 计算
            gamma = float(ppo_cfg["gamma"])
            gae_lambda = float(ppo_cfg["gae_lambda"])
            with torch.no_grad():
                next_value = agent.get_value(next_obs)
                advantages = torch.zeros_like(rewards_buf)
                lastgaelam = torch.zeros(num_envs, dtype=torch.float32, device=device)
                for t in reversed(range(num_steps)):
                    if t == num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[t + 1]
                        nextvalues = values_buf[t + 1]
                    delta = rewards_buf[t] + gamma * nextvalues * nextnonterminal - values_buf[t]
                    lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + values_buf

            # 展平 batch
            b_obs = {k: v.reshape((-1, *v.shape[2:])) for k, v in obs_buf.items()}
            b_actions = actions_buf.reshape((-1, *actions_buf.shape[2:]))
            b_logprobs = logprobs_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            clip_coef = float(ppo_cfg["clip_coef"])
            ent_coef = float(ppo_cfg["ent_coef"])
            vf_coef = float(ppo_cfg["vf_coef"])
            max_grad_norm = float(ppo_cfg["max_grad_norm"])
            target_kl = ppo_cfg.get("target_kl", None)

            b_inds = np.arange(batch_size)
            approx_kl = torch.tensor(0.0, device=device)
            for _ in range(int(ppo_cfg["update_epochs"])):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    mb_obs = {k: v[mb_inds] for k, v in b_obs.items()}
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        mb_obs, b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()

                    mb_adv = b_advantages[mb_inds]
                    if bool(ppo_cfg.get("norm_adv", True)):
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if bool(ppo_cfg.get("clip_vloss", True)):
                        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds], -clip_coef, clip_coef
                        )
                        v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()

                if target_kl is not None and approx_kl.item() > float(target_kl):
                    break

            sps = int((global_step - start_global_step) / max(1e-6, time.perf_counter() - start_time))
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)

            mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            if update % 5 == 0 or update == 1:
                print(
                    f"[Update {update}/{num_updates}] step={global_step:,} | SPS={sps} | "
                    f"mean_ret50={mean_ret:.2f} | pg={pg_loss.item():.4f} | "
                    f"vf={v_loss.item():.4f} | ent={entropy_loss.item():.3f} | kl={approx_kl.item():.4f}"
                )

            save_payload = {
                "global_step": global_step,
                "model_cfg": vars(model_cfg),
                "model_state_dict": agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": cfg,
            }
            if update % int(ppo_cfg.get("save_interval_updates", 25)) == 0 or update == num_updates:
                torch.save(save_payload, ckpt_dir / "latest.pt")
            if len(recent_returns) >= 10 and mean_ret > best_return:
                best_return = mean_ret
                torch.save(save_payload, ckpt_dir / "best.pt")
    finally:
        envs.close()
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuroTato combat policy via PPO")
    parser.add_argument("--config", type=str, default="configs/ppo_default.yaml")
    parser.add_argument("--godot-exe", type=str, required=True, help="Path to Godot 3.5 executable")
    parser.add_argument("--project-dir", type=str, required=True, help="Path to unpacked brotato_src")
    parser.add_argument("--num-envs", type=int, default=None, help="Override parallel worker count")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override total timesteps")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume training")
    parser.add_argument("--eval-checkpoint", type=str, default=None, help="Watch trained model play")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--render-first", action="store_true", help="Render worker 0 during training")
    parser.add_argument("--cpu", action="store_true", help="Force CPU")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
