from __future__ import annotations

import argparse
import time
from functools import partial

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from rl.env.brotato_env import BrotatoEnv


def make_env(
    godot_exe: str | None,
    project_dir: str | None,
    port: int,
    launch_godot: bool,
    render_mode: str,
    frame_skip: int,
    wave: int,
    scaled_loadout: bool,
) -> BrotatoEnv:
    return BrotatoEnv(
        godot_exe=godot_exe,
        project_dir=project_dir,
        port=port,
        launch_godot=launch_godot,
        render_mode=render_mode,
        frame_skip=frame_skip,
        wave=wave,
        scaled_loadout=scaled_loadout,
    )


def run_single_test(args: argparse.Namespace) -> None:
    env = make_env(
        args.godot_exe,
        args.project_dir,
        args.base_port,
        not args.attach,
        "human" if args.render else "none",
        args.frame_skip,
        args.wave,
        args.scaled_loadout,
    )
    try:
        if args.check_env:
            print("[Test] Running Gymnasium check_env...")
            check_env(env, skip_render_check=True)
            print("[OK] Gymnasium check_env passed!")

        activity = set()
        for ep in range(args.resets):
            obs, info = env.reset(seed=42 + ep)
            env.action_space.seed(42 + ep)
            start_pos = obs["player"][:2].copy()
            start_hp = obs["player"][6] * env.protocol.normalization["hp_scale"]
            peak_counts = info["counts"].copy()
            first_projectile_tick = None
            patrol_side = 0
            ep_ret = 0.0
            t0 = time.perf_counter()
            terminated = truncated = False

            for _ in range(args.steps):
                if args.policy == "patrol":
                    # Turn clockwise about 240 world units from each wall.
                    if obs["player"][(10, 12, 9, 11)[patrol_side]] <= 0.2:
                        patrol_side = (patrol_side + 1) % 4
                    action = (3, 5, 7, 1)[patrol_side]
                else:
                    action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += reward
                for name, count in info["counts"].items():
                    peak_counts[name] = max(peak_counts[name], count)
                if first_projectile_tick is None and info["counts"]["projectiles"] > 0:
                    first_projectile_tick = info["tick"]
                if terminated or truncated:
                    break

            elapsed = max(1e-6, time.perf_counter() - t0)
            end_pos = obs["player"][:2]
            moved = float(np.linalg.norm(end_pos - start_pos))
            steps = info["ep_steps"]
            sim_seconds = info["tick"] / 60
            first_projectile = (
                f"{first_projectile_tick / 60:.2f}s" if first_projectile_tick is not None else "none"
            )
            outcome = "died" if terminated else "cleared" if truncated else "step limit"
            print(
                f"[Wave {args.wave}, episode {ep + 1}/{args.resets}] steps={steps} | "
                f"sim={sim_seconds:.2f}s | outcome={outcome} | max_hp={start_hp:.0f} | "
                f"SPS={steps / elapsed:.1f} | return={ep_ret:.2f} | "
                f"delta_pos={moved:.3f} | peaks={peak_counts} | first shot={first_projectile} | "
                f"kills={info['ep_kills']:.0f} | mat={info['ep_materials']:.0f} | "
                f"dmg={info['ep_damage']:.1f}"
            )
            activity.update(name for name, count in peak_counts.items() if count > 0)
            if info["ep_materials"] > 0:
                activity.add("materials")

        missing = set(args.require_activity) - activity
        if missing:
            raise AssertionError(f"No activity observed for {', '.join(sorted(missing))}")
    finally:
        env.close()


def run_vector_benchmark(args: argparse.Namespace) -> None:
    env_fns = [
        partial(
            make_env,
            args.godot_exe,
            args.project_dir,
            args.base_port + i,
            True,
            "none",
            args.frame_skip,
            args.wave,
            args.scaled_loadout,
        )
        for i in range(args.workers)
    ]
    envs = gym.vector.AsyncVectorEnv(env_fns)
    try:
        print(f"[Benchmark] Launching {args.workers} headless Godot workers...")
        envs.reset(seed=123)
        t0 = time.perf_counter()
        total_steps = 0
        for _ in range(args.steps):
            actions = envs.action_space.sample()
            envs.step(actions)
            total_steps += args.workers
        elapsed = max(1e-6, time.perf_counter() - t0)
        print(
            f"[OK] {args.workers} workers x {args.steps} iters = {total_steps} steps "
            f"in {elapsed:.2f}s | Aggregate SPS = {total_steps / elapsed:.1f}"
        )
    finally:
        envs.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroTato Godot TCP bridge test & benchmark")
    parser.add_argument("--godot-exe", type=str, default=None, help="Path to Godot 3.5 executable")
    parser.add_argument("--project-dir", type=str, default=None, help="Path to unpacked brotato_src")
    parser.add_argument("--attach", action="store_true", help="Attach to running Godot editor")
    parser.add_argument("--render", action="store_true", help="Show game window (single worker)")
    parser.add_argument("--check-env", action="store_true", help="Run gymnasium check_env")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--steps", type=int, default=300, help="Steps per episode / benchmark")
    parser.add_argument("--resets", type=int, default=3, help="Number of consecutive resets")
    parser.add_argument("--base-port", type=int, default=5001, help="Base TCP port")
    parser.add_argument("--frame-skip", type=int, default=3, help="Physics frames per action")
    parser.add_argument("--wave", type=int, default=1, help="Target wave number")
    parser.add_argument(
        "--scaled-loadout", action="store_true",
        help="Enable the wave-scaled loadout when launching Godot",
    )
    parser.add_argument("--policy", choices=["random", "patrol"], default="random")
    parser.add_argument(
        "--require-activity", nargs="+", default=[],
        choices=["enemies", "projectiles", "spawns", "pickups", "materials"],
        help="Require each listed signal to be nonzero at least once across the single-worker test",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.resets < 1:
        parser.error("--steps and --resets must be positive")
    if args.workers > 1 and args.require_activity:
        parser.error("--require-activity needs a single worker")
    if args.attach and args.scaled_loadout:
        parser.error("Start the attached Godot process with --rl-scaled-loadout")

    if args.workers > 1:
        run_vector_benchmark(args)
    else:
        run_single_test(args)


if __name__ == "__main__":
    main()
