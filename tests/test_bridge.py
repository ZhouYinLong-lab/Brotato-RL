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
) -> BrotatoEnv:
    return BrotatoEnv(
        godot_exe=godot_exe,
        project_dir=project_dir,
        port=port,
        launch_godot=launch_godot,
        render_mode=render_mode,
        frame_skip=frame_skip,
        wave=wave,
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
    )
    try:
        if args.check_env:
            print("[Test] Running Gymnasium check_env...")
            check_env(env, skip_render_check=True)
            print("[OK] Gymnasium check_env passed!")

        for ep in range(args.resets):
            obs, info = env.reset(seed=42 + ep)
            start_pos = obs["player"][:2].copy()
            ep_ret = 0.0
            t0 = time.perf_counter()
            steps = 0

            for _ in range(args.steps):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += reward
                steps += 1
                if terminated or truncated:
                    break

            elapsed = max(1e-6, time.perf_counter() - t0)
            end_pos = obs["player"][:2]
            moved = float(np.linalg.norm(end_pos - start_pos))
            print(
                f"[Episode {ep + 1}/{args.resets}] steps={steps} | "
                f"SPS={steps / elapsed:.1f} | return={ep_ret:.2f} | "
                f"delta_pos={moved:.3f} | counts={info['counts']} | "
                f"mat={info['ep_materials']:.0f} | dmg={info['ep_damage']:.1f}"
            )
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
    args = parser.parse_args()

    if args.workers > 1:
        run_vector_benchmark(args)
    else:
        run_single_test(args)


if __name__ == "__main__":
    main()
