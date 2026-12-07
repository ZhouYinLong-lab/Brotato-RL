from __future__ import annotations

import atexit
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

from rl.env.reward import RewardConfig, RewardShaper
from rl.protocol import (
    ProtocolSpec,
    ShopAction,
    ShopActionKind,
    ShopState,
    StatePacket,
    decode_shop_state,
    decode_state,
    encode_close,
    encode_reset,
    encode_shop_action,
    encode_step_continuous,
    encode_step_discrete,
    recv_frame,
    send_frame,
)
from rl.shop import ShopPolicy, SynergyShopPolicy


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class BrotatoEnv(gym.Env):
    metadata = {"render_modes": ["human", "none"], "render_fps": 20}

    def __init__(
        self,
        *,
        godot_exe: str | Path | None = None,
        project_dir: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        launch_godot: bool = True,
        render_mode: str = "none",
        action_mode: str = "discrete",
        frame_skip: int = 3,
        wave: int | list[int] = 1,
        character_id: str | list[str] = "character_well_rounded",
        weapon_id: str | list[str] = "weapon_smg_1",
        zone: int | str | list[int | str] = 0,
        protocol_spec: ProtocolSpec | None = None,
        reward_config: RewardConfig | dict[str, Any] | None = None,
        startup_timeout: float = 60.0,
        startup_delay: float = 0.0,
        step_timeout: float = 30.0,
        fast_simulation: bool = True,
        scaled_loadout: bool = False,
        multi_wave: bool = False,
        shop_policy: ShopPolicy | None = None,
        extra_godot_args: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.protocol = protocol_spec or ProtocolSpec.load()
        self.godot_exe = str(godot_exe) if godot_exe is not None else None
        self.project_dir = str(project_dir) if project_dir is not None else None
        self.host = host
        self.port = port if port is not None else _find_free_port(host)
        self.launch_godot = launch_godot
        self.render_mode = render_mode
        self.action_mode = action_mode
        self.frame_skip = int(frame_skip)
        self.default_wave = wave
        self.default_character_id = character_id
        self.default_weapon_id = weapon_id
        self.default_zone = zone
        self.startup_timeout = float(startup_timeout)
        self.startup_delay = float(startup_delay)
        if self.startup_delay < 0:
            raise ValueError("startup_delay must be nonnegative")
        self.step_timeout = float(step_timeout)
        self.fast_simulation = fast_simulation
        self.scaled_loadout = scaled_loadout
        self.multi_wave = multi_wave
        self.shop_policy = SynergyShopPolicy() if shop_policy is None else shop_policy
        self._multi_wave = multi_wave
        self._wave = 1
        self.extra_godot_args = list(extra_godot_args or [])
        self.spec = EnvSpec(
            id="NeuroTato/Brotato-v0",
            entry_point="rl.env.brotato_env:BrotatoEnv",
            nondeterministic=True,
            kwargs={
                "godot_exe": self.godot_exe,
                "project_dir": self.project_dir,
                "host": self.host,
                "port": None if self.launch_godot else self.port,
                "launch_godot": self.launch_godot,
                "render_mode": self.render_mode,
                "action_mode": self.action_mode,
                "frame_skip": self.frame_skip,
                "wave": self.default_wave,
                "character_id": self.default_character_id,
                "weapon_id": self.default_weapon_id,
                "zone": self.default_zone,
                "reward_config": reward_config,
                "startup_timeout": self.startup_timeout,
                "startup_delay": self.startup_delay,
                "step_timeout": self.step_timeout,
                "fast_simulation": self.fast_simulation,
                "scaled_loadout": self.scaled_loadout,
                "multi_wave": self.multi_wave,
                "shop_policy": shop_policy,
                "extra_godot_args": self.extra_godot_args,
            },
        )

        if isinstance(reward_config, dict):
            rcfg = RewardConfig.from_dict(reward_config)
        else:
            rcfg = reward_config
        self.reward_shaper = RewardShaper(self.protocol, rcfg)

        if self.action_mode == "discrete":
            self.action_space = spaces.Discrete(self.protocol.num_discrete_actions)
        elif self.action_mode == "continuous":
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=np.float32
            )
        else:
            raise ValueError(f"Unsupported action_mode: {self.action_mode}")

        self.observation_space = spaces.Dict(
            {
                "player": spaces.Box(
                    low=-10.0, high=25.0, shape=(self.protocol.player_dim,), dtype=np.float32
                ),
                "enemies": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(self.protocol.max_enemies, self.protocol.enemy_dim),
                    dtype=np.float32,
                ),
                "enemies_mask": spaces.Box(
                    low=0.0, high=1.0, shape=(self.protocol.max_enemies,), dtype=np.float32
                ),
                "projectiles": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(self.protocol.max_projectiles, self.protocol.projectile_dim),
                    dtype=np.float32,
                ),
                "projectiles_mask": spaces.Box(
                    low=0.0, high=1.0, shape=(self.protocol.max_projectiles,), dtype=np.float32
                ),
                "spawns": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(self.protocol.max_spawns, self.protocol.spawn_dim),
                    dtype=np.float32,
                ),
                "spawns_mask": spaces.Box(
                    low=0.0, high=1.0, shape=(self.protocol.max_spawns,), dtype=np.float32
                ),
                "pickups": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(self.protocol.max_pickups, self.protocol.pickup_dim),
                    dtype=np.float32,
                ),
                "pickups_mask": spaces.Box(
                    low=0.0, high=1.0, shape=(self.protocol.max_pickups,), dtype=np.float32
                ),
            }
        )

        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._closed = False
        self._ep_materials = 0.0
        self._ep_damage = 0.0
        self._ep_kills = 0.0
        self._ep_steps = 0

        atexit.register(self.close)

    def _ensure_connected(self) -> None:
        if self._sock is not None:
            return
        if self.launch_godot and (self._proc is None or self._proc.poll() is not None):
            self._launch_godot_process()
        self._connect_socket()

    def _launch_godot_process(self) -> None:
        if not self.godot_exe or not self.project_dir:
            raise ValueError("godot_exe and project_dir are required when launch_godot=True")

        cmd = [self.godot_exe, "--path", self.project_dir]
        if self.render_mode != "human":
            cmd.extend(["--no-window", "--audio-driver", "Dummy"])
            if self.fast_simulation:
                # Brotato cooldowns depend on the physics rate. Advance the
                # idle timers and physics together at the stock 60 Hz timestep.
                cmd.extend(["--fixed-fps", "60"])
        cmd.extend(self.extra_godot_args)
        cmd.extend(
            [
                "--",
                "--rl-mode",
                f"--port={self.port}",
                f"--frame-skip={self.frame_skip}",
            ]
        )
        if self.scaled_loadout:
            cmd.append("--rl-scaled-loadout")

        stdout_target = subprocess.DEVNULL if self.render_mode != "human" else None
        stderr_target = subprocess.DEVNULL if self.render_mode != "human" else None

        if self.startup_delay:
            time.sleep(self.startup_delay)
        popen_kwargs: dict[str, Any] = {
            "stdout": stdout_target,
            "stderr": stderr_target,
        }
        if os.name == "nt" and self.render_mode == "human":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 1  # SW_SHOWNORMAL: 防止从隐藏终端拉起时窗口被继承为隐藏状态
            popen_kwargs["startupinfo"] = si

        self._proc = subprocess.Popen(cmd, **popen_kwargs)

    def _connect_socket(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        last_err: Exception | None = None

        while (remaining := deadline - time.monotonic()) > 0:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Godot process exited early with return code {self._proc.returncode}"
                )
            try:
                s = socket.create_connection((self.host, self.port), timeout=min(2.0, remaining))
            except OSError as exc:
                last_err = exc
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
                continue
            try:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(self.step_timeout)
            except OSError:
                s.close()
                raise
            self._sock = s
            return

        raise TimeoutError(
            f"Could not connect to Godot TCP bridge at {self.host}:{self.port} "
            f"within {self.startup_timeout}s (last error: {last_err})"
        )

    def _reconnect_after_crash(self) -> None:
        self._shutdown_connection()
        self._ensure_connected()

    def _recv_packet(self) -> StatePacket:
        assert self._sock is not None
        payload = recv_frame(self._sock)
        return decode_state(payload, self.protocol)

    def _play_intermission(self) -> tuple[StatePacket, list[tuple[ShopState, ShopAction]]]:
        assert self._sock is not None
        decisions: list[tuple[ShopState, ShopAction]] = []
        progress_actions = {
            ShopActionKind.NEXT_WAVE,
            ShopActionKind.CHOOSE_UPGRADE,
            ShopActionKind.TAKE,
            ShopActionKind.RECYCLE,
        }
        while True:
            payload = recv_frame(self._sock)
            if payload[0] != self.protocol.opcode_shop_state:
                return decode_state(payload, self.protocol), decisions
            state = decode_shop_state(payload, self.protocol)
            if len(decisions) >= 256:
                raise RuntimeError(f"Too many decisions during the wave {state.wave} intermission")
            if len(decisions) >= 32:
                # A learned policy may repeatedly reroll or toggle locks.
                action = next(action for action in state.actions if action.kind in progress_actions)
            else:
                action = self.shop_policy.select_action(state, self.np_random)
            if action not in state.actions:
                raise ValueError(f"Illegal action {action} in {state.phase.name}: {state.actions}")
            decisions.append((state, action))
            send_frame(self._sock, encode_shop_action(self.protocol, action))
            if action.kind == ShopActionKind.NEXT_WAVE:
                self._wave = state.next_wave

    def _reset_choice(self, name: str, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f"{name} must have at least one choice")
            return value[int(self.np_random.integers(len(value)))]
        return value

    def _exchange_reset(self, frame: bytes) -> StatePacket:
        assert self._sock is not None
        self._sock.settimeout(max(self.startup_timeout, self.step_timeout))
        try:
            send_frame(self._sock, frame)
            return self._recv_packet()
        finally:
            self._sock.settimeout(self.step_timeout)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        ep_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        wave = int(self._reset_choice("wave", opts.get("wave", self.default_wave)))
        character_id = str(
            self._reset_choice("character_id", opts.get("character_id", self.default_character_id))
        )
        weapon_id = str(self._reset_choice("weapon_id", opts.get("weapon_id", self.default_weapon_id)))
        zone = str(self._reset_choice("zone", opts.get("zone", self.default_zone)))
        frame_skip = int(opts.get("frame_skip", self.frame_skip))
        self._multi_wave = bool(opts.get("multi_wave", self.multi_wave))
        self._wave = wave

        self._ep_materials = 0.0
        self._ep_damage = 0.0
        self._ep_kills = 0.0
        self._ep_steps = 0

        frame = encode_reset(
            self.protocol,
            seed=ep_seed,
            wave=wave,
            frame_skip=frame_skip,
            character_id=character_id,
            weapon_id=weapon_id,
            zone=zone,
            multi_wave=self._multi_wave,
        )

        self._ensure_connected()
        try:
            pkt = self._exchange_reset(frame)
        except OSError:
            if not self.launch_godot:
                raise
            # 子进程异常退出时自动拉起一次重试
            self._reconnect_after_crash()
            pkt = self._exchange_reset(frame)

        self.reward_shaper.reset(pkt)
        info = {
            "tick": pkt.tick,
            "counts": pkt.counts,
            "wave": wave,
            "character_id": character_id,
            "weapon_id": weapon_id,
            "zone": zone,
        }
        return pkt.obs, info

    def step(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        assert self._sock is not None, "Call reset() before step()"

        if self.action_mode == "discrete":
            frame = encode_step_discrete(self.protocol, int(action))
        else:
            arr = np.asarray(action, dtype=np.float32).reshape(-1)
            frame = encode_step_continuous(self.protocol, float(arr[0]), float(arr[1]))

        send_frame(self._sock, frame)
        pkt = self._recv_packet()

        wave_cleared = pkt.events.wave_cleared > 0.5
        won = self._multi_wave and pkt.terminated and wave_cleared
        reward, breakdown = self.reward_shaper.compute(pkt, won=won)
        self._ep_materials += pkt.events.materials_gained
        self._ep_damage += pkt.events.damage_taken
        self._ep_kills += pkt.events.enemies_killed
        self._ep_steps += 1

        info: dict[str, Any] = {
            "tick": pkt.tick,
            "counts": pkt.counts,
            "wave_cleared": wave_cleared,
            "reward_breakdown": breakdown,
            "ep_materials": self._ep_materials,
            "ep_damage": self._ep_damage,
            "ep_kills": self._ep_kills,
            "ep_steps": self._ep_steps,
        }
        if self._multi_wave:
            info.update(wave=self._wave, run_won=won)
            if wave_cleared and not (pkt.terminated or pkt.truncated):
                info["cleared_wave"] = self._wave
                pkt, decisions = self._play_intermission()
                self.reward_shaper.reset(pkt)
                info.update(wave=self._wave, tick=pkt.tick, counts=pkt.counts, shop_decisions=tuple(decisions))
                if pkt.terminated:
                    end_reward, end_breakdown = self.reward_shaper.compute(pkt)
                    reward += end_reward
                    for key, amount in end_breakdown.items():
                        breakdown[key] += amount
        return pkt.obs, reward, pkt.terminated, pkt.truncated, info

    def _shutdown_connection(self) -> None:
        if self._sock is not None:
            try:
                send_frame(self._sock, encode_close(self.protocol))
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=3.0)
            self._proc = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shutdown_connection()
