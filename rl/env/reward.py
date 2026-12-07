from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rl.protocol import ProtocolSpec, StatePacket


@dataclass
class RewardConfig:
    alive_step: float = 0.01
    damage_ratio_penalty: float = 2.5
    damage_flat_penalty: float = 0.05
    heal_ratio_reward: float = 0.35
    material_reward: float = 0.12
    xp_reward: float = 0.02
    kill_reward: float = 0.08
    death_penalty: float = 5.0
    wave_clear_reward: float = 3.0
    wall_margin_norm: float = 0.18
    wall_hug_penalty: float = 0.035
    pickup_approach_reward: float = 0.012

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RewardConfig:
        if not data:
            return cls()
        valid = {k: float(v) for k, v in data.items() if hasattr(cls, k)}
        return cls(**valid)


class RewardShaper:
    def __init__(self, spec: ProtocolSpec, config: RewardConfig | None = None) -> None:
        self.spec = spec
        self.cfg = config or RewardConfig()
        self._hp_scale = float(spec.normalization["hp_scale"])
        self._previous_obs: dict[str, np.ndarray] | None = None

    def reset(self, pkt: StatePacket) -> None:
        self._previous_obs = pkt.obs

    def _pickup_approach(self, obs: dict[str, np.ndarray]) -> float:
        previous = self._previous_obs
        if previous is None or self.cfg.pickup_approach_reward == 0.0:
            return 0.0

        before = previous["pickups"]
        after = obs["pickups"]
        before = before[(previous["pickups_mask"] > 0) & (before[:, 2] == 0), :2]
        after = after[(obs["pickups_mask"] > 0) & (after[:, 2] == 0), :2]
        if not len(before) or not len(after):
            return 0.0

        distances = np.linalg.norm(before, axis=1)
        nearest = int(distances.argmin())
        movement = obs["player"][:2] - previous["player"][:2]
        target = before[nearest] - movement
        # Ignore a disappearing or newly nearest material. Score movement toward
        # the same target, even when the material itself is being attracted.
        if np.min(np.linalg.norm(after - target, axis=1)) > 0.025:
            return 0.0
        progress = distances[nearest] - np.linalg.norm(target)
        return self.cfg.pickup_approach_reward * float(np.clip(progress / 0.025, -1, 1))

    def compute(self, pkt: StatePacket, *, won: bool = False) -> tuple[float, dict[str, float]]:
        ev = pkt.events
        player = pkt.obs["player"]

        # player[6] = max_hp / hp_scale
        max_hp = max(1.0, float(player[6]) * self._hp_scale)

        r_alive = self.cfg.alive_step if not pkt.terminated else 0.0
        r_damage = -(
            self.cfg.damage_ratio_penalty * (ev.damage_taken / max_hp)
            + self.cfg.damage_flat_penalty * ev.damage_taken
        )
        r_heal = self.cfg.heal_ratio_reward * (ev.healed / max_hp)
        r_mat = self.cfg.material_reward * ev.materials_gained
        r_xp = self.cfg.xp_reward * ev.xp_gained
        r_kill = self.cfg.kill_reward * ev.enemies_killed
        r_death = -self.cfg.death_penalty if pkt.terminated and not won else 0.0
        r_clear = self.cfg.wave_clear_reward if ev.wave_cleared > 0.5 else 0.0

        # Both axes contribute near a corner.
        r_wall = 0.0
        if self.cfg.wall_margin_norm > 0:
            walls = np.clip(1 - player[9:13] / self.cfg.wall_margin_norm, 0, 1)
            r_wall = -self.cfg.wall_hug_penalty * float(max(walls[:2]) + max(walls[2:]))
        r_pickup = 0.0
        if not (pkt.terminated or pkt.truncated or ev.wave_cleared):
            r_pickup = self._pickup_approach(pkt.obs)
        self._previous_obs = pkt.obs

        total = (
            r_alive
            + r_damage
            + r_heal
            + r_mat
            + r_xp
            + r_kill
            + r_death
            + r_clear
            + r_wall
            + r_pickup
        )
        breakdown = {
            "r_alive": r_alive,
            "r_damage": r_damage,
            "r_heal": r_heal,
            "r_mat": r_mat,
            "r_kill": r_kill,
            "r_terminal": r_death + r_clear,
            "r_wall": r_wall,
            "r_pickup": r_pickup,
        }
        return float(total), breakdown
