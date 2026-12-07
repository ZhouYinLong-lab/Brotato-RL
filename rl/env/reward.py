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
    wall_margin_norm: float = 0.08
    wall_hug_penalty: float = 0.015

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

    def compute(self, pkt: StatePacket) -> tuple[float, dict[str, float]]:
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
        r_death = -self.cfg.death_penalty if pkt.terminated else 0.0
        r_clear = self.cfg.wave_clear_reward if ev.wave_cleared > 0.5 else 0.0

        # player[9:13] = (dist_left, dist_right, dist_top, dist_bottom)
        min_wall = float(np.min(player[9:13]))
        r_wall = 0.0
        if min_wall < self.cfg.wall_margin_norm:
            ratio = (self.cfg.wall_margin_norm - min_wall) / max(1e-6, self.cfg.wall_margin_norm)
            r_wall = -self.cfg.wall_hug_penalty * ratio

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
        )
        breakdown = {
            "r_alive": r_alive,
            "r_damage": r_damage,
            "r_heal": r_heal,
            "r_mat": r_mat,
            "r_kill": r_kill,
            "r_terminal": r_death + r_clear,
            "r_wall": r_wall,
        }
        return float(total), breakdown
