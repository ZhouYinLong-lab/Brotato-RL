from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from rl.protocol import ProtocolSpec

ACT_LINEAR = 0
ACT_RELU = 1
ACT_TANH = 2

_ACT_NAME_TO_CODE = {
    "linear": ACT_LINEAR,
    "relu": ACT_RELU,
    "tanh": ACT_TANH,
}


@dataclass(frozen=True)
class StudentConfig:
    k_enemies: int = 12
    k_projectiles: int = 12
    k_spawns: int = 6
    k_pickups: int = 6
    hidden_dims: tuple[int, ...] = (96, 64)
    activation: str = "relu"
    action_mode: str = "discrete"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudentConfig:
        d = dict(data)
        d["hidden_dims"] = tuple(int(x) for x in d.get("hidden_dims", (96, 64)))
        return cls(**d)


def compute_student_input_dim(spec: ProtocolSpec, cfg: StudentConfig) -> int:
    return (
        spec.player_dim
        + cfg.k_enemies * (spec.enemy_dim + 1)
        + cfg.k_projectiles * (spec.projectile_dim + 1)
        + cfg.k_spawns * (spec.spawn_dim + 1)
        + cfg.k_pickups * (spec.pickup_dim + 1)
    )


class StudentMLP(nn.Module):
    """零依赖 GDScript 部署专用学生策略网络（ReLU MLP）。"""

    def __init__(self, spec: ProtocolSpec, cfg: StudentConfig | None = None) -> None:
        super().__init__()
        self.spec = spec
        self.cfg = cfg or StudentConfig()

        if self.cfg.k_enemies > spec.max_enemies:
            raise ValueError("k_enemies exceeds protocol max_enemies")
        if self.cfg.k_projectiles > spec.max_projectiles:
            raise ValueError("k_projectiles exceeds protocol max_projectiles")
        if self.cfg.k_spawns > spec.max_spawns:
            raise ValueError("k_spawns exceeds protocol max_spawns")
        if self.cfg.k_pickups > spec.max_pickups:
            raise ValueError("k_pickups exceeds protocol max_pickups")
        if self.cfg.activation not in ("relu", "tanh"):
            raise ValueError(f"Unsupported activation for GDScript export: {self.cfg.activation}")

        self.input_dim = compute_student_input_dim(spec, self.cfg)
        self.output_dim = (
            spec.num_discrete_actions if self.cfg.action_mode == "discrete" else 2
        )

        dims = [self.input_dim, *self.cfg.hidden_dims, self.output_dim]
        self.layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.hidden_act_code = _ACT_NAME_TO_CODE[self.cfg.activation]
        self.out_act_code = (
            ACT_LINEAR if self.cfg.action_mode == "discrete" else ACT_TANH
        )

    def _apply_act(self, x: torch.Tensor, code: int) -> torch.Tensor:
        if code == ACT_RELU:
            return torch.relu(x)
        if code == ACT_TANH:
            return torch.tanh(x)
        return x

    def flatten_obs(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """与 gd_inference.gd 中的特征展开顺序逐元素对齐。"""
        bsz = obs["player"].shape[0]
        parts: list[torch.Tensor] = [obs["player"]]

        groups = (
            ("enemies", "enemies_mask", self.cfg.k_enemies),
            ("projectiles", "projectiles_mask", self.cfg.k_projectiles),
            ("spawns", "spawns_mask", self.cfg.k_spawns),
            ("pickups", "pickups_mask", self.cfg.k_pickups),
        )
        for feat_key, mask_key, k in groups:
            if k <= 0:
                continue
            feat = obs[feat_key][:, :k, :]
            mask = obs[mask_key][:, :k].unsqueeze(-1)
            # 确保无效槽位严格归零，与 GDScript 推理端一致
            masked_feat = feat * mask
            combined = torch.cat([masked_feat, mask], dim=-1)
            parts.append(combined.reshape(bsz, -1))

        return torch.cat(parts, dim=-1)

    def forward_flat(self, x: torch.Tensor) -> torch.Tensor:
        last_idx = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            x = layer(x)
            code = self.out_act_code if i == last_idx else self.hidden_act_code
            x = self._apply_act(x, code)
        return x

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_flat(self.flatten_obs(obs))

    def export_layer_specs(self) -> list[tuple[nn.Linear, int]]:
        last_idx = len(self.layers) - 1
        return [
            (layer, self.out_act_code if i == last_idx else self.hidden_act_code)
            for i, layer in enumerate(self.layers)
        ]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    spec = ProtocolSpec.load()
    cfg = StudentConfig()
    net = StudentMLP(spec, cfg)
    print(f"[OK] StudentMLP input_dim={net.input_dim} | params={net.count_parameters():,}")
    dummy = {
        "player": torch.randn(2, spec.player_dim),
        "enemies": torch.randn(2, spec.max_enemies, spec.enemy_dim),
        "enemies_mask": torch.ones(2, spec.max_enemies),
        "projectiles": torch.randn(2, spec.max_projectiles, spec.projectile_dim),
        "projectiles_mask": torch.zeros(2, spec.max_projectiles),
        "spawns": torch.randn(2, spec.max_spawns, spec.spawn_dim),
        "spawns_mask": torch.zeros(2, spec.max_spawns),
        "pickups": torch.randn(2, spec.max_pickups, spec.pickup_dim),
        "pickups_mask": torch.ones(2, spec.max_pickups),
    }
    out = net(dummy)
    print(f"[OK] Output shape={tuple(out.shape)}")
