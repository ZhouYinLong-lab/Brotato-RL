from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from rl.protocol import ProtocolSpec


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


@dataclass
class ModelConfig:
    d_model: int = 64
    n_heads: int = 4
    attn_layers: int = 2
    hidden_dim: int = 128
    action_mode: str = "discrete"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, action_mode: str = "discrete") -> ModelConfig:
        d = dict(data or {})
        return cls(
            d_model=int(d.get("d_model", 64)),
            n_heads=int(d.get("n_heads", 4)),
            attn_layers=int(d.get("attn_layers", 2)),
            hidden_dim=int(d.get("hidden_dim", 128)),
            action_mode=action_mode,
        )


class EntityEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(in_dim, d_model)),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            _ortho_init(nn.Linear(d_model, d_model)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            _ortho_init(nn.Linear(d_model, d_model * 2)),
            nn.SiLU(),
            _ortho_init(nn.Linear(d_model * 2, d_model)),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            query=self.q_norm(q),
            key=self.kv_norm(kv),
            value=self.kv_norm(kv),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        q = q + attn_out
        q = q + self.ffn(self.ffn_norm(q))
        return q


class EntityAttentionActorCritic(nn.Module):
    def __init__(self, spec: ProtocolSpec, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.spec = spec
        self.cfg = cfg or ModelConfig()
        d = self.cfg.d_model
        h = self.cfg.hidden_dim

        # 玩家主特征编码
        self.player_enc = nn.Sequential(
            _ortho_init(nn.Linear(spec.player_dim, d)),
            nn.LayerNorm(d),
            nn.SiLU(),
            _ortho_init(nn.Linear(d, d)),
        )

        # 4 类实体独立投影 + 可学习类别 Embedding
        self.enemy_enc = EntityEncoder(spec.enemy_dim, d)
        self.proj_enc = EntityEncoder(spec.projectile_dim, d)
        self.spawn_enc = EntityEncoder(spec.spawn_dim, d)
        self.pickup_enc = EntityEncoder(spec.pickup_dim, d)
        self.type_emb = nn.Embedding(4, d)

        # 恒定有效的 Null Context Token，防止空场时全 True mask 产生 NaN
        self.null_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.null_token, std=0.02)

        self.attn_blocks = nn.ModuleList(
            [CrossAttentionBlock(d, self.cfg.n_heads) for _ in range(self.cfg.attn_layers)]
        )

        fused_dim = d * 2
        self.actor_trunk = nn.Sequential(
            _ortho_init(nn.Linear(fused_dim, h)),
            nn.Tanh(),
            _ortho_init(nn.Linear(h, h)),
            nn.Tanh(),
        )
        self.critic_trunk = nn.Sequential(
            _ortho_init(nn.Linear(fused_dim, h)),
            nn.Tanh(),
            _ortho_init(nn.Linear(h, h)),
            nn.Tanh(),
        )

        if self.cfg.action_mode == "discrete":
            self.actor_head = _ortho_init(nn.Linear(h, spec.num_discrete_actions), std=0.01)
            self.actor_logstd = None
        else:
            self.actor_head = _ortho_init(nn.Linear(h, 2), std=0.01)
            self.actor_logstd = nn.Parameter(torch.zeros(1, 2))

        self.critic_head = _ortho_init(nn.Linear(h, 1), std=1.0)

    def encode_features(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        player = obs["player"]
        bsz = player.shape[0]
        device = player.device

        p_emb = self.player_enc(player)  # (B, d)
        q = p_emb.unsqueeze(1)  # (B, 1, d)

        e_tok = self.enemy_enc(obs["enemies"]) + self.type_emb.weight[0]
        pr_tok = self.proj_enc(obs["projectiles"]) + self.type_emb.weight[1]
        sp_tok = self.spawn_enc(obs["spawns"]) + self.type_emb.weight[2]
        pk_tok = self.pickup_enc(obs["pickups"]) + self.type_emb.weight[3]

        null_tok = self.null_token.expand(bsz, 1, -1)
        kv = torch.cat([null_tok, e_tok, pr_tok, sp_tok, pk_tok], dim=1)

        # PyTorch MultiheadAttention: key_padding_mask=True 表示被屏蔽
        valid_mask = torch.cat(
            [
                torch.ones((bsz, 1), device=device, dtype=torch.bool),
                obs["enemies_mask"] > 0.5,
                obs["projectiles_mask"] > 0.5,
                obs["spawns_mask"] > 0.5,
                obs["pickups_mask"] > 0.5,
            ],
            dim=1,
        )
        pad_mask = ~valid_mask

        for block in self.attn_blocks:
            q = block(q, kv, pad_mask)

        ctx = q.squeeze(1)
        return torch.cat([p_emb, ctx], dim=-1)

    def get_value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        feat = self.encode_features(obs)
        return self.critic_head(self.critic_trunk(feat)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.encode_features(obs)
        a_hidden = self.actor_trunk(feat)
        value = self.critic_head(self.critic_trunk(feat)).squeeze(-1)

        if self.cfg.action_mode == "discrete":
            logits = self.actor_head(a_hidden)
            dist = Categorical(logits=logits)
            if action is None:
                action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
        else:
            mean = torch.tanh(self.actor_head(a_hidden))
            assert self.actor_logstd is not None
            std = torch.exp(self.actor_logstd.expand_as(mean).clamp(-5.0, 1.0))
            dist = Normal(mean, std)
            if action is None:
                action = mean if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value

    def get_policy_logits(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """供第 5 轮策略蒸馏（Teacher -> Student）提取动作分布 logits。"""
        feat = self.encode_features(obs)
        return self.actor_head(self.actor_trunk(feat))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    spec = ProtocolSpec.load()
    model = EntityAttentionActorCritic(spec, ModelConfig())
    print(f"[OK] EntityAttentionActorCritic params: {model.count_parameters():,}")

    # 验证空场（所有 mask 全 0）前向与反向无 NaN
    dummy_obs = {
        "player": torch.randn(4, spec.player_dim),
        "enemies": torch.zeros(4, spec.max_enemies, spec.enemy_dim),
        "enemies_mask": torch.zeros(4, spec.max_enemies),
        "projectiles": torch.zeros(4, spec.max_projectiles, spec.projectile_dim),
        "projectiles_mask": torch.zeros(4, spec.max_projectiles),
        "spawns": torch.zeros(4, spec.max_spawns, spec.spawn_dim),
        "spawns_mask": torch.zeros(4, spec.max_spawns),
        "pickups": torch.zeros(4, spec.max_pickups, spec.pickup_dim),
        "pickups_mask": torch.zeros(4, spec.max_pickups),
    }
    act, lp, ent, val = model.get_action_and_value(dummy_obs)
    loss = (lp.mean() + ent.mean() + val.mean())
    loss.backward()
    assert torch.isfinite(loss).item(), "Found NaN/Inf in empty-arena forward/backward!"
    print(f"[OK] Empty-arena NaN test passed | action={act.tolist()} | value={val.detach().tolist()}")
