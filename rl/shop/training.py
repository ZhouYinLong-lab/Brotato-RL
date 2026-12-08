from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from rl.protocol import ShopAction, ShopState
from rl.shop.shop_policy import NeuralShopPolicy


def shop_episode_loss(
    policy: NeuralShopPolicy,
    decisions: Sequence[tuple[ShopState, ShopAction]],
    *,
    advantages: Sequence[float] | Tensor | None = None,
) -> Tensor:
    """Clone recorded shop actions, or weight sampled actions by combat advantages.

    Without advantages, pass any recorded shop decisions for offline imitation.
    For policy gradients, pass decisions sampled by the current policy with
    explore=True and one advantage per decision. Exclude any actions forced by
    the environment. Compute those advantages from subsequent combat outcomes.
    """
    if not decisions:
        raise ValueError("At least one shop decision is required")
    log_probs = torch.stack([
        policy.distribution(state).logits[state.actions.index(action)]
        for state, action in decisions
    ])
    if advantages is not None:
        weights = torch.as_tensor(advantages, dtype=log_probs.dtype, device=log_probs.device)
        if weights.shape != log_probs.shape:
            raise ValueError("Expected one advantage per shop decision")
        log_probs = log_probs * weights.detach()
    return -log_probs.mean()
