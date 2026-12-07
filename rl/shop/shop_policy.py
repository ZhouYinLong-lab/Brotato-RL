from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn

from rl.protocol import ShopAction, ShopActionKind as Action, ShopOffer, ShopPhase, ShopState


class ShopPolicy(Protocol):
    def select_action(self, state: ShopState, rng: np.random.Generator) -> ShopAction: ...


STAT_WEIGHTS = {
    "stat_max_hp": 0.9,
    "stat_armor": 1.8,
    "stat_dodge": 0.3,
    "stat_speed": 0.6,
    "stat_hp_regeneration": 0.55,
    "stat_lifesteal": 0.45,
    "stat_percent_damage": 0.35,
    "stat_attack_speed": 0.4,
    "stat_crit_chance": 0.28,
    "stat_range": 0.055,
    "stat_harvesting": 0.3,
    "stat_luck": 0.11,
    "free_rerolls": 2.5,
}


def _stat_weights(state: ShopState) -> dict[str, float]:
    weights = STAT_WEIGHTS.copy()
    weights["stat_harvesting"] *= max(0.0, (21 - state.wave) / 20)
    if state.stats.get("stat_dodge", 0) >= 60:
        weights["stat_dodge"] *= 0.2
    if state.stats.get("stat_speed", 0) < 0:
        weights["stat_speed"] *= 1.5
    for weapon in state.weapons:
        for stat, amount in weapon.scaling.items():
            weights[stat] = weights.get(stat, 0.0) + 1.6 * amount / len(state.weapons)
    return weights


def _offer_value(offer: ShopOffer, state: ShopState, weights: dict[str, float]) -> float:
    value = sum(weights.get(stat, 0.0) * delta for stat, delta in offer.effects.items())
    if offer.kind == "weapon":
        family_matches = sum(w.family == offer.family for w in state.weapons)
        set_overlap = sum(bool(set(offer.sets).intersection(w.sets)) for w in state.weapons)
        value += 10 + 2 * offer.tier + min(6, 0.12 * offer.dps)
        value += 3.0 * family_matches + 0.85 * set_overlap
        if not state.free_weapon_slots and offer.mergeable:
            value += 3.0
    elif offer.kind == "item":
        value += 0.7 * offer.tier
    return value


class SynergyShopPolicy:
    """Fill weapon slots, prefer matching families and scaling, then improve stats."""

    def select_action(self, state: ShopState, rng: np.random.Generator) -> ShopAction:
        offers = {offer.slot: offer for offer in state.offers}
        actions = set(state.actions)
        weights = _stat_weights(state)
        values = {slot: _offer_value(offer, state, weights) for slot, offer in offers.items()}

        if state.phase == ShopPhase.CRATE:
            take = ShopAction(Action.TAKE)
            return take if take in actions and values[0] >= 0 else ShopAction(Action.RECYCLE)

        if state.phase == ShopPhase.UPGRADE:
            return max(
                (action for action in state.actions if action.kind == Action.CHOOSE_UPGRADE),
                key=lambda action: values[action.slot],
            )

        buys: list[tuple[float, ShopAction]] = []
        for action in state.actions:
            if action.kind != Action.BUY:
                continue
            offer = offers[action.slot]
            if state.hp_currency and (offer.kind != "weapon" or state.currency - offer.price < 10):
                continue
            price_weight = 0.3 if state.free_weapon_slots and offer.kind == "item" else 0.13
            score = values[action.slot] - price_weight * offer.price
            if score > 0:
                buys.append((score, action))
        if buys:
            return max(buys, key=lambda buy: buy[0])[1]

        combine = [action for action in state.actions if action.kind == Action.COMBINE]
        if not state.hp_currency and not state.free_weapon_slots and combine:
            if any(
                offer.kind == "weapon" and offer.price <= state.currency
                and ShopAction(Action.BUY, offer.slot) not in actions
                and any(w.family == offer.family for w in state.weapons)
                for offer in state.offers
            ):
                return max(combine, key=lambda action: state.weapons[action.slot].tier)

        for offer in state.offers:
            lock = ShopAction(Action.LOCK, offer.slot)
            if (
                lock in actions and not offer.locked and not state.hp_currency
                and offer.kind == "weapon" and offer.price > state.currency
                and (state.free_weapon_slots or offer.mergeable)
                and any(w.family == offer.family for w in state.weapons)
            ):
                return lock

        reroll = ShopAction(Action.REROLL)
        if reroll in actions and state.rerolls < 2:
            reserve = max(15, min(45, 8 + 3 * state.wave))
            if state.reroll_cost == 0 or state.materials >= state.reroll_cost + reserve:
                return reroll
        return ShopAction(Action.NEXT_WAVE)


class NeuralShopPolicy(nn.Module):
    """Score legal actions. Use distribution() with recorded states to train the scorer."""

    def __init__(self, hidden_dim: int = 32, *, explore: bool = False) -> None:
        super().__init__()
        self.explore = explore
        feature_dim = len(Action) + len(ShopPhase) + 11
        self.scorer = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, features: Tensor) -> Tensor:
        return self.scorer(features).squeeze(-1)

    def distribution(self, state: ShopState) -> torch.distributions.Categorical:
        offers = {offer.slot: offer for offer in state.offers}
        weights = _stat_weights(state)
        rows = []
        for action in state.actions:
            offer = None
            if action.kind == Action.COMBINE:
                offer = state.weapons[action.slot]
            elif action.kind in (Action.BUY, Action.LOCK, Action.CHOOSE_UPGRADE, Action.TAKE, Action.RECYCLE):
                offer = offers[action.slot]
            cost = state.reroll_cost if action.kind == Action.REROLL else offer.price if offer else 0
            rows.append([
                *(float(action.kind == kind) for kind in Action),
                *(float(state.phase == phase) for phase in ShopPhase),
                state.wave / 20,
                state.materials / 100,
                state.free_weapon_slots / 6,
                state.item_count / 20,
                state.rerolls / 5,
                cost / max(1, state.materials if action.kind == Action.REROLL else state.currency),
                float(state.hp_currency),
                float(offer is not None and offer.kind == "weapon"),
                float(offer is not None and offer.mergeable),
                float(offer is not None and offer.locked),
                _offer_value(offer, state, weights) / 20 if offer else 0,
            ])
        features = next(self.parameters()).new_tensor(rows)
        return torch.distributions.Categorical(logits=self(features))

    @torch.no_grad()
    def select_action(self, state: ShopState, rng: np.random.Generator) -> ShopAction:
        distribution = self.distribution(state)
        if self.explore:
            probabilities = distribution.probs.cpu().numpy().astype(np.float64)
            index = rng.choice(len(state.actions), p=probabilities / probabilities.sum())
        else:
            index = int(distribution.logits.argmax().item())
        return state.actions[index]
