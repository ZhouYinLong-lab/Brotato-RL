from __future__ import annotations

from math import log1p
from typing import Protocol

import numpy as np
import torch
from torch import Tensor, nn

from rl.protocol import ShopAction, ShopActionKind as Action, ShopOffer, ShopPhase, ShopState


class ShopPolicy(Protocol):
    def select_action(self, state: ShopState, rng: np.random.Generator) -> ShopAction: ...


STAT_WEIGHTS = {
    "stat_max_hp": 0.95,
    "stat_armor": 2.2,
    "stat_dodge": 0.48,
    "stat_speed": 0.75,
    "stat_hp_regeneration": 0.85,
    "stat_lifesteal": 0.85,
    "stat_percent_damage": 0.4,
    "stat_attack_speed": 0.5,
    "stat_crit_chance": 0.28,
    "stat_range": 0.055,
    "stat_harvesting": 0.55,
    "stat_luck": 0.16,
    "free_rerolls": 5.0,
    "xp_gain": 0.18,
    "items_price": -0.65,
    "pickup_range": 0.03,
    "consumable_heal": 0.7,
    "heal_when_pickup_gold": 0.55,
    "hp_start_next_wave": 0.4,
    "lose_hp_per_second": -45.0,
    "enemy_speed": -0.75,
    "enemy_damage": -0.6,
    "number_of_enemies": -0.2,
}

STAT_FEATURE_SCALES = {
    "stat_max_hp": 50,
    "stat_armor": 15,
    "stat_dodge": 60,
    "stat_speed": 30,
    "stat_hp_regeneration": 20,
    "stat_lifesteal": 20,
    "stat_percent_damage": 50,
    "stat_attack_speed": 50,
    "stat_crit_chance": 30,
    "stat_melee_damage": 20,
    "stat_ranged_damage": 20,
    "stat_elemental_damage": 20,
    "stat_engineering": 20,
    "stat_range": 100,
    "stat_harvesting": 50,
    "stat_luck": 50,
}


def _stat_weights(state: ShopState) -> dict[str, float]:
    weights = STAT_WEIGHTS.copy()
    remaining_waves = max(0.0, (20 - state.wave) / 19)
    for stat in ("stat_harvesting", "free_rerolls", "xp_gain", "items_price"):
        weights[stat] *= remaining_waves
    # Raise the value of defenses when the build is behind the upcoming wave.
    for stat, target in (("stat_max_hp", 12 + 3 * state.wave), ("stat_armor", 1 + state.wave)):
        shortfall = 1 - state.stats.get(stat, 0) / target
        weights[stat] *= 1 + 0.5 * min(1.0, max(0.0, shortfall))
    if state.stats.get("stat_dodge", 0) >= 60:
        weights["stat_dodge"] *= 0.2
    if state.stats.get("stat_speed", 0) < 15:
        weights["stat_speed"] *= 1.5
    for weapon in state.weapons:
        for stat, amount in weapon.scaling.items():
            weights[stat] = weights.get(stat, 0.0) + 2 * amount / len(state.weapons)
    if weights.get("stat_ranged_damage", 0) > 0:
        weights.update(piercing=5.0, piercing_damage=0.04, bounce=6.0)
    return weights


def _offer_value(offer: ShopOffer, state: ShopState, weights: dict[str, float]) -> float:
    value = sum(weights.get(stat, 0.0) * delta for stat, delta in offer.effects.items())
    if offer.kind == "weapon":
        family_matches = sum(w.family == offer.family for w in state.weapons)
        offer_sets = set(offer.sets)
        set_overlap = sum(bool(offer_sets.intersection(w.sets)) for w in state.weapons)
        value += 10 + 3 * offer.tier + min(8, 0.15 * offer.dps)
        value += 3.0 * family_matches + 0.85 * set_overlap
        if not state.free_weapon_slots and offer.mergeable:
            value += 4.0
    elif offer.kind == "item" and value > 0:
        value += 0.5 * offer.tier
    return value


class SynergyShopPolicy:
    """Spend on weapons and useful stats while keeping rerolls affordable."""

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

        reroll = ShopAction(Action.REROLL)
        # Budget for a purchase on the next board. A paid roll should consume
        # at most 30% of the current bank, regardless of how many rolls preceded it.
        purchase_budget = 0 if state.hp_currency else 12 + 3 * state.wave
        can_reroll = reroll in actions and (
            state.reroll_cost == 0
            or (
                state.reroll_cost <= 0.30 * state.materials
                and state.materials - state.reroll_cost >= purchase_budget
            )
        )
        buys: list[tuple[float, ShopAction]] = []
        for action in state.actions:
            if action.kind != Action.BUY:
                continue
            offer = offers[action.slot]
            if state.hp_currency and (offer.kind != "weapon" or state.currency - offer.price < 10):
                continue
            # When a purchase would eat most of the bank, prefer efficient items
            # and leave room to fill weapon slots. Buy marginal upgrades if we'd
            # otherwise leave the shop without a sensible reroll.
            price_weight = 0.02
            if can_reroll:
                price_weight += 0.08 * offer.price / max(1, state.currency)
            score = values[action.slot] - price_weight * offer.price
            if score > 0:
                buys.append((score, action))
        if buys:
            return max(buys, key=lambda buy: buy[0])[1]

        if not state.hp_currency and not state.free_weapon_slots:
            # Open a slot only with an affordable replacement for one of the
            # combined weapons. Favor keeping a full loadout of useful weapons.
            replacements = [
                offer for offer in state.offers
                if offer.kind == "weapon" and offer.price <= state.currency
                and ShopAction(Action.BUY, offer.slot) not in actions
            ]
            for action in state.actions:
                if action.kind != Action.COMBINE:
                    continue
                weapon = state.weapons[action.slot]
                if any(
                    offer.tier >= weapon.tier
                    and (offer.family == weapon.family or offer.dps >= 1.25 * weapon.dps)
                    for offer in replacements
                ):
                    return action

        if can_reroll:
            return reroll

        if not state.hp_currency and not any(offer.locked for offer in state.offers):
            # Save one slot for an upgrade worth carrying into the next shop.
            locks = [
                (values[offer.slot] - 0.08 * offer.price, ShopAction(Action.LOCK, offer.slot))
                for offer in state.offers
                if ShopAction(Action.LOCK, offer.slot) in actions
                and offer.price > state.currency
                and (offer.kind == "item" or state.free_weapon_slots or offer.mergeable)
            ]
            if locks:
                value, lock = max(locks, key=lambda choice: choice[0])
                if value >= 2.0:
                    return lock
        return ShopAction(Action.NEXT_WAVE)


class NeuralShopPolicy(nn.Module):
    """Score legal actions. Use distribution() with recorded states to train the scorer."""

    def __init__(self, hidden_dim: int = 32, *, explore: bool = False) -> None:
        super().__init__()
        self.explore = explore
        feature_dim = len(Action) + len(ShopPhase) + len(STAT_FEATURE_SCALES) + 18
        self.scorer = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, features: Tensor) -> Tensor:
        return self.scorer(features).squeeze(-1)

    def distribution(self, state: ShopState) -> torch.distributions.Categorical:
        offers = {offer.slot: offer for offer in state.offers}
        weights = _stat_weights(state)
        weapon_count = len(state.weapons)
        loadout = [
            state.wave / 20,
            log1p(state.materials / 100),
            float(state.hp_currency),
            state.free_weapon_slots / 6,
            weapon_count / 6,
            sum(weapon.tier for weapon in state.weapons) / (3 * max(1, weapon_count)),
            max((weapon.tier for weapon in state.weapons), default=0) / 3,
            log1p(sum(weapon.dps for weapon in state.weapons) / 100),
            state.item_count / 20,
            state.rerolls / 5,
            *(state.stats.get(stat, 0) / scale for stat, scale in STAT_FEATURE_SCALES.items()),
        ]
        rows = []
        for action in state.actions:
            offer = None
            if action.kind == Action.COMBINE:
                offer = state.weapons[action.slot]
            elif action.kind in (Action.BUY, Action.LOCK, Action.CHOOSE_UPGRADE, Action.TAKE, Action.RECYCLE):
                offer = offers[action.slot]
            cost_ratio = 0.0
            if action.kind == Action.REROLL:
                cost_ratio = log1p(state.reroll_cost / max(1, state.materials))
            elif action.kind in (Action.BUY, Action.LOCK) and offer is not None:
                cost_ratio = log1p(offer.price / max(1, state.currency))
            rows.append([
                *(float(action.kind == kind) for kind in Action),
                *(float(state.phase == phase) for phase in ShopPhase),
                *loadout,
                cost_ratio,
                float(offer is not None and offer.kind == "weapon"),
                float(offer is not None and offer.mergeable),
                float(offer is not None and offer.locked),
                offer.tier / 3 if offer else 0,
                log1p(offer.dps / 50) if offer else 0,
                _offer_value(offer, state, weights) / 20 if offer else 0,
                state.next_wave / 20,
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
