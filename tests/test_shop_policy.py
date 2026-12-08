from dataclasses import replace

import numpy as np
import torch

from rl.protocol import ShopAction, ShopOffer, ShopPhase, ShopState
from rl.protocol import ShopActionKind as Action
from rl.shop.shop_policy import NeuralShopPolicy, SynergyShopPolicy
from rl.shop.training import shop_episode_loss

NEXT_WAVE = ShopAction(Action.NEXT_WAVE)
REROLL = ShopAction(Action.REROLL)
BUY = ShopAction(Action.BUY)
LOCK = ShopAction(Action.LOCK)


def shop(
    materials: int, *actions: ShopAction, offers: tuple[ShopOffer, ...] = (),
) -> ShopState:
    return ShopState(
        phase=ShopPhase.SHOP,
        wave=8,
        next_wave=9,
        materials=materials,
        currency=materials,
        hp_currency=False,
        reroll_cost=15,
        rerolls=4,
        free_weapon_slots=0,
        stats={"stat_max_hp": 30, "stat_armor": 2},
        offers=offers,
        weapons=(),
        item_count=3,
        actions=(*actions, NEXT_WAVE),
    )


def offer(price: int, **effects: float) -> ShopOffer:
    return ShopOffer(
        slot=0, item_id="item", kind="item", tier=0, price=price, locked=False,
        family="", sets=(), effects=effects, scaling={}, dps=0, mergeable=False,
    )


def select(state: ShopState) -> ShopAction:
    return SynergyShopPolicy().select_action(state, np.random.default_rng(0))


def test_reroll_uses_remaining_budget_instead_of_reroll_count() -> None:
    rich = shop(549, REROLL)
    assert select(rich) == REROLL
    assert select(replace(rich, reroll_cost=200)) == NEXT_WAVE
    low = shop(45, REROLL)
    assert select(low) == NEXT_WAVE
    assert select(replace(low, reroll_cost=0)) == REROLL


def test_buy_useful_passive_and_skip_harmful_one() -> None:
    armor = offer(65, stat_armor=2, stat_hp_regeneration=1)
    assert select(shop(549, BUY, REROLL, offers=(armor,))) == BUY
    weak_trade = offer(65, stat_armor=-2, stat_harvesting=1)
    assert select(shop(549, BUY, REROLL, offers=(weak_trade,))) == REROLL
    cheap_hp = offer(25, stat_max_hp=2, stat_percent_damage=-1)
    assert select(shop(38, BUY, REROLL, offers=(cheap_hp,))) == BUY
    weird_ghost = offer(27, stat_max_hp=3, hp_start_next_wave=-100)
    assert select(shop(549, BUY, REROLL, offers=(weird_ghost,))) == REROLL
    blood_donation = offer(92, stat_harvesting=40, lose_hp_per_second=1)
    assert select(shop(549, BUY, REROLL, offers=(blood_donation,))) == REROLL


def test_lock_high_value_passive_when_no_reroll_can_leave_purchase_money() -> None:
    armor = offer(52, stat_armor=4)
    state = shop(35, LOCK, REROLL, offers=(armor,))
    assert select(state) == LOCK
    assert select(replace(state, offers=(replace(armor, locked=True),))) == NEXT_WAVE
    assert select(replace(state, offers=(offer(52, stat_range=2),))) == NEXT_WAVE


def test_buy_mergeable_weapon_at_full_slots() -> None:
    smg = replace(
        offer(45), item_id="weapon_smg_2", family="smg", kind="weapon", tier=1,
        dps=60, scaling={"stat_ranged_damage": 0.6}, mergeable=True,
    )
    state = shop(120, BUY, REROLL, offers=(smg,))
    assert select(replace(state, weapons=(smg,) * 6)) == BUY


def test_neural_scorer_trains_offline_with_imitation_and_combat_advantages() -> None:
    state = shop(549, BUY, REROLL, offers=(offer(65, stat_lifesteal=3),))
    policy = NeuralShopPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.05)
    before = policy.distribution(state).probs[0].item()
    loss = shop_episode_loss(policy, [(state, BUY)])
    loss.backward()
    optimizer.step()
    assert policy.distribution(state).probs[0].item() > before
    advantage = torch.tensor([-0.5], requires_grad=True)
    weighted = shop_episode_loss(policy, [(state, BUY)], advantages=advantage)
    assert torch.isfinite(weighted)
    assert weighted.item() < 0
    weighted.backward()
    assert advantage.grad is None
