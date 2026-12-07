from __future__ import annotations

import argparse

import numpy as np

from rl.env.brotato_env import BrotatoEnv
from rl.protocol import ShopAction, ShopActionKind as Action, ShopState
from rl.shop import SynergyShopPolicy


class SmokeShopPolicy(SynergyShopPolicy):
    def select_action(self, state: ShopState, rng: np.random.Generator) -> ShopAction:
        # Exercise item purchases even when the baseline would buy another SMG.
        if state.wave == 2:
            for offer in state.offers:
                buy = ShopAction(Action.BUY, offer.slot)
                if offer.kind == "item" and buy in state.actions:
                    return buy
        return super().select_action(state, rng)


def run_smoke(env: BrotatoEnv) -> None:
    env.shop_policy = SmokeShopPolicy()
    obs, info = env.reset(seed=42, options={"wave": 1, "multi_wave": True})
    assert info["wave"] == 1 and info["tick"] == 0
    patrol_side = 0
    cleared_waves = []
    purchased_kinds = set()
    upgrades = 0
    previous_tick = -1
    wave_one_weapons = 0
    for _ in range(1500):
        if obs["player"][(10, 12, 9, 11)[patrol_side]] <= 0.2:
            patrol_side = (patrol_side + 1) % 4
        obs, _, terminated, truncated, info = env.step((3, 5, 7, 1)[patrol_side])
        assert not terminated and not truncated, info
        assert info["tick"] > previous_tick
        previous_tick = info["tick"]
        if not info["wave_cleared"]:
            continue

        wave = info["cleared_wave"]
        assert info["wave"] == wave + 1
        assert obs["player"][8] > 0.9
        assert info["ep_materials"] > 0
        cleared_waves.append(wave)
        decisions = info["shop_decisions"]
        if wave == 2:
            assert len(decisions[0][0].weapons) == wave_one_weapons > 1
        for i, (state, action) in enumerate(decisions):
            if action.kind == Action.CHOOSE_UPGRADE:
                upgrades += 1
            if action.kind in (Action.BUY, Action.CHOOSE_UPGRADE, Action.TAKE):
                offer = next(offer for offer in state.offers if offer.slot == action.slot)
                print(f"Wave {wave} {state.phase.name} {action.kind.name} {offer.item_id} ({offer.price})")
                if action.kind == Action.BUY:
                    purchased_kinds.add(offer.kind)
                    after = decisions[i + 1][0]
                    assert after.materials == state.materials - offer.price
                    if offer.kind == "item":
                        assert after.item_count == state.item_count + 1
        last_state, last_action = decisions[-1]
        assert last_action.kind == Action.NEXT_WAVE
        wave_one_weapons = len(last_state.weapons)
        print(f"Wave {wave} -> {info['wave']} | materials collected this run={info['ep_materials']:.0f} "
              f"| equipped weapons={len(last_state.weapons)} | items={last_state.item_count}")
        if info["wave"] == 3:
            break

    assert cleared_waves == [1, 2]
    assert purchased_kinds == {"weapon", "item"} and upgrades >= 2

    obs, info = env.reset(seed=42, options={"wave": 1, "multi_wave": False})
    assert info["wave"] == 1 and info["tick"] == 0
    patrol_side = 0
    for _ in range(500):
        if obs["player"][(10, 12, 9, 11)[patrol_side]] <= 0.2:
            patrol_side = (patrol_side + 1) % 4
        obs, _, terminated, truncated, info = env.step((3, 5, 7, 1)[patrol_side])
        if terminated or truncated:
            break
    assert truncated and not terminated and info["wave_cleared"] and "shop_decisions" not in info
    print(f"Legacy Wave 1 truncated at tick {info['tick']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live NeuroTato full-run and legacy bridge smoke test")
    parser.add_argument("--godot-exe")
    parser.add_argument("--project-dir")
    parser.add_argument("--port", type=int)
    parser.add_argument("--attach", action="store_true")
    args = parser.parse_args()
    env = BrotatoEnv(
        godot_exe=args.godot_exe, project_dir=args.project_dir, launch_godot=not args.attach,
        port=args.port, multi_wave=True,
    )
    try:
        run_smoke(env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
