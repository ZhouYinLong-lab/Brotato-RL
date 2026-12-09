extends Reference

enum Phase { UPGRADE, CRATE, SHOP }
enum Action { BUY, REROLL, LOCK, NEXT_WAVE, CHOOSE_UPGRADE, TAKE, RECYCLE, COMBINE, REPLACE_WEAPON }

const STATS := [
	"stat_max_hp", "stat_armor", "stat_dodge", "stat_speed", "stat_hp_regeneration",
	"stat_lifesteal", "stat_percent_damage", "stat_attack_speed", "stat_crit_chance",
	"stat_melee_damage", "stat_ranged_damage", "stat_elemental_damage", "stat_engineering",
	"stat_range", "stat_harvesting", "stat_luck",
]
const STAT_WEIGHTS := {
	"stat_max_hp": 0.95, "stat_armor": 2.2, "stat_dodge": 0.48, "stat_speed": 0.75,
	"stat_hp_regeneration": 0.85, "stat_lifesteal": 0.85, "stat_percent_damage": 0.4,
	"stat_attack_speed": 0.5, "stat_crit_chance": 0.28, "stat_range": 0.055,
	"stat_harvesting": 0.55, "stat_luck": 0.16, "free_rerolls": 5.0, "xp_gain": 0.18,
	"items_price": -0.65, "pickup_range": 0.03, "consumable_heal": 0.7,
	"heal_when_pickup_gold": 0.55, "hp_start_next_wave": 0.4, "lose_hp_per_second": -45.0,
	"enemy_speed": -0.75, "enemy_damage": -0.6, "number_of_enemies": -0.2,
}
const CAP_EFFECTS := {
	"stat_max_hp": "hp_cap", "stat_speed": "speed_cap", "stat_dodge": "dodge_cap",
	"stat_crit_chance": "crit_chance_cap",
}


func snapshot(scene: Node) -> Dictionary:
	if not is_instance_valid(scene) or scene.get_tree().paused or RunData.is_coop_run:
		return {}

	var state := {"offers": [], "actions": [], "reroll_cost": 0, "rerolls": 0}
	if scene is BaseShop:
		if not _read_shop(scene, state):
			return {}
	else:
		var ui = scene.get("_upgrades_ui") if "_upgrades_ui" in scene else null
		if not is_instance_valid(ui) or not ui.visible or not ui._player_is_choosing[0]:
			return {}
		var panel = ui._get_player_container(0)
		if panel._button_pressed:
			return {}
		_read_upgrades(panel, state)

	state["wave"] = RunData.current_wave
	state["next_wave"] = RunData.get_next_wave()
	state["materials"] = RunData.get_player_gold(0)
	state["currency"] = RunData.get_player_currency(0)
	state["hp_currency"] = RunData.get_player_effect_bool(Keys.hp_shop_hash, 0)
	state["free_weapon_slots"] = RunData.get_free_weapon_slots(0)
	state["item_count"] = RunData.get_player_items_ref(0).size()
	state["structures"] = RunData.get_nb_structures(0)
	state["weapons"] = []
	var weapons: Array = RunData.get_player_weapons_ref(0)
	for i in range(weapons.size()):
		var weapon := _describe(weapons[i], i)
		state["weapons"].append(weapon)
		if state["phase"] == Phase.SHOP and weapon["mergeable"]:
			state["actions"].append([Action.COMBINE, i])

	state["stats"] = {}
	state["stat_gains"] = {}
	state["stat_caps"] = {}
	for stat in STATS:
		var stat_hash: int = Keys.generate_hash(stat)
		state["stats"][stat] = Utils.get_stat(stat_hash, 0)
		state["stat_gains"][stat] = RunData.get_stat_gain(stat_hash, 0)
	for stat in CAP_EFFECTS:
		state["stat_caps"][stat] = RunData.get_player_effect(Keys.generate_hash(CAP_EFFECTS[stat]), 0)
	if state["phase"] == Phase.SHOP and state["free_weapon_slots"] == 0 and not state["hp_currency"]:
		if not RunData.get_player_effect_bool(Keys.lock_current_weapons_hash, 0):
			_add_replacements(scene._get_shop_items_container(0), state, weapons)
	return state


func _read_shop(shop: BaseShop, state: Dictionary) -> bool:
	var container := shop._get_shop_items_container(0)
	if container._is_delay_active:
		return false

	state["phase"] = Phase.SHOP
	state["reroll_cost"] = shop._reroll_price[0]
	state["rerolls"] = shop._reroll_count[0]
	state["actions"].append([Action.NEXT_WAVE, 0])
	if RunData.get_player_gold(0) >= state["reroll_cost"] and RunData.get_player_locked_shop_items(0).size() < ItemService.NB_SHOP_ITEMS:
		state["actions"].append([Action.REROLL, 0])

	for i in range(container._shop_items.size()):
		var slot := container.get_shop_item_node(i)
		if not slot.active or slot.item_data == null:
			continue
		var offer := _describe(slot.item_data, i)
		offer["price"] = slot.value
		offer["locked"] = slot.locked
		state["offers"].append(offer)
		if RunData.get_player_currency(0) >= slot.value and (not slot.item_data is WeaponData or container._can_weapon_be_bought(slot)):
			state["actions"].append([Action.BUY, i])
		if slot.item_data.is_lockable and not RunData.get_player_effect_bool(Keys.disable_item_locking_hash, 0):
			state["actions"].append([Action.LOCK, i])
	return true


func _read_upgrades(panel: Control, state: Dictionary) -> void:
	if panel.is_showing_item():
		var item: ItemParentData = panel._item_data
		state["phase"] = Phase.CRATE
		state["offers"].append(_describe(item, 0))
		if not item is WeaponData or RunData.can_take_weapon(item, 0):
			state["actions"].append([Action.TAKE, 0])
		state["actions"].append([Action.RECYCLE, 0])
		return

	state["phase"] = Phase.UPGRADE
	state["reroll_cost"] = panel._reroll_price
	state["rerolls"] = panel._reroll_count
	var choices: Array = panel._get_upgrade_uis()
	for i in range(choices.size()):
		if choices[i].visible:
			state["offers"].append(_describe(choices[i].upgrade_data, i))
			state["actions"].append([Action.CHOOSE_UPGRADE, i])
	if panel._reroll_button.visible and RunData.get_player_gold(0) >= panel._reroll_price:
		state["actions"].append([Action.REROLL, 0])


func _describe(item: ItemParentData, slot: int) -> Dictionary:
	var data := {"slot": slot, "id": item.my_id, "kind": "item", "tier": item.tier, "effects": {}}
	for effect in item.effects:
		if effect.storage_method == Effect.StorageMethod.SUM and effect.key != "":
			data["effects"][effect.key] = data["effects"].get(effect.key, 0) + effect.value
		if effect is StructureEffect:
			data["effects"]["structures"] = data["effects"].get("structures", 0) + effect.value
	if item is UpgradeData:
		data["kind"] = "upgrade"
	if item is WeaponData:
		data["kind"] = "weapon"
		data["family"] = item.weapon_id
		data["sets"] = []
		for weapon_set in item.sets:
			data["sets"].append(weapon_set.my_id)
		var stats: WeaponStats = item.get_current_stats(0)
		data["scaling"] = {}
		for scaling in stats.scaling_stats:
			var stat = Keys.hash_to_string.get(scaling[0], scaling[0])
			if stat is String:
				data["scaling"][stat] = data["scaling"].get(stat, 0.0) + scaling[1]
		data["ranged"] = stats is RangedWeaponStats
		var projectile_count: int = stats.nb_projectiles if data["ranged"] else 1
		var cooldown: float = stats.get_cooldown_value(0, 1.0)
		if stats.additional_cooldown_every_x_shots > 0 and stats.additional_cooldown_multiplier > 1:
			cooldown += (stats.get_cooldown_value(0, stats.additional_cooldown_multiplier) - cooldown) / stats.additional_cooldown_every_x_shots
		data["hit_rate"] = projectile_count * clamp(stats.accuracy, 0.0, 1.0) / max(0.0167, cooldown)
		var crit_factor: float = 1.0 + clamp(stats.crit_chance, 0.0, 1.0) * (stats.crit_damage - 1.0)
		data["dps"] = max(0.0, data["hit_rate"] * stats.damage * crit_factor)
		var burn: BurningData = stats.burning_data
		if not burn.is_not_burning() and RunData.get_player_effect_bool(Keys.can_burn_enemies_hash, 0):
			# Repeated burns refresh on a target, so cap the estimated burn contribution.
			var uptime: float = min(1.0, burn.chance * data["hit_rate"] * burn.duration)
			data["dps"] += burn.damage * uptime
			for scaling in burn.scaling_stats:
				var stat: String = Keys.hash_to_string.get(scaling[0], "")
				if stat != "":
					data["scaling"][stat] = data["scaling"].get(stat, 0.0) + uptime * scaling[1]
		data["mergeable"] = not RunData.get_player_effect_bool(Keys.lock_current_weapons_hash, 0) and RunData.can_combine(item, 0)
	return data


func _add_replacements(container: Node, state: Dictionary, weapons: Array) -> void:
	var weights := _stat_weights(state)
	var refunds := []
	for weapon in weapons:
		refunds.append(_recycle_value(weapon))
	for offer in state["offers"]:
		if offer["kind"] != "weapon":
			continue
		var slot: ShopItem = container.get_shop_item_node(offer["slot"])
		if offer["price"] <= state["currency"] and container._can_weapon_be_bought(slot):
			continue
		var best_gain := 0.0
		for i in range(weapons.size()):
			if offer["price"] > state["currency"] + refunds[i] or not _can_replace(slot.item_data, weapons, i):
				continue
			var remaining: Array = state["weapons"].duplicate()
			var old: Dictionary = remaining[i]
			remaining.remove(i)
			var old_value := _weapon_value(old, state, remaining, weights)
			var gain := _weapon_value(offer, state, remaining, weights) - old_value
			if gain >= max(6.0, 0.22 * old_value) and gain > best_gain:
				best_gain = gain
				offer["replace_weapon_slot"] = i
				offer["replacement_cost"] = max(0, offer["price"] - refunds[i])
		if best_gain > 0:
			offer["replacement_gain"] = best_gain
			state["actions"].append([Action.REPLACE_WEAPON, offer["slot"]])


func _can_replace(offer: WeaponData, weapons: Array, recycle_index: int) -> bool:
	# Mirror ShopItemsContainer's tier and type rules for the inventory after recycling.
	if offer.tier < RunData.get_player_effect(Keys.min_weapon_tier_hash, 0) or offer.tier > RunData.get_player_effect(Keys.max_weapon_tier_hash, 0):
		return false
	if offer.type == WeaponType.MELEE and RunData.get_player_effect_bool(Keys.no_melee_weapons_hash, 0):
		return false
	if offer.type == WeaponType.RANGED and RunData.get_player_effect_bool(Keys.no_ranged_weapons_hash, 0):
		return false
	var no_duplicates := RunData.get_player_effect_bool(Keys.no_duplicate_weapons_hash, 0)
	var same_type := 0
	for i in range(weapons.size()):
		if i == recycle_index:
			continue
		if no_duplicates and weapons[i].weapon_id == offer.weapon_id:
			return false
		if weapons[i].type == offer.type:
			same_type += 1
	var type_cap: int = Keys.max_melee_weapons_hash if offer.type == WeaponType.MELEE else Keys.max_ranged_weapons_hash
	return offer.type == -1 or same_type < RunData.get_player_effect(type_cap, 0)


func _recycle_value(weapon: WeaponData) -> int:
	# RunData.recycle_weapon grants materials unless the character burns weapons for a bonus.
	if RunData.get_player_effect_bool(Keys.burn_weapon_give_primitive_bonus_hash, 0):
		return 0
	var base_value: int = weapon.value
	for price in RunData.get_player_effect(Keys.specific_items_price_hash, 0):
		if Keys.hash_to_string[price[0]] in weapon.my_id:
			base_value = int(base_value * price[1])
			break
	return ItemService.get_recycling_value(RunData.current_wave, base_value, 0, true)


func _replace_weapon(scene: BaseShop, index: int) -> void:
	var state := snapshot(scene)
	if not [Action.REPLACE_WEAPON, index] in state.get("actions", []):
		return
	var owned_index := -1
	for offer in state["offers"]:
		if offer["slot"] == index:
			owned_index = offer["replace_weapon_slot"]
			break
	if owned_index < 0:
		return
	var container := scene._get_shop_items_container(0)
	var slot: ShopItem = container.get_shop_item_node(index)
	var item: ItemParentData = slot.item_data
	scene._on_item_discard_button_pressed(RunData.get_player_weapons_ref(0)[owned_index], 0)
	if slot.active and slot.item_data == item and container._can_weapon_be_bought(slot) and RunData.get_player_currency(0) >= slot.value:
		_buy(slot)


func _buy(slot: ShopItem) -> void:
	if slot.item_data.is_meca and slot.effect_choice_selected < 0:
		slot._on_EffectButton0_pressed()
	slot._on_BuyButton_pressed()


func apply_action(scene: Node, action: int, index: int) -> void:
	if scene is BaseShop:
		match action:
			Action.NEXT_WAVE:
				scene._on_GoButton_pressed(0)
			Action.REROLL:
				scene._on_RerollButton_pressed(0)
			Action.COMBINE:
				scene._on_item_combine_button_pressed(RunData.get_player_weapons_ref(0)[index], 0)
			Action.REPLACE_WEAPON:
				_replace_weapon(scene, index)
			Action.BUY, Action.LOCK:
				var slot: ShopItem = scene._get_shop_items_container(0).get_shop_item_node(index)
				if action == Action.LOCK:
					slot.change_lock_status(not slot.locked)
				else:
					_buy(slot)
		return

	var panel = scene.get("_upgrades_ui")._get_player_container(0)
	match action:
		Action.CHOOSE_UPGRADE:
			panel._on_choose_button_pressed(panel._get_upgrade_uis()[index].upgrade_data)
		Action.REROLL:
			panel._on_RerollButton_pressed()
		Action.TAKE:
			if panel._item_data.is_meca and panel._meca_effect_choice_selected < 0:
				panel._on_MecaEffectButton0_pressed()
			panel._on_TakeButton_pressed()
		Action.RECYCLE:
			panel._on_DiscardButton_pressed()


func assist(scene: Node) -> void:
	var state := snapshot(scene)
	if state.empty():
		return
	var actions: Array = state["actions"]
	var weights := _stat_weights(state)
	match int(state["phase"]):
		Phase.CRATE:
			var take := [Action.TAKE, 0] in actions and _offer_value(state["offers"][0], state, weights) >= 0
			var action: int = Action.TAKE if take else Action.RECYCLE
			apply_action(scene, action, 0)
		Phase.UPGRADE:
			var best_slot := -1
			var best_value := -INF
			for offer in state["offers"]:
				var value := _offer_value(offer, state, weights)
				if value > best_value:
					best_slot = offer["slot"]
					best_value = value
			if best_slot >= 0:
				apply_action(scene, Action.CHOOSE_UPGRADE, best_slot)
		Phase.SHOP:
			var action := _choose_shop_action(state, weights)
			apply_action(scene, action[0], action[1])


func _stat_weights(state: Dictionary) -> Dictionary:
	# Keep the live scoring aligned with the Python shop policy.
	var weights := STAT_WEIGHTS.duplicate()
	var remaining_waves: float = max(0.0, (RunData.nb_of_waves - state["wave"]) / 19.0)
	for stat in ["stat_harvesting", "free_rerolls", "xp_gain", "items_price"]:
		weights[stat] *= remaining_waves
	for pair in [["stat_max_hp", 12 + 3 * state["wave"]], ["stat_armor", 1 + state["wave"]]]:
		var shortfall: float = 1.0 - state["stats"][pair[0]] / float(pair[1])
		weights[pair[0]] *= 1.0 + 0.5 * clamp(shortfall, 0.0, 1.0)
	if state["stats"]["stat_speed"] < 15:
		weights["stat_speed"] *= 1.5
	var weapon_count: int = max(1, state["weapons"].size())
	var ranged_count := 0
	var hit_rate := 0.0
	for weapon in state["weapons"]:
		ranged_count += int(weapon["ranged"])
		hit_rate += weapon["hit_rate"]
		for stat in weapon["scaling"]:
			weights[stat] = weights.get(stat, 0.0) + 3.0 * weapon["scaling"][stat] / weapon_count
	var ranged_fraction := float(ranged_count) / weapon_count
	var direct_share: float = float(state["weapons"].size()) / max(1, state["weapons"].size() + state["structures"])
	for stat in ["stat_percent_damage", "stat_attack_speed", "stat_crit_chance", "stat_lifesteal"]:
		weights[stat] *= 0.25 + 0.75 * direct_share
	weights["stat_lifesteal"] *= 0.6 + min(1.0, hit_rate / 30.0)
	weights["stat_engineering"] = weights.get("stat_engineering", 0.0) + 0.9 * min(3, state["structures"])
	weights["piercing"] = 5.0 * ranged_fraction
	weights["piercing_damage"] = 0.04 * ranged_fraction
	weights["bounce"] = 6.0 * ranged_fraction
	weights["structures"] = 3.0 + 0.25 * max(0.0, state["stats"]["stat_engineering"])
	return weights


func _effect_value(offer: Dictionary, state: Dictionary, weights: Dictionary) -> float:
	var value := 0.0
	for stat in offer["effects"]:
		var delta: float = offer["effects"][stat] * state["stat_gains"].get(stat, 1.0)
		if stat in state["stat_caps"]:
			var current: float = state["stats"][stat]
			var cap: float = state["stat_caps"][stat]
			delta = min(cap, current + delta) - min(cap, current)
		value += weights.get(stat, 0.0) * delta
	return value


func _weapon_value(offer: Dictionary, state: Dictionary, peers: Array, weights: Dictionary) -> float:
	var value: float = 0.5 * _effect_value(offer, state, weights) + 6 * offer["tier"] + 8.0 * log(1.0 + offer["dps"] / 12.0)
	for weapon in peers:
		if offer["family"] == weapon["family"]:
			value += 2.0
		for weapon_set in offer["sets"]:
			if weapon_set in weapon["sets"]:
				value += 1.2
				break
	var scaling_fit := 0.0
	for stat in offer["scaling"]:
		scaling_fit += clamp(offer["scaling"][stat], 0.0, 1.0) * max(0.0, weights.get(stat, 0.0) - STAT_WEIGHTS.get(stat, 0.0))
	return value + min(5.0, scaling_fit)


func _offer_value(offer: Dictionary, state: Dictionary, weights: Dictionary) -> float:
	if offer["kind"] == "weapon":
		var slots: int = state["free_weapon_slots"]
		var slot_value: float = 10 + 2 * min(4, slots) if slots > 0 else 4.0
		return slot_value + _weapon_value(offer, state, state["weapons"], weights)
	var value := _effect_value(offer, state, weights)
	return value + 0.5 * offer["tier"] if offer["kind"] == "item" and value > 0 else value


func _choose_shop_action(state: Dictionary, weights: Dictionary) -> Array:
	var actions: Array = state["actions"]
	var best_buy := []
	var best_buy_score := 0.0
	var best_lock := -1
	var best_lock_score := -INF
	var has_lock := false
	var uses_hp: bool = state["hp_currency"]
	var cost: int = state["reroll_cost"]
	var materials: int = state["materials"]
	var purchase_budget: int = 0 if uses_hp else 12 + 3 * state["wave"]
	# Limit autonomous rerolls so a shop visit finishes and leaves a purchase budget.
	var can_reroll: bool = state["rerolls"] == 0 and [Action.REROLL, 0] in actions and (cost == 0 or (cost <= 0.30 * materials and materials - cost >= purchase_budget))
	for offer in state["offers"]:
		var slot: int = offer["slot"]
		var is_weapon: bool = offer["kind"] == "weapon"
		var value := _offer_value(offer, state, weights)
		var safe_buy: bool = not uses_hp or (is_weapon and state["currency"] - offer["price"] >= 10)
		var buy := [Action.BUY, slot]
		var price: int = offer["price"]
		var buy_value := value
		if [Action.REPLACE_WEAPON, slot] in actions:
			buy[0] = Action.REPLACE_WEAPON
			price = offer["replacement_cost"]
			buy_value = offer["replacement_gain"]
		if buy in actions and safe_buy:
			var price_weight := 0.02
			if can_reroll:
				price_weight += 0.08 * price / max(1, state["currency"])
			var score := buy_value - price_weight * price
			if score > best_buy_score:
				best_buy = buy
				best_buy_score = score
		if offer["locked"]:
			has_lock = true
		if not uses_hp and offer["price"] > state["currency"] and [Action.LOCK, slot] in actions:
			var score: float = value - 0.08 * offer["price"]
			if (not is_weapon or state["free_weapon_slots"] > 0 or offer["mergeable"]) and score > best_lock_score:
				best_lock = slot
				best_lock_score = score

	if not best_buy.empty():
		return best_buy
	if can_reroll:
		return [Action.REROLL, 0]
	if not has_lock and best_lock >= 0 and best_lock_score >= 2.0:
		return [Action.LOCK, best_lock]
	return [Action.NEXT_WAVE, 0]
