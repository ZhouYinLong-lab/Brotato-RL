extends Reference

enum Phase { UPGRADE, CRATE, SHOP }
enum Action { BUY, REROLL, LOCK, NEXT_WAVE, CHOOSE_UPGRADE, TAKE, RECYCLE, COMBINE }

const STATS := [
	"stat_max_hp", "stat_armor", "stat_dodge", "stat_speed", "stat_hp_regeneration",
	"stat_lifesteal", "stat_percent_damage", "stat_attack_speed", "stat_crit_chance",
	"stat_melee_damage", "stat_ranged_damage", "stat_elemental_damage", "stat_engineering",
	"stat_range", "stat_harvesting", "stat_luck",
]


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
	state["weapons"] = []
	var weapons: Array = RunData.get_player_weapons_ref(0)
	for i in range(weapons.size()):
		var weapon := _describe(weapons[i], i)
		state["weapons"].append(weapon)
		if state["phase"] == Phase.SHOP and weapon["mergeable"]:
			state["actions"].append([Action.COMBINE, i])

	state["stats"] = {}
	for stat in STATS:
		state["stats"][stat] = RunData.get_stat(Keys.generate_hash(stat), 0)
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
	if item is UpgradeData:
		data["kind"] = "upgrade"
	if item is WeaponData:
		data["kind"] = "weapon"
		data["family"] = item.weapon_id
		data["sets"] = []
		for weapon_set in item.sets:
			data["sets"].append(weapon_set.my_id)
		data["scaling"] = {}
		for scaling in item.stats.scaling_stats:
			var stat = Keys.hash_to_string.get(scaling[0], scaling[0])
			if stat is String:
				data["scaling"][stat] = scaling[1]
		data["dps"] = item.stats.damage * 60.0 / max(1, item.stats.cooldown)
		data["mergeable"] = not RunData.get_player_effect_bool(Keys.lock_current_weapons_hash, 0) and RunData.can_combine(item, 0)
	return data


func apply_action(scene: Node, action: int, index: int) -> void:
	if scene is BaseShop:
		match action:
			Action.NEXT_WAVE:
				scene._on_GoButton_pressed(0)
			Action.REROLL:
				scene._on_RerollButton_pressed(0)
			Action.COMBINE:
				scene._on_item_combine_button_pressed(RunData.get_player_weapons_ref(0)[index], 0)
			Action.BUY, Action.LOCK:
				var slot: ShopItem = scene._get_shop_items_container(0).get_shop_item_node(index)
				if action == Action.LOCK:
					slot.change_lock_status(not slot.locked)
				else:
					if slot.item_data.is_meca and slot.effect_choice_selected < 0:
						slot._on_EffectButton0_pressed()
					slot._on_BuyButton_pressed()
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
	var best := []
	var best_score := -INF
	for action in state["actions"]:
		match int(action[0]):
			Action.TAKE:
				apply_action(scene, Action.TAKE, 0)
				return
			Action.RECYCLE:
				best = action
			Action.BUY, Action.CHOOSE_UPGRADE:
				for offer in state["offers"]:
					if offer["slot"] != action[1]:
						continue
					var score := float(offer["tier"])
					if action[0] == Action.BUY:
						if state["hp_currency"] or offer["kind"] != "weapon":
							continue
						for weapon in state["weapons"]:
							if weapon["family"] == offer["family"]:
								score += 4.0
					if score > best_score:
						best = action
						best_score = score
	if not best.empty():
		apply_action(scene, best[0], best[1])
