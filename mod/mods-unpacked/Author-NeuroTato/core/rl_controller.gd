extends Node

const TCPBridgeScript = preload("res://mods-unpacked/Author-NeuroTato/core/tcp_bridge.gd")
const StateExtractorScript = preload("res://mods-unpacked/Author-NeuroTato/core/state_extractor.gd")
const ShopAdapterScript = preload("res://mods-unpacked/Author-NeuroTato/core/shop_adapter.gd")
const TRANSITION_TIMEOUT_MS := 25000
const BUG_REPORT_ACTION := "open_bug_report"

enum Phase {
	IDLE,
	WAIT_RESET,
	WAIT_SCENE_READY,
	SEND_RESET_STATE,
	STEPPING,
	BETWEEN_WAVES,
}

var is_rl_mode := false
var ai_autopilot_enabled := false
var ai_shop_assist_enabled := false
var multi_wave := false

var listen_port := 5001
var frame_skip := 3

var current_action_vec := Vector2.ZERO

var _phase: int = Phase.IDLE
var _scale_loadout := false
var _bridge = null
var _extractor = null
var _inference = null  # 第 5 轮加载 gd_inference.gd
var _shop := ShopAdapterScript.new()
var _transition_started := 0
var _saved_disable_saving := false

var _main_node: Node = null
var _player_node: Node2D = null

var _tick := 0
var _frames_in_step := 0
var _scene_warmup_frames := 0
var _terminated := false
var _truncated := false
var _events := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

func _init() -> void:
	pause_mode = Node.PAUSE_MODE_PROCESS
	process_priority = -100
	_parse_cmdline_args()


func _ready() -> void:
	_extractor = StateExtractorScript.new()

	if is_rl_mode:
		OS.vsync_enabled = false
		_bridge = TCPBridgeScript.new()
		if _bridge.start(listen_port) != OK:
			get_tree().quit(2)
			return
		_phase = Phase.WAIT_RESET
		print("[NeuroTato] RL lockstep mode active (port=%d, frame_skip=%d)" % [listen_port, frame_skip])
	else:
		_try_load_local_inference()
		if _inference != null and _inference.is_ready():
			_reserve_autopilot_key()


func _exit_tree() -> void:
	if _bridge != null:
		_bridge.stop()


func _unhandled_input(event: InputEvent) -> void:
	if is_rl_mode:
		return
	if event is InputEventKey and event.pressed and not event.echo:
		if event.scancode == KEY_F8:
			ai_autopilot_enabled = not ai_autopilot_enabled
			if not ai_autopilot_enabled:
				current_action_vec = Vector2.ZERO
			print("[NeuroTato] Autopilot toggled: %s" % str(ai_autopilot_enabled))
		elif event.scancode == KEY_F9:
			ai_shop_assist_enabled = not ai_shop_assist_enabled
			print("[NeuroTato] Shop assistance toggled: %s" % str(ai_shop_assist_enabled))


func _physics_process(_delta: float) -> void:
	if is_rl_mode:
		_step_rl_mode()
	elif _combat_active():
		if ai_autopilot_enabled:
			_step_mod_inference()
	else:
		current_action_vec = Vector2.ZERO
		if ai_shop_assist_enabled:
			_shop.assist(get_tree().current_scene)


# === 外部扩展钩子（由 main_ext.gd / player_ext.gd 调用） ===

func should_override_input() -> bool:
	return is_rl_mode or (ai_autopilot_enabled and _inference != null and _inference.is_ready() and _combat_active())


func get_override_move_vector() -> Vector2:
	return current_action_vec


func register_main(main_node: Node, player_node: Node2D) -> void:
	_main_node = main_node
	_player_node = player_node
	_terminated = false
	_truncated = false
	_frames_in_step = 0
	current_action_vec = Vector2.ZERO
	_clear_events()
	if is_rl_mode and _phase == Phase.WAIT_SCENE_READY:
		# 留 1 个物理帧让原版波次与实体生成器完成首帧初始化
		_scene_warmup_frames = 1


func record_damage(amount: float) -> void:
	_events[0] += max(0.0, amount)


func record_heal(amount: float) -> void:
	_events[1] += max(0.0, amount)


func record_materials(amount: float) -> void:
	_events[2] += max(0.0, amount)


func record_xp(amount: float) -> void:
	_events[3] += max(0.0, amount)


func record_kill(count: float = 1.0) -> void:
	_events[4] += max(0.0, count)


func notify_player_died() -> void:
	_terminated = true


func notify_wave_ended() -> void:
	if multi_wave and _terminated:
		return
	_events[5] = 1.0
	_truncated = not multi_wave
	if multi_wave and RunData.current_wave >= RunData.nb_of_waves:
		_terminated = true


# === 锁步训练核心循环 ===

func _step_rl_mode() -> void:
	if not _bridge.is_peer_connected():
		if not _bridge.accept_blocking(500):
			return

	match _phase:
		Phase.WAIT_RESET:
			_await_and_handle_command()

		Phase.WAIT_SCENE_READY:
			if is_instance_valid(_main_node) and is_instance_valid(_player_node):
				if _scene_warmup_frames > 0:
					_scene_warmup_frames -= 1
				else:
					_phase = Phase.SEND_RESET_STATE
			elif multi_wave and OS.get_ticks_msec() - _transition_started >= TRANSITION_TIMEOUT_MS:
				_reject_reset("Timed out loading combat for wave %d." % RunData.current_wave)
				_await_and_handle_command()

		Phase.SEND_RESET_STATE:
			_send_current_state()
			_clear_events()
			_await_and_handle_command()

		Phase.STEPPING:
			_tick += 1
			_frames_in_step += 1
			if _terminated or _truncated or _events[5] > 0.0 or _frames_in_step >= frame_skip:
				var wave_cleared: bool = _events[5] > 0.0
				_send_current_state()
				_clear_events()
				if _terminated or _truncated:
					current_action_vec = Vector2.ZERO
					_phase = Phase.WAIT_RESET
					_await_and_handle_command()
				elif wave_cleared:
					current_action_vec = Vector2.ZERO
					_phase = Phase.BETWEEN_WAVES
					_transition_started = OS.get_ticks_msec()
				else:
					_await_and_handle_command()

		Phase.BETWEEN_WAVES:
			_step_between_waves()


func _step_between_waves() -> void:
	if _terminated:
		_send_current_state()
		_clear_events()
		_phase = Phase.WAIT_RESET
		_await_and_handle_command()
		return

	var scene: Node = get_tree().current_scene
	var state: Dictionary = _shop.snapshot(scene)
	if state.empty():
		if OS.get_ticks_msec() - _transition_started >= TRANSITION_TIMEOUT_MS:
			_reject_reset("Timed out waiting for the upgrade or shop scene after wave %d." % RunData.current_wave)
			_await_and_handle_command()
		return
	if not _bridge.send_shop_state(state):
		get_tree().quit(1)
		return
	_await_and_handle_command(scene, state["actions"])


func _await_and_handle_command(scene: Node = null, shop_actions: Array = []) -> void:
	var cmd: Dictionary = _bridge.recv_command(60000)
	if not cmd.get("ok", false):
		push_warning("[NeuroTato] Client disconnected or timed out; quitting RL worker.")
		get_tree().quit(0)
		return

	var op := int(cmd["opcode"])
	if op == TCPBridgeScript.OPCODE_STEP and _phase != Phase.WAIT_RESET and _phase != Phase.BETWEEN_WAVES:
		current_action_vec = cmd["move_vec"]
		_frames_in_step = 0
		_phase = Phase.STEPPING
	elif op == TCPBridgeScript.OPCODE_RESET:
		_apply_reset(cmd)
	elif op == TCPBridgeScript.OPCODE_CLOSE:
		_bridge.stop()
		get_tree().quit(0)
	elif op == TCPBridgeScript.OPCODE_SHOP_ACTION and _phase == Phase.BETWEEN_WAVES:
		var action := int(cmd["action"])
		var slot := int(cmd["slot"])
		if [action, slot] in shop_actions:
			if action == ShopAdapterScript.Action.NEXT_WAVE:
				_main_node = null
				_player_node = null
				_phase = Phase.WAIT_SCENE_READY
			_shop.apply_action(scene, action, slot)
			_transition_started = OS.get_ticks_msec()
	else:
		push_warning("[NeuroTato] Unexpected opcode %d in phase %d" % [op, _phase])
		get_tree().quit(1)


func _send_current_state() -> void:
	var snap: Dictionary = _extractor.extract(_main_node, _player_node)
	var ok: bool = _bridge.send_state(
		_tick,
		_terminated,
		_truncated,
		snap["counts"],
		_events,
		snap["obs"]
	)
	if not ok:
		get_tree().quit(1)


func _apply_reset(cmd: Dictionary) -> void:
	var zone_id := str(cmd["zone"])
	var zone_data := _resolve_zone(zone_id)
	if zone_data == null:
		_reject_reset("Unknown zone '%s'." % zone_id)
		return
	if zone_data.dlc_id != "" and not ProgressData.is_dlc_available_and_active(zone_data.dlc_id):
		_reject_reset("Zone '%s' requires available DLC '%s'." % [zone_id, zone_data.dlc_id])
		return

	var character_id := str(cmd["character_id"])
	var weapon_id := str(cmd["weapon_id"])
	var char_data = ItemService.get_element_safe(ItemService.characters, character_id)
	var weap_data = ItemService.get_element_safe(ItemService.weapons, weapon_id)
	if char_data == null:
		_reject_reset("Unavailable character '%s'." % character_id)
		return
	if weap_data == null:
		_reject_reset("Unavailable weapon '%s'." % weapon_id)
		return
	var full_run := bool(cmd.get("multi_wave", false))
	if full_run and int(cmd["wave"]) > RunData.nb_of_waves:
		_reject_reset("Full-run starting wave cannot exceed %d." % RunData.nb_of_waves)
		return

	var ep_seed := int(cmd.get("seed", 0))
	seed(ep_seed)
	Utils.set_rng_seed(ep_seed)
	if int(cmd["frame_skip"]) > 0:
		frame_skip = int(cmd["frame_skip"])
	current_action_vec = Vector2.ZERO
	_tick = 0
	_terminated = false
	_truncated = false
	_clear_events()
	_main_node = null
	_player_node = null
	if full_run and not multi_wave:
		_saved_disable_saving = DebugService.disable_saving
		DebugService.disable_saving = true
	elif multi_wave and not full_run:
		DebugService.disable_saving = _saved_disable_saving
	multi_wave = full_run

	# Reset initializes bosses and elites using the selected zone.
	RunData.current_zone = zone_data.my_id
	RunData.reset(false)
	RunData.add_character(char_data, 0)
	RunData.add_weapon(weap_data, 0, true)
	RunData.add_starting_items_and_weapons()
	RunData.current_wave = max(1, int(cmd["wave"]))
	if _scale_loadout and RunData.current_wave > 1:
		_apply_wave_loadout(weap_data, RunData.current_wave)
	ZoneService.current_zone = zone_data.duplicate()

	get_tree().paused = false
	_phase = Phase.WAIT_SCENE_READY
	_transition_started = OS.get_ticks_msec()
	var err := get_tree().change_scene("res://main.tscn")
	if err != OK:
		_reject_reset("Could not load main.tscn (error %d)." % err)


func _apply_wave_loadout(weapon: WeaponData, wave: int) -> void:
	var target_slots := int(min(6, wave))
	var extra_slots := target_slots - RunData.get_player_weapons_ref(0).size()
	var upgraded_slots := int(max(0, wave - 5) / 2.0)
	var upgrade: WeaponData = weapon.upgrades_into
	var max_tier: int = RunData.get_player_effect(Keys.max_weapon_tier_hash, 0)
	for i in range(extra_slots):
		var extra_weapon := weapon
		if i < upgraded_slots and upgrade != null and upgrade.tier <= max_tier:
			extra_weapon = upgrade
		if not RunData.has_weapon_slot_available(extra_weapon, 0):
			break
		RunData.add_weapon(extra_weapon, 0)
	RunData.add_stat(Keys.stat_max_hp_hash, int(min(15, wave - 1)), 0)
	RunData.add_stat(Keys.stat_speed_hash, int(min(10, wave - 1)), 0)


func _resolve_zone(zone_id: String) -> ZoneData:
	if zone_id == "crash":
		zone_id = "0"
	for zone_data in ZoneService.zones:
		if zone_id == str(zone_data.my_id) or (zone_id != "" and zone_id == zone_data.dlc_id):
			return zone_data
	return null


func _reject_reset(message: String) -> void:
	_phase = Phase.WAIT_RESET
	if not _bridge.send_reset_error(message):
		get_tree().quit(1)


# === Mod 模式本地推理（第 5 轮接入 gd_inference.gd） ===

func _reserve_autopilot_key() -> void:
	if not InputMap.has_action(BUG_REPORT_ACTION):
		return

	# The release build polls this action and pauses combat when it sees F8.
	# Keep the bug reporter on F7, which is also its key in the editor.
	for event in InputMap.get_action_list(BUG_REPORT_ACTION):
		if not event is InputEventKey:
			continue
		if event.scancode != KEY_F8 and event.physical_scancode != KEY_F8:
			continue
		var replacement: InputEventKey = event.duplicate()
		if replacement.scancode == KEY_F8:
			replacement.scancode = KEY_F7
		if replacement.physical_scancode == KEY_F8:
			replacement.physical_scancode = KEY_F7
		InputMap.action_erase_event(BUG_REPORT_ACTION, event)
		InputMap.action_add_event(BUG_REPORT_ACTION, replacement)


func _try_load_local_inference() -> void:
	var script_path := "res://mods-unpacked/Author-NeuroTato/core/gd_inference.gd"
	if ResourceLoader.exists(script_path):
		var inf_script = load(script_path)
		_inference = inf_script.new()
		_inference.load_weights("res://mods-unpacked/Author-NeuroTato/weights/policy.bin")


func _step_mod_inference() -> void:
	_frames_in_step += 1
	if _frames_in_step < frame_skip:
		return
	_frames_in_step = 0
	if _inference != null and _inference.is_ready():
		var snap: Dictionary = _extractor.extract(_main_node, _player_node, true)
		current_action_vec = _inference.predict_direction(snap["obs"], snap["counts"])
	else:
		current_action_vec = Vector2.ZERO


func _combat_active() -> bool:
	return not get_tree().paused and is_instance_valid(_main_node) and is_instance_valid(_player_node) and not _main_node._wave_timer.is_stopped()


func _clear_events() -> void:
	for i in range(6):
		_events[i] = 0.0


func _parse_cmdline_args() -> void:
	for arg in OS.get_cmdline_args():
		if arg == "--rl-mode":
			is_rl_mode = true
		elif arg == "--rl-scaled-loadout":
			_scale_loadout = true
		elif arg.begins_with("--port="):
			listen_port = int(arg.substr("--port=".length()))
		elif arg.begins_with("--frame-skip="):
			frame_skip = max(1, int(arg.substr("--frame-skip=".length())))
