extends Node

const TCPBridgeScript = preload("res://mods-unpacked/Author-NeuroTato/core/tcp_bridge.gd")
const StateExtractorScript = preload("res://mods-unpacked/Author-NeuroTato/core/state_extractor.gd")

enum Phase {
	IDLE,
	WAIT_RESET,
	WAIT_SCENE_READY,
	SEND_RESET_STATE,
	STEPPING,
}

var is_rl_mode := false
var ai_autopilot_enabled := false

var listen_port := 5001
var frame_skip := 3

var current_action_vec := Vector2.ZERO

var _phase: int = Phase.IDLE
var _bridge = null
var _extractor = null
var _inference = null  # 第 5 轮加载 gd_inference.gd

var _main_node: Node = null
var _player_node: Node2D = null

var _tick := 0
var _frames_in_step := 0
var _scene_warmup_frames := 0
var _terminated := false
var _truncated := false
var _events := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# 待执行的 RESET 参数
var _pending_reset := {}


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


func _physics_process(_delta: float) -> void:
	if is_rl_mode:
		_step_rl_mode()
	elif ai_autopilot_enabled:
		_step_mod_inference()


# === 外部扩展钩子（由 main_ext.gd / player_ext.gd 调用） ===

func should_override_input() -> bool:
	return is_rl_mode or ai_autopilot_enabled


func get_override_move_vector() -> Vector2:
	return current_action_vec


func register_main(main_node: Node, player_node: Node2D) -> void:
	_main_node = main_node
	_player_node = player_node
	_terminated = false
	_truncated = false
	_tick = 0
	_frames_in_step = 0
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
	_events[5] = 1.0
	_truncated = true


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

		Phase.SEND_RESET_STATE:
			_send_current_state()
			_clear_events()
			_await_and_handle_command()

		Phase.STEPPING:
			_tick += 1
			_frames_in_step += 1
			if _terminated or _truncated or _frames_in_step >= frame_skip:
				_send_current_state()
				_clear_events()
				if _terminated or _truncated:
					current_action_vec = Vector2.ZERO
					_phase = Phase.WAIT_RESET
					_await_and_handle_command()
				else:
					_await_and_handle_command()


func _await_and_handle_command() -> void:
	var cmd: Dictionary = _bridge.recv_command(60000)
	if not cmd.get("ok", false):
		push_warning("[NeuroTato] Client disconnected or timed out; quitting RL worker.")
		get_tree().quit(0)
		return

	var op := int(cmd["opcode"])
	if op == TCPBridgeScript.OPCODE_STEP:
		current_action_vec = cmd["move_vec"]
		_frames_in_step = 0
		_phase = Phase.STEPPING
	elif op == TCPBridgeScript.OPCODE_RESET:
		_pending_reset = cmd
		if int(cmd["frame_skip"]) > 0:
			frame_skip = int(cmd["frame_skip"])
		_apply_reset(cmd)
	elif op == TCPBridgeScript.OPCODE_CLOSE:
		_bridge.stop()
		get_tree().quit(0)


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
	var ep_seed := int(cmd.get("seed", 0))
	seed(ep_seed)
	var utils_node = get_node_or_null("/root/Utils")
	if is_instance_valid(utils_node) and utils_node.has_method("set_rng_seed"):
		utils_node.set_rng_seed(ep_seed)
	current_action_vec = Vector2.ZERO
	_terminated = false
	_truncated = false
	_clear_events()
	_main_node = null
	_player_node = null

	_configure_run_data(
		int(cmd.get("wave", 1)),
		str(cmd.get("character_id", "character_well_rounded")),
		str(cmd.get("weapon_id", "weapon_smg_1"))
	)

	get_tree().paused = false
	_phase = Phase.WAIT_SCENE_READY
	var err := get_tree().change_scene("res://main.tscn")
	if err != OK:
		push_error("[NeuroTato] change_scene('res://main.tscn') failed: %d" % err)


func _configure_run_data(wave: int, character_id: String, weapon_id: String) -> void:
	var rd = get_node_or_null("/root/RunData")
	if not is_instance_valid(rd):
		return
	if "current_zone" in rd:
		rd.current_zone = 0
	if rd.has_method("reset"):
		rd.reset(false)
	elif rd.has_method("reset_run"):
		rd.reset_run()

	var is_svc = get_node_or_null("/root/ItemService")
	if is_instance_valid(is_svc):
		var char_data = null
		var weap_data = null
		if is_svc.has_method("get_element_safe"):
			char_data = is_svc.get_element_safe(is_svc.characters, character_id)
			weap_data = is_svc.get_element_safe(is_svc.weapons, weapon_id)
		if char_data != null and rd.has_method("add_character"):
			rd.add_character(char_data, 0)
		if weap_data != null and rd.has_method("add_weapon"):
			rd.add_weapon(weap_data, 0, true)

	if rd.has_method("add_starting_items_and_weapons"):
		rd.add_starting_items_and_weapons()
	if "current_wave" in rd:
		rd.current_wave = max(1, wave)


# === Mod 模式本地推理（第 5 轮接入 gd_inference.gd） ===

func _try_load_local_inference() -> void:
	var script_path := "res://mods-unpacked/Author-NeuroTato/core/gd_inference.gd"
	if ResourceLoader.exists(script_path):
		var inf_script = load(script_path)
		_inference = inf_script.new()
		_inference.load_weights("res://mods-unpacked/Author-NeuroTato/weights/policy.bin")


func _step_mod_inference() -> void:
	if not is_instance_valid(_main_node) or not is_instance_valid(_player_node):
		return
	_frames_in_step += 1
	if _frames_in_step < frame_skip:
		return
	_frames_in_step = 0
	if _inference != null and _inference.is_ready():
		var snap: Dictionary = _extractor.extract(_main_node, _player_node)
		current_action_vec = _inference.predict_direction(snap["obs"], snap["counts"])
	else:
		current_action_vec = Vector2.ZERO


func _clear_events() -> void:
	for i in range(6):
		_events[i] = 0.0


func _parse_cmdline_args() -> void:
	for arg in OS.get_cmdline_args():
		if arg == "--rl-mode":
			is_rl_mode = true
		elif arg.begins_with("--port="):
			listen_port = int(arg.substr("--port=".length()))
		elif arg.begins_with("--frame-skip="):
			frame_skip = max(1, int(arg.substr("--frame-skip=".length())))
