extends Reference

const TacticalMovement = preload("res://mods-unpacked/Author-NeuroTato/core/tactical_movement.gd")

const EXPECTED_MAGIC := "NTAT"
const EXPECTED_FORMAT_VERSION := 1
const EXPECTED_PROTOCOL_VERSION := 1

const ACT_LINEAR := 0
const ACT_RELU := 1
const ACT_TANH := 2

const MODE_DISCRETE := 0
const MODE_CONTINUOUS := 1

# 与 state_extractor.gd 中 obs_buf 的切片偏移严格对齐
const PLAYER_DIM := 15
const ENEMY_DIM := 7
const PROJECTILE_DIM := 4
const SPAWN_DIM := 3
const PICKUP_DIM := 3

const MAX_ENEMIES := 32
const MAX_PROJECTILES := 32
const MAX_SPAWNS := 16
const MAX_PICKUPS := 16

const OFF_PLAYER := 0
const OFF_ENEMIES := PLAYER_DIM
const OFF_PROJECTILES := OFF_ENEMIES + MAX_ENEMIES * ENEMY_DIM
const OFF_SPAWNS := OFF_PROJECTILES + MAX_PROJECTILES * PROJECTILE_DIM
const OFF_PICKUPS := OFF_SPAWNS + MAX_SPAWNS * SPAWN_DIM

const EXPECTED_NORMS := [1200.0, 500.0, 100.0, 500.0, 100.0, 200.0, 2.0]

const INV_SQRT2 := 0.7071067811865475

# 与 rl/protocol.py 的 DISCRETE_DIRECTIONS 严格一致（Godot 2D: +x 右, +y 下）
const DISCRETE_DIRECTIONS := [
	Vector2(0.0, 0.0),
	Vector2(0.0, -1.0),
	Vector2(INV_SQRT2, -INV_SQRT2),
	Vector2(1.0, 0.0),
	Vector2(INV_SQRT2, INV_SQRT2),
	Vector2(0.0, 1.0),
	Vector2(-INV_SQRT2, INV_SQRT2),
	Vector2(-1.0, 0.0),
	Vector2(-INV_SQRT2, -INV_SQRT2),
]

var _ready_flag := false
var _action_mode := MODE_DISCRETE
var _k_enemies := 12
var _k_projectiles := 12
var _k_spawns := 6
var _k_pickups := 6
var _input_dim := 0

var _layers := []
var _input_buf := []
var _active_inputs := []
var _active_indices := []
var _next_inputs := []
var _next_indices := []
var _tactics := TacticalMovement.new()


func is_ready() -> bool:
	return _ready_flag


func load_weights(path: String) -> bool:
	_ready_flag = false
	_layers.clear()

	var f := File.new()
	if not f.file_exists(path):
		push_warning("[NeuroTato] Policy weights not found at %s (F8 autopilot disabled)" % path)
		return false
	if f.open(path, File.READ) != OK:
		push_error("[NeuroTato] Failed to open policy weights: %s" % path)
		return false
	var raw := f.get_buffer(f.get_len())
	f.close()

	var buf := StreamPeerBuffer.new()
	buf.big_endian = false
	buf.data_array = raw

	var magic := buf.get_utf8_string(4)
	if magic != EXPECTED_MAGIC:
		push_error("[NeuroTato] Invalid weights magic: %s" % magic)
		return false

	var fmt_ver := buf.get_u32()
	var proto_ver := buf.get_u32()
	if fmt_ver != EXPECTED_FORMAT_VERSION or proto_ver != EXPECTED_PROTOCOL_VERSION:
		push_error("[NeuroTato] Version mismatch: fmt=%d proto=%d" % [fmt_ver, proto_ver])
		return false

	_action_mode = buf.get_u32()
	_k_enemies = buf.get_u32()
	_k_projectiles = buf.get_u32()
	_k_spawns = buf.get_u32()
	_k_pickups = buf.get_u32()

	# 核对归一化常量是否与 state_extractor.gd 一致
	for i in range(7):
		var norm_val := buf.get_float()
		if abs(norm_val - EXPECTED_NORMS[i]) > 1e-3:
			push_warning("[NeuroTato] Normalization mismatch at idx %d: bin=%f, gd=%f" % [i, norm_val, EXPECTED_NORMS[i]])

	var num_layers := buf.get_u32()
	if num_layers <= 0 or num_layers > 16:
		push_error("[NeuroTato] Invalid layer count: %d" % num_layers)
		return false

	_input_dim = (
		PLAYER_DIM
		+ _k_enemies * (ENEMY_DIM + 1)
		+ _k_projectiles * (PROJECTILE_DIM + 1)
		+ _k_spawns * (SPAWN_DIM + 1)
		+ _k_pickups * (PICKUP_DIM + 1)
	)
	_input_buf.resize(_input_dim)

	for l_idx in range(num_layers):
		var in_dim := buf.get_u32()
		var out_dim := buf.get_u32()
		var act := buf.get_u32()
		if l_idx == 0 and in_dim != _input_dim:
			push_error("[NeuroTato] Input dim mismatch: expected %d, got %d" % [_input_dim, in_dim])
			return false

		var w_count := out_dim * in_dim
		var weights := []
		weights.resize(w_count)
		for wi in range(w_count):
			weights[wi] = buf.get_float()

		var biases := []
		biases.resize(out_dim)
		for bi in range(out_dim):
			biases[bi] = buf.get_float()

		# Godot's native Basis.xform multiplies three inputs into three
		# outputs at once. Pad the last block of each layer with zeroes.
		var input_blocks := int(ceil(in_dim / 3.0))
		var output_blocks := int(ceil(out_dim / 3.0))
		var rows := []
		var bias_blocks := []
		for o in range(0, output_blocks * 3, 3):
			var blocks := []
			bias_blocks.append(_read_vec3(biases, o))
			for i in range(0, input_blocks * 3, 3):
				var width: int = min(3, in_dim - i)
				var row0 := _read_vec3(weights, o * in_dim + i, width)
				var row1 := _read_vec3(weights, (o + 1) * in_dim + i, width) if o + 1 < out_dim else Vector3.ZERO
				var row2 := _read_vec3(weights, (o + 2) * in_dim + i, width) if o + 2 < out_dim else Vector3.ZERO
				blocks.append(Basis(row0, row1, row2).transposed())
			rows.append(blocks)
		var out_buf := []
		out_buf.resize(out_dim)

		_layers.append({
			"out_dim": out_dim,
			"act": act,
			"rows": rows,
			"biases": bias_blocks,
			"out_buf": out_buf,
		})

	_ready_flag = true
	print("[NeuroTato] Loaded policy weights (%d layers, input=%d) from %s" % [num_layers, _input_dim, path])
	return true


func predict_direction(obs_floats: Array, counts: Dictionary, apply_tactics: bool = true) -> Vector2:
	if not _ready_flag:
		return Vector2.ZERO

	_pack_input(obs_floats, counts)
	var logits := _forward()

	if _action_mode == MODE_DISCRETE:
		if apply_tactics and logits.size() == DISCRETE_DIRECTIONS.size():
			return _tactics.select_direction(logits, DISCRETE_DIRECTIONS, obs_floats, counts)
		var best_idx := 0
		for i in range(1, logits.size()):
			if logits[i] > logits[best_idx]:
				best_idx = i
		if best_idx < DISCRETE_DIRECTIONS.size():
			return DISCRETE_DIRECTIONS[best_idx]
		return Vector2.ZERO

	var vx: float = clamp(float(logits[0]), -1.0, 1.0)
	var vy: float = clamp(float(logits[1]), -1.0, 1.0)
	var v := Vector2(vx, vy)
	if v.length_squared() > 1.0:
		v = v.normalized()
	return v


func _forward() -> Array:
	_active_inputs.clear()
	_active_indices.clear()
	for i in range(0, _input_dim, 3):
		var values := _read_vec3(_input_buf, i)
		if values != Vector3.ZERO:
			_active_inputs.append(values)
			_active_indices.append(i / 3)

	for layer_idx in range(_layers.size()):
		var layer: Dictionary = _layers[layer_idx]
		var out_dim: int = layer["out_dim"]
		var act: int = layer["act"]
		var rows: Array = layer["rows"]
		var biases: Array = layer["biases"]
		var out: Array = layer["out_buf"]
		var last_layer := layer_idx == _layers.size() - 1
		var active := range(_active_inputs.size())
		_next_inputs.clear()
		_next_indices.clear()

		for row in range(rows.size()):
			var acc: Vector3 = biases[row]
			var blocks: Array = rows[row]
			for j in active:
				var block: Basis = blocks[_active_indices[j]]
				acc += block.xform(_active_inputs[j])
			if act == ACT_RELU:
				acc = Vector3(max(0.0, acc.x), max(0.0, acc.y), max(0.0, acc.z))
			elif act == ACT_TANH:
				acc = Vector3(tanh(acc.x), tanh(acc.y), tanh(acc.z))
			if last_layer:
				var o := row * 3
				out[o] = acc.x
				if o + 1 < out_dim:
					out[o + 1] = acc.y
				if o + 2 < out_dim:
					out[o + 2] = acc.z
			elif acc != Vector3.ZERO:
				_next_inputs.append(acc)
				_next_indices.append(row)

		var prev_inputs := _active_inputs
		var prev_indices := _active_indices
		_active_inputs = _next_inputs
		_active_indices = _next_indices
		_next_inputs = prev_inputs
		_next_indices = prev_indices
	return _layers.back()["out_buf"]


func _read_vec3(values: Array, start: int, width: int = 3) -> Vector3:
	return Vector3(
		values[start],
		values[start + 1] if width > 1 and start + 1 < values.size() else 0.0,
		values[start + 2] if width > 2 and start + 2 < values.size() else 0.0
	)


func _pack_input(obs_floats: Array, counts: Dictionary) -> void:
	var c := 0
	# 1. Player (15 floats)
	for i in range(PLAYER_DIM):
		_input_buf[c + i] = obs_floats[OFF_PLAYER + i]
	c += PLAYER_DIM

	# 2. Top-K Entities + 1 valid mask bit each
	c = _pack_group(obs_floats, OFF_ENEMIES, ENEMY_DIM, _k_enemies, int(counts.get("enemies", 0)), c)
	c = _pack_group(obs_floats, OFF_PROJECTILES, PROJECTILE_DIM, _k_projectiles, int(counts.get("projectiles", 0)), c)
	c = _pack_group(obs_floats, OFF_SPAWNS, SPAWN_DIM, _k_spawns, int(counts.get("spawns", 0)), c)
	_pack_group(obs_floats, OFF_PICKUPS, PICKUP_DIM, _k_pickups, int(counts.get("pickups", 0)), c)


func _pack_group(
	obs_floats: Array,
	src_offset: int,
	feat_dim: int,
	k_limit: int,
	valid_count: int,
	dst_cursor: int
) -> int:
	var c := dst_cursor
	for i in range(k_limit):
		if i < valid_count:
			var base := src_offset + i * feat_dim
			for d in range(feat_dim):
				_input_buf[c + d] = obs_floats[base + d]
			_input_buf[c + feat_dim] = 1.0
		else:
			for d in range(feat_dim + 1):
				_input_buf[c + d] = 0.0
		c += feat_dim + 1
	return c
