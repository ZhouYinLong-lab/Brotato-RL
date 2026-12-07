extends Reference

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

# 每层元素格式: {in_dim, out_dim, act, weights(Array), biases(Array), out_buf(Array)}
var _layers := []
var _input_buf := []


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

		var out_buf := []
		out_buf.resize(out_dim)

		_layers.append({
			"in_dim": in_dim,
			"out_dim": out_dim,
			"act": act,
			"weights": weights,
			"biases": biases,
			"out_buf": out_buf,
		})

	_ready_flag = true
	print("[NeuroTato] Loaded policy weights (%d layers, input=%d) from %s" % [num_layers, _input_dim, path])
	return true


func predict_direction(obs_floats: Array, counts: Dictionary) -> Vector2:
	if not _ready_flag:
		return Vector2.ZERO

	_pack_input(obs_floats, counts)

	var cur: Array = _input_buf
	for layer in _layers:
		var in_dim: int = layer["in_dim"]
		var out_dim: int = layer["out_dim"]
		var act: int = layer["act"]
		var w: Array = layer["weights"]
		var b: Array = layer["biases"]
		var out: Array = layer["out_buf"]

		var row_offset := 0
		for o in range(out_dim):
			var acc: float = b[o]
			for j in range(in_dim):
				acc += w[row_offset + j] * cur[j]
			if act == ACT_RELU:
				out[o] = acc if acc > 0.0 else 0.0
			elif act == ACT_TANH:
				out[o] = tanh(acc)
			else:
				out[o] = acc
			row_offset += in_dim
		cur = out

	if _action_mode == MODE_DISCRETE:
		var best_idx := 0
		var best_val: float = cur[0]
		for i in range(1, cur.size()):
			if cur[i] > best_val:
				best_val = cur[i]
				best_idx = i
		if best_idx >= 0 and best_idx < DISCRETE_DIRECTIONS.size():
			return DISCRETE_DIRECTIONS[best_idx]
		return Vector2.ZERO

	var vx: float = clamp(float(cur[0]), -1.0, 1.0)
	var vy: float = clamp(float(cur[1]), -1.0, 1.0)
	var v := Vector2(vx, vy)
	if v.length_squared() > 1.0:
		v = v.normalized()
	return v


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
