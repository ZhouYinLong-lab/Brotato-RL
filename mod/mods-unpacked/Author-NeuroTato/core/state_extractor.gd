extends Reference

const MAX_ENEMIES := 32
const MAX_PROJECTILES := 32
const MAX_SPAWNS := 16
const MAX_PICKUPS := 16

const PLAYER_DIM := 15
const ENEMY_DIM := 7
const PROJECTILE_DIM := 4
const SPAWN_DIM := 3
const PICKUP_DIM := 3
const TOTAL_OBS_FLOATS := (
	PLAYER_DIM
	+ MAX_ENEMIES * ENEMY_DIM
	+ MAX_PROJECTILES * PROJECTILE_DIM
	+ MAX_SPAWNS * SPAWN_DIM
	+ MAX_PICKUPS * PICKUP_DIM
)

# 与 configs/protocol.json 的 normalization 保持一致
const POS_SCALE := 1200.0
const VEL_SCALE := 500.0
const HP_SCALE := 100.0
const SPEED_SCALE := 500.0
const RADIUS_SCALE := 100.0
const MATERIALS_SCALE := 200.0
const SPAWN_TIME_SCALE := 2.0

var _obs_buf: Array = []


func _init() -> void:
	_obs_buf.resize(TOTAL_OBS_FLOATS)
	_zero_buffer()


func extract(main_node: Node, player_node: Node2D, include_tactics: bool = false) -> Dictionary:
	_zero_buffer()
	var counts := {
		"enemies": 0,
		"projectiles": 0,
		"spawns": 0,
		"pickups": 0,
	}
	if include_tactics:
		counts["hostile_spawns_mask"] = 0
	if not is_instance_valid(main_node) or not is_instance_valid(player_node):
		return {"obs": _obs_buf, "counts": counts}

	var p_pos := player_node.global_position
	var p_vel := _read_velocity(player_node)
	var bounds := _read_zone_bounds(main_node)
	var zone_center := (bounds.position + bounds.end) * 0.5

	var hp := _read_float(player_node, ["current_stats_hp", "hp", "current_hp"], 10.0)
	var max_hp := max(1.0, _read_float(player_node, ["max_hp", "base_max_hp"], hp))
	if "current_stats" in player_node and player_node.current_stats != null:
		hp = float(player_node.current_stats.health)
	if "max_stats" in player_node and player_node.max_stats != null:
		max_hp = max(1.0, float(player_node.max_stats.health))

	var move_speed: float = float(player_node.get_move_speed()) if player_node.has_method("get_move_speed") else _read_float(player_node, ["speed", "current_speed"], 300.0)
	var wave_ratio := _read_wave_time_ratio(main_node)
	var materials := _read_materials()
	var xp_ratio := _read_xp_ratio()

	# 1. Player (15 floats)
	var c := 0
	_obs_buf[c + 0] = clamp((p_pos.x - zone_center.x) / POS_SCALE, -2.0, 2.0)
	_obs_buf[c + 1] = clamp((p_pos.y - zone_center.y) / POS_SCALE, -2.0, 2.0)
	_obs_buf[c + 2] = clamp(p_vel.x / VEL_SCALE, -3.0, 3.0)
	_obs_buf[c + 3] = clamp(p_vel.y / VEL_SCALE, -3.0, 3.0)
	_obs_buf[c + 4] = clamp(hp / max_hp, 0.0, 1.0)
	_obs_buf[c + 5] = clamp(hp / HP_SCALE, 0.0, 10.0)
	_obs_buf[c + 6] = clamp(max_hp / HP_SCALE, 0.0, 10.0)
	_obs_buf[c + 7] = clamp(move_speed / SPEED_SCALE, 0.0, 4.0)
	_obs_buf[c + 8] = clamp(wave_ratio, 0.0, 1.0)
	_obs_buf[c + 9] = clamp((p_pos.x - bounds.position.x) / POS_SCALE, 0.0, 3.0)
	_obs_buf[c + 10] = clamp((bounds.end.x - p_pos.x) / POS_SCALE, 0.0, 3.0)
	_obs_buf[c + 11] = clamp((p_pos.y - bounds.position.y) / POS_SCALE, 0.0, 3.0)
	_obs_buf[c + 12] = clamp((bounds.end.y - p_pos.y) / POS_SCALE, 0.0, 3.0)
	_obs_buf[c + 13] = clamp(materials / MATERIALS_SCALE, 0.0, 20.0)
	_obs_buf[c + 14] = clamp(xp_ratio, 0.0, 1.0)
	c += PLAYER_DIM

	# 2. Enemies (Top 32 * 7 floats)
	var enemies := _collect_top_k(_get_enemies(main_node), p_pos, MAX_ENEMIES)
	counts["enemies"] = enemies.size()
	for i in range(enemies.size()):
		var e: Node2D = enemies[i]
		var rel := e.global_position - p_pos
		var vel := _read_velocity(e)
		var e_hp := _read_enemy_hp_ratio(e)
		var e_rad := _read_collision_radius(e)
		var is_elite := 1.0 if _is_elite_or_boss(e) else 0.0
		var base := c + i * ENEMY_DIM
		_obs_buf[base + 0] = clamp(rel.x / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 1] = clamp(rel.y / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 2] = clamp(vel.x / VEL_SCALE, -4.0, 4.0)
		_obs_buf[base + 3] = clamp(vel.y / VEL_SCALE, -4.0, 4.0)
		_obs_buf[base + 4] = clamp(e_hp, 0.0, 1.0)
		_obs_buf[base + 5] = clamp(e_rad / RADIUS_SCALE, 0.0, 5.0)
		_obs_buf[base + 6] = is_elite
	c += MAX_ENEMIES * ENEMY_DIM

	# 3. Enemy Projectiles (Top 32 * 4 floats)
	var projs := _collect_top_k(_get_enemy_projectiles(main_node), p_pos, MAX_PROJECTILES)
	counts["projectiles"] = projs.size()
	for i in range(projs.size()):
		var pr: Node2D = projs[i]
		var rel := pr.global_position - p_pos
		var vel := _read_velocity(pr)
		var base := c + i * PROJECTILE_DIM
		_obs_buf[base + 0] = clamp(rel.x / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 1] = clamp(rel.y / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 2] = clamp(vel.x / VEL_SCALE, -5.0, 5.0)
		_obs_buf[base + 3] = clamp(vel.y / VEL_SCALE, -5.0, 5.0)
	c += MAX_PROJECTILES * PROJECTILE_DIM

	# 4. Spawn Warnings / 红叉预警 (Top 16 * 3 floats)
	var spawns := _collect_top_k(_get_spawn_warnings(main_node), p_pos, MAX_SPAWNS)
	counts["spawns"] = spawns.size()
	for i in range(spawns.size()):
		var sp: Node2D = spawns[i]
		var rel := sp.global_position - p_pos
		var t_left := _read_spawn_time_left(sp)
		var base := c + i * SPAWN_DIM
		# Local Mod metadata. The TCP bridge serializes only the four group counts.
		if include_tactics and (not sp is EntityBirth or (sp.type == EntityType.ENEMY
				and sp.request != null and sp.request.charmed_by == -1)):
			counts["hostile_spawns_mask"] |= 1 << i
		_obs_buf[base + 0] = clamp(rel.x / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 1] = clamp(rel.y / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 2] = clamp(t_left / SPAWN_TIME_SCALE, 0.0, 2.0)
	c += MAX_SPAWNS * SPAWN_DIM

	# 5. Pickups / 地面材料与回血消耗品 (Top 16 * 3 floats)
	var pickups := _collect_top_k(_get_pickups(main_node), p_pos, MAX_PICKUPS)
	counts["pickups"] = pickups.size()
	for i in range(pickups.size()):
		var pk: Node2D = pickups[i]
		var rel := pk.global_position - p_pos
		var p_type := _read_pickup_type(pk)
		var base := c + i * PICKUP_DIM
		_obs_buf[base + 0] = clamp(rel.x / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 1] = clamp(rel.y / POS_SCALE, -3.0, 3.0)
		_obs_buf[base + 2] = p_type

	return {"obs": _obs_buf, "counts": counts}


func _zero_buffer() -> void:
	for i in range(TOTAL_OBS_FLOATS):
		_obs_buf[i] = 0.0


func _collect_top_k(raw_nodes: Array, origin: Vector2, limit: int) -> Array:
	var scored := []
	for node in raw_nodes:
		if is_instance_valid(node) and node is Node2D and node.visible:
			var d2 := origin.distance_squared_to(node.global_position)
			scored.append([d2, node])
	scored.sort_custom(self, "_cmp_dist_sq")
	var k := int(min(limit, scored.size()))
	var out := []
	out.resize(k)
	for i in range(k):
		out[i] = scored[i][1]
	return out


func _cmp_dist_sq(a: Array, b: Array) -> bool:
	return a[0] < b[0]


# === 原版节点读取适配层（解包后对照 main.gd / entity_spawner.gd 核对以下 4 个函数） ===

func _get_enemies(main_node: Node) -> Array:
	var out := []
	var spawner = main_node.get("_entity_spawner")
	if is_instance_valid(spawner):
		if "enemies" in spawner:
			out += spawner.enemies
		if "bosses" in spawner:
			out += spawner.bosses
	if out.empty():
		out = main_node.get_tree().get_nodes_in_group("enemies")
	return out


func _get_enemy_projectiles(main_node: Node) -> Array:
	var container = main_node.get("_enemy_projectiles")
	if is_instance_valid(container):
		return container.get_children()
	container = main_node.get("_enemy_projectiles_container")
	if is_instance_valid(container):
		return container.get_children()
	var fallback = main_node.get_node_or_null("EnemyProjectiles")
	if is_instance_valid(fallback):
		return fallback.get_children()
	return main_node.get_tree().get_nodes_in_group("enemy_projectiles")


func _get_spawn_warnings(main_node: Node) -> Array:
	var spawner = main_node.get("_entity_spawner")
	if is_instance_valid(spawner):
		var births = spawner.get("_entity_births")
		if births is Array:
			return births
	var container = main_node.get("_births_container")
	if is_instance_valid(container):
		return container.get_children()
	return main_node.get_tree().get_nodes_in_group("entity_births")


func _get_pickups(main_node: Node) -> Array:
	# Main removes pickups from these arrays when they return to the node pool.
	return main_node._active_golds + main_node._consumables


func _read_zone_bounds(main_node: Node) -> Rect2:
	var zs = main_node.get_node_or_null("/root/ZoneService")
	if is_instance_valid(zs) and "current_zone_min_position" in zs and "current_zone_max_position" in zs:
		var mn: Vector2 = zs.current_zone_min_position
		var mx: Vector2 = zs.current_zone_max_position
		return Rect2(mn, mx - mn)
	return Rect2(Vector2(-1000.0, -700.0), Vector2(2000.0, 1400.0))


func _read_wave_time_ratio(main_node: Node) -> float:
	var timer = main_node.get("_wave_timer")
	if is_instance_valid(timer) and timer is Timer and timer.wait_time > 0.0:
		return timer.time_left / timer.wait_time
	return 0.0


func _read_materials() -> float:
	var tree := Engine.get_main_loop() as SceneTree
	if tree == null:
		return 0.0
	var rd = tree.get_root().get_node_or_null("RunData")
	if is_instance_valid(rd):
		if "gold" in rd:
			return float(rd.gold)
		if "players_data" in rd and rd.players_data.size() > 0 and "gold" in rd.players_data[0]:
			return float(rd.players_data[0].gold)
	return 0.0


func _read_xp_ratio() -> float:
	var tree := Engine.get_main_loop() as SceneTree
	if tree == null:
		return 0.0
	var rd = tree.get_root().get_node_or_null("RunData")
	if is_instance_valid(rd) and rd.has_method("get_next_level_xp_needed"):
		var cur_xp := 0.0
		if "players_data" in rd and rd.players_data.size() > 0 and "current_xp" in rd.players_data[0]:
			cur_xp = float(rd.players_data[0].current_xp)
		var need := max(1.0, float(rd.get_next_level_xp_needed(0)))
		return cur_xp / need
	elif is_instance_valid(rd) and rd.has_method("get_next_level_xp"):
		var cur_xp := 0.0
		if "current_xp" in rd:
			cur_xp = float(rd.current_xp)
		elif "players_data" in rd and rd.players_data.size() > 0 and "current_xp" in rd.players_data[0]:
			cur_xp = float(rd.players_data[0].current_xp)
		var cur_lvl := int(rd.get("current_level")) if "current_level" in rd else 0
		var need := max(1.0, float(rd.get_next_level_xp(cur_lvl)))
		return cur_xp / need
	return 0.0


func _read_velocity(node: Node2D) -> Vector2:
	if node is Unit and node.mode == RigidBody2D.MODE_KINEMATIC:
		return node._integrate_forces_velocity
	for prop in ["velocity", "_velocity", "linear_velocity"]:
		if prop in node:
			var v = node.get(prop)
			if v is Vector2:
				return v
	return Vector2.ZERO


func _read_enemy_hp_ratio(enemy: Node2D) -> float:
	if "current_stats" in enemy and enemy.current_stats != null:
		var h := float(enemy.current_stats.health)
		var mh := max(1.0, float(enemy.max_stats.health)) if "max_stats" in enemy else max(1.0, h)
		return h / mh
	var hp := _read_float(enemy, ["hp", "current_hp"], 1.0)
	var mhp := max(1.0, _read_float(enemy, ["max_hp"], hp))
	return hp / mhp


func _read_collision_radius(node: Node2D) -> float:
	var col = node.get_node_or_null("CollisionShape2D")
	if is_instance_valid(col) and col.shape != null:
		if col.shape is CircleShape2D:
			return col.shape.radius
		if col.shape is RectangleShape2D:
			return col.shape.extents.length()
	return 24.0


func _is_elite_or_boss(enemy: Node2D) -> bool:
	if "is_boss" in enemy and bool(enemy.is_boss):
		return true
	if "stats" in enemy and enemy.stats != null and "is_boss" in enemy.stats and bool(enemy.stats.is_boss):
		return true
	return enemy.is_in_group("bosses") or enemy.is_in_group("elites")


func _read_spawn_time_left(sp: Node2D) -> float:
	if sp is EntityBirth:
		return sp._current_time_before_spawn / 60.0
	var timer = sp.get_node_or_null("Timer")
	if is_instance_valid(timer) and timer is Timer:
		return timer.time_left
	return _read_float(sp, ["time_left", "spawn_delay"], 1.0)


func _read_pickup_type(pk: Node2D) -> float:
	# Both item boxes and fruit use Consumable nodes with pooled instance names.
	if pk is Consumable and pk.consumable_data != null:
		if pk.consumable_data.to_be_processed_at_end_of_wave:
			return 1.0
		if pk.has_healing_effect():
			return 0.5
	return 0.0


func _read_float(obj: Object, props: Array, default_val: float) -> float:
	for p in props:
		if p in obj:
			var v = obj.get(p)
			if v is float or v is int:
				return float(v)
	return default_val
