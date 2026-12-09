extends Reference

const State = preload("res://mods-unpacked/Author-NeuroTato/core/state_extractor.gd")

const ENEMIES := State.PLAYER_DIM
const PROJECTILES := ENEMIES + State.MAX_ENEMIES * State.ENEMY_DIM
const SPAWNS := PROJECTILES + State.MAX_PROJECTILES * State.PROJECTILE_DIM
const PICKUPS := SPAWNS + State.MAX_SPAWNS * State.SPAWN_DIM

const ENEMY_LOOKAHEAD := 0.38
const PROJECTILE_LOOKAHEAD := 0.34
const SPAWN_LOOKAHEAD := 0.62
const WALL_MARGIN := 46.0
const DAMAGE_PENALTY := 7.0
const PLAYER_RADIUS := 25.0
const PROJECTILE_RADIUS := 17.0
const SPAWN_RADIUS := 72.0

var _velocities := []
var _risk := []
var _scores := []
var _pickup_bonuses := []


func select_direction(logits: Array, directions: Array, obs: Array, counts: Dictionary) -> Vector2:
	var speed: float = obs[7] * State.SPEED_SCALE
	var left: float = obs[9] * State.POS_SCALE
	var right: float = obs[10] * State.POS_SCALE
	var top: float = obs[11] * State.POS_SCALE
	var bottom: float = obs[12] * State.POS_SCALE
	_velocities.resize(directions.size())
	_risk.resize(directions.size())
	_scores.resize(directions.size())
	_pickup_bonuses.resize(directions.size())
	for i in range(directions.size()):
		var velocity: Vector2 = directions[i] * speed
		var x_room: float = left if velocity.x < 0.0 else right
		var y_room: float = top if velocity.y < 0.0 else bottom
		# Treat a direction along a wall as a slide with reduced outward movement.
		_velocities[i] = Vector2(
			sign(velocity.x) * min(abs(velocity.x), max(0.0, x_room - 22.0) / ENEMY_LOOKAHEAD),
			sign(velocity.y) * min(abs(velocity.y), max(0.0, y_room - 22.0) / ENEMY_LOOKAHEAD)
		)
		var wall_x: float = abs(directions[i].x) * clamp(1.0 - x_room / WALL_MARGIN, 0.0, 1.0)
		var wall_y: float = abs(directions[i].y) * clamp(1.0 - y_room / WALL_MARGIN, 0.0, 1.0)
		_scores[i] = logits[i] - 1.2 * (wall_x + wall_y)
		_risk[i] = 0.0
		_pickup_bonuses[i] = 0.0

	for i in range(counts["enemies"]):
		var base := ENEMIES + i * State.ENEMY_DIM
		var position := _position(obs, base)
		var velocity := _velocity(obs, base)
		var radius: float = PLAYER_RADIUS + obs[base + 5] * State.RADIUS_SCALE
		_score_collision(position, velocity, speed, radius, ENEMY_LOOKAHEAD, 1.0)

	for i in range(counts["projectiles"]):
		var base := PROJECTILES + i * State.PROJECTILE_DIM
		_score_collision(_position(obs, base), _velocity(obs, base), speed,
			PLAYER_RADIUS + PROJECTILE_RADIUS, PROJECTILE_LOOKAHEAD, 1.2)

	var hostile_spawns: int = counts.get("hostile_spawns_mask", -1)
	for i in range(counts["spawns"]):
		if (hostile_spawns & (1 << i)) == 0:
			continue
		var base := SPAWNS + i * State.SPAWN_DIM
		var time_left: float = obs[base + 2] * State.SPAWN_TIME_SCALE
		if time_left > SPAWN_LOOKAHEAD:
			continue
		var position := _position(obs, base)
		var reach: float = speed * time_left + SPAWN_RADIUS
		if position.length_squared() > reach * reach:
			continue
		for action in range(directions.size()):
			var distance_sq: float = position.distance_squared_to(_velocities[action] * time_left)
			var risk: float = clamp(1.0 - distance_sq / (SPAWN_RADIUS * SPAWN_RADIUS), 0.0, 1.0)
			_risk[action] = max(_risk[action], 0.8 * risk)

	_score_pickups(obs, counts["pickups"])
	var best := 0
	var best_score := -INF
	for i in range(directions.size()):
		var score: float = _scores[i] - DAMAGE_PENALTY * _risk[i] + _pickup_bonuses[i]
		if score > best_score:
			best = i
			best_score = score
	return directions[best]


func _score_collision(position: Vector2, velocity: Vector2, speed: float, radius: float, horizon: float, weight: float) -> void:
	var distance_sq := position.length_squared()
	var reach := radius + 16.0 + (speed + velocity.length()) * horizon
	if distance_sq > reach * reach:
		return
	var radius_sq := radius * radius
	var buffer_sq := (radius + 16.0) * (radius + 16.0)
	var closing_speed := -position.dot(velocity) / max(sqrt(distance_sq), 1.0)
	var clearance_sq := (radius + 44.0) * (radius + 44.0) if closing_speed > 310.0 else buffer_sq
	for i in range(_velocities.size()):
		var relative: Vector2 = velocity - _velocities[i]
		var approach := -position.dot(relative)
		var relative_speed_sq := relative.length_squared()
		var time := 0.0
		if approach > 0.0 and relative_speed_sq > 1.0:
			time = min(horizon, approach / relative_speed_sq)
		elif distance_sq < radius_sq:
			# Already overlapping. Compare how quickly each direction separates.
			time = min(horizon, 0.12)
		var separation_sq := (position + relative * time).length_squared()
		var risk: float = clamp((buffer_sq - separation_sq) / buffer_sq, 0.0, 1.0)
		var urgency: float = 1.0 - 0.45 * time / horizon
		_risk[i] = max(_risk[i], weight * urgency * risk)
		# Give fast-closing threats extra room when multiple actions look safe.
		_scores[i] -= 0.25 * clamp(1.0 - separation_sq / clearance_sq, 0.0, 1.0)


func _score_pickups(obs: Array, pickup_count: int) -> void:
	for i in range(min(pickup_count, 4)):
		var base := PICKUPS + i * State.PICKUP_DIM
		var position := _position(obs, base)
		var distance := position.length()
		if distance > 200.0:
			break
		var value := 0.28 if obs[base + 2] == 0.5 and obs[4] < 0.8 else 0.16
		var scale: float = value / max(distance, 40.0)
		for action in range(_velocities.size()):
			if _risk[action] < 0.05:
				var progress: float = distance - (position - _velocities[action] * 0.2).length()
				_pickup_bonuses[action] = max(_pickup_bonuses[action], scale * progress)


func _position(obs: Array, base: int) -> Vector2:
	return Vector2(obs[base], obs[base + 1]) * State.POS_SCALE


func _velocity(obs: Array, base: int) -> Vector2:
	return Vector2(obs[base + 2], obs[base + 3]) * State.VEL_SCALE
