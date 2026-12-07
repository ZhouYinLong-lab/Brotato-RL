extends "res://entities/units/player/player.gd"

var _nt_ctrl: Node = null


func _ready() -> void:
	._ready()
	_nt_ctrl = get_node_or_null("/root/NeuroTatoController")


func get_movement() -> Vector2:
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.should_override_input():
		return _nt_ctrl.get_override_move_vector()
	return .get_movement()


func take_damage(
	value: int,
	hitbox = null,
	dodgeable: bool = true,
	armor_applied: bool = true,
	custom_sound = null,
	base_effect_scale: float = 1.0
):
	var res = .take_damage(value, hitbox, dodgeable, armor_applied, custom_sound, base_effect_scale)
	if is_instance_valid(_nt_ctrl):
		var dealt := float(res[1]) if (res is Array and res.size() > 1) else float(value)
		_nt_ctrl.record_damage(dealt)
	return res


func on_healing_effect(value: int, tracking_key: String = "") -> void:
	if is_instance_valid(_nt_ctrl):
		_nt_ctrl.record_heal(float(value))
	.on_healing_effect(value, tracking_key)
