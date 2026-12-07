extends "res://entities/units/movement_behaviors/player_movement_behavior.gd"

var _nt_ctrl: Node = null


func _ready() -> void:
	_nt_ctrl = get_node_or_null("/root/NeuroTatoController")


func get_movement() -> Vector2:
	if not is_instance_valid(_nt_ctrl):
		_nt_ctrl = get_node_or_null("/root/NeuroTatoController")
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.should_override_input():
		return _nt_ctrl.get_override_move_vector()
	return .get_movement()
