extends "res://entities/units/player/player.gd"

var _nt_ctrl: Node = null


func _ready() -> void:
	._ready()
	_nt_ctrl = get_node_or_null("/root/NeuroTatoController")


func take_damage(value: int, args: TakeDamageArgs) -> Array:
	var res: Array = .take_damage(value, args)
	if is_instance_valid(_nt_ctrl) and res.size() > 1:
		_nt_ctrl.record_damage(float(res[1]))
	return res


func on_healing_effect(value: int, tracking_key: int = Keys.empty_hash, from_torture: bool = false) -> int:
	var healed: int = .on_healing_effect(value, tracking_key, from_torture)
	if is_instance_valid(_nt_ctrl) and healed > 0:
		_nt_ctrl.record_heal(float(healed))
	return healed
