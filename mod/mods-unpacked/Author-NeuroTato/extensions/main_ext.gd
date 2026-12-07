extends "res://main.gd"

var _nt_ctrl: Node = null
var _nt_gold := 0


func _ready() -> void:
	# Godot 3 calls the base _ready() before this one.
	_nt_ctrl = get_node_or_null("/root/NeuroTatoController")
	if is_instance_valid(_nt_ctrl):
		_nt_gold = RunData.players_data[0].gold
		var p := _nt_find_player()
		_nt_ctrl.register_main(self, p)


func _nt_find_player() -> Node2D:
	if "_players" in self and self._players is Array and self._players.size() > 0:
		return self._players[0]
	if "_player" in self and is_instance_valid(self._player):
		return self._player
	var players := get_tree().get_nodes_in_group("player")
	if players.size() > 0:
		return players[0]
	return null


func _on_WaveTimer_timeout() -> void:
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.is_rl_mode:
		_nt_ctrl.notify_wave_ended()
		if not _nt_ctrl.multi_wave:
			return
	._on_WaveTimer_timeout()


func _on_player_died(p_player: Player, _args: Entity.DieArgs) -> void:
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.is_rl_mode:
		# 训练模式下拦截死亡结算画面，直接交由 RLController 等待 RESET
		_nt_ctrl.notify_player_died()
		return
	._on_player_died(p_player, _args)


func _on_enemy_died(enemy: Enemy, args: Entity.DieArgs) -> void:
	if is_instance_valid(_nt_ctrl):
		_nt_ctrl.record_kill(1.0)
	._on_enemy_died(enemy, args)


func on_gold_changed(new_value: int, player_index: int) -> void:
	.on_gold_changed(new_value, player_index)
	# RunData.add_gold emits this after applying the actual award.
	if player_index == 0 and is_instance_valid(_nt_ctrl) and _nt_ctrl.is_rl_mode:
		_nt_ctrl.record_materials(float(new_value - _nt_gold))
		_nt_gold = new_value
