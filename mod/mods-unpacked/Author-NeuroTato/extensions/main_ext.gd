extends "res://main.gd"

var _nt_ctrl: Node = null


func _ready() -> void:
	._ready()
	_nt_ctrl = get_node_or_null("/root/NeuroTatoController")
	if is_instance_valid(_nt_ctrl):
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


func _on_wave_timer_timeout() -> void:
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.is_rl_mode:
		# 训练模式下直接截断波次，阻止弹出升级面板与商店界面
		_nt_ctrl.notify_wave_ended()
		return
	._on_wave_timer_timeout()


func _on_player_died(player_index_or_node = null) -> void:
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.is_rl_mode:
		# 训练模式下拦截死亡结算画面，直接交由 RLController 等待 RESET
		_nt_ctrl.notify_player_died()
		return
	if player_index_or_node != null:
		._on_player_died(player_index_or_node)
	else:
		._on_player_died()


func _on_enemy_died(enemy, args = null) -> void:
	if is_instance_valid(_nt_ctrl):
		_nt_ctrl.record_kill(1.0)
	if args != null:
		._on_enemy_died(enemy, args)
	else:
		._on_enemy_died(enemy)


func _on_gold_picked_up(gold) -> void:
	if is_instance_valid(_nt_ctrl):
		var val := float(gold.value) if is_instance_valid(gold) and "value" in gold else 1.0
		_nt_ctrl.record_materials(val)
	._on_gold_picked_up(gold)
