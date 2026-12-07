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


func _on_WaveTimer_timeout() -> void:
	if is_instance_valid(_nt_ctrl) and _nt_ctrl.is_rl_mode:
		# 训练模式下直接截断波次，阻止弹出升级面板与商店界面
		_nt_ctrl.notify_wave_ended()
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


func on_gold_picked_up(gold: Node, player_index: int) -> void:
	var rd = get_node_or_null("/root/RunData")
	var gold_before := -1.0
	if is_instance_valid(rd) and "players_data" in rd and player_index >= 0 and player_index < rd.players_data.size():
		gold_before = float(rd.players_data[player_index].gold)
	.on_gold_picked_up(gold, player_index)
	if is_instance_valid(_nt_ctrl) and gold_before >= 0.0:
		var gold_after := float(rd.players_data[player_index].gold)
		var gained := max(0.0, gold_after - gold_before)
		if gained > 0.0:
			_nt_ctrl.record_materials(gained)
