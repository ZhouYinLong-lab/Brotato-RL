extends Node

const MOD_DIR := "Author-NeuroTato"
const CONTROLLER_NAME := "NeuroTatoController"

var _mod_dir_path := ""
var _extensions_dir_path := ""


func _init() -> void:
	_mod_dir_path = ModLoaderMod.get_unpacked_dir().plus_file(MOD_DIR)
	_extensions_dir_path = _mod_dir_path.plus_file("extensions")
	_install_script_extensions()


func _ready() -> void:
	call_deferred("_mount_controller")


func _install_script_extensions() -> void:
	# 挂载战斗主循环扩展（拦截波次结算、死亡与快速重置）
	ModLoaderMod.install_script_extension(_extensions_dir_path.plus_file("main_ext.gd"))
	# 挂载玩家移动输入扩展（根据你解包的版本，若移动输入独立在 player_movement_behavior.gd，
	# 将下面路径及 player_ext.gd 顶部的 extends 路径同步改过去即可）
	ModLoaderMod.install_script_extension(_extensions_dir_path.plus_file("player_ext.gd"))
	print("[NeuroTato] Script extensions installed.")


func _mount_controller() -> void:
	var root := get_tree().get_root()
	if root.has_node(CONTROLLER_NAME):
		return
	var ctrl_script = load(_mod_dir_path.plus_file("core/rl_controller.gd"))
	var ctrl: Node = ctrl_script.new()
	ctrl.name = CONTROLLER_NAME
	root.add_child(ctrl)
	print("[NeuroTato] Controller mounted at /root/%s" % CONTROLLER_NAME)
