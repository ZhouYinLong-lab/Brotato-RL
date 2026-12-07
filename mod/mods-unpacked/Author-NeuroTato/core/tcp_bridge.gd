extends Reference

const PROTOCOL_VERSION := 1

const OPCODE_RESET := 1
const OPCODE_STEP := 2
const OPCODE_CLOSE := 3
const OPCODE_STATE := 10
const OPCODE_RESET_ERROR := 11
const OPCODE_SHOP_STATE := 12
const OPCODE_SHOP_ACTION := 13

const FLAG_TERMINATED := 1 << 0
const FLAG_TRUNCATED := 1 << 1

var _server: TCP_Server = null
var _peer: StreamPeerTCP = null
var _listen_port: int = 5001


func start(port: int, bind_host: String = "127.0.0.1") -> int:
	_listen_port = port
	_server = TCP_Server.new()
	var err := _server.listen(port, bind_host)
	if err != OK:
		push_error("[NeuroTato] TCP listen failed on %s:%d (err=%d)" % [bind_host, port, err])
		return err
	print("[NeuroTato] TCP lockstep server listening on %s:%d" % [bind_host, port])
	return OK


func stop() -> void:
	if _peer != null:
		_peer.disconnect_from_host()
		_peer = null
	if _server != null:
		_server.stop()
		_server = null


func is_peer_connected() -> bool:
	return _peer != null and _peer.get_status() == StreamPeerTCP.STATUS_CONNECTED


func accept_blocking(timeout_ms: int = 30000) -> bool:
	if is_peer_connected():
		return true
	if _server == null:
		return false

	var deadline := OS.get_ticks_msec() + timeout_ms
	while OS.get_ticks_msec() < deadline:
		if _server.is_connection_available():
			_peer = _server.take_connection()
			_peer.set_no_delay(true)
			print("[NeuroTato] Client connected on port %d" % _listen_port)
			return true
		OS.delay_msec(2)
	return false


func recv_command(timeout_ms: int = 30000) -> Dictionary:
	var payload := _recv_frame(timeout_ms)
	if payload.empty():
		return {"ok": false}

	var buf := StreamPeerBuffer.new()
	buf.big_endian = false
	buf.data_array = payload

	var opcode := buf.get_u8()
	if opcode == OPCODE_RESET:
		if buf.get_available_bytes() < 16:
			return {"ok": false}
		var seed_val := buf.get_32()
		var wave_val := buf.get_32()
		var frame_skip := buf.get_32()
		var char_len := buf.get_u16()
		var weapon_len := buf.get_u16()
		if char_len + weapon_len > buf.get_available_bytes():
			return {"ok": false}
		var character_id := buf.get_utf8_string(char_len) if char_len > 0 else ""
		var weapon_id := buf.get_utf8_string(weapon_len) if weapon_len > 0 else ""
		var zone_len := buf.get_available_bytes()
		var multi_wave := false
		if zone_len >= 2 and payload[payload.size() - 2] == 0:
			if payload[payload.size() - 1] != 1:
				return {"ok": false}
			multi_wave = true
			zone_len -= 2
		var zone := buf.get_utf8_string(zone_len) if zone_len > 0 else "0"
		return {
			"ok": true,
			"opcode": OPCODE_RESET,
			"seed": seed_val,
			"wave": wave_val,
			"frame_skip": frame_skip,
			"character_id": character_id,
			"weapon_id": weapon_id,
			"zone": zone,
			"multi_wave": multi_wave,
		}
	elif opcode == OPCODE_STEP:
		if buf.get_available_bytes() != 13:
			return {"ok": false}
		var action_mode := buf.get_u8()
		var action_id := buf.get_32()
		var move_x := buf.get_float()
		var move_y := buf.get_float()
		return {
			"ok": true,
			"opcode": OPCODE_STEP,
			"action_mode": action_mode,
			"action_id": action_id,
			"move_vec": Vector2(move_x, move_y),
		}
	elif opcode == OPCODE_CLOSE:
		return {"ok": true, "opcode": OPCODE_CLOSE}
	elif opcode == OPCODE_SHOP_ACTION:
		if buf.get_available_bytes() != 3 or buf.get_u8() != PROTOCOL_VERSION:
			return {"ok": false}
		return {"ok": true, "opcode": opcode, "action": buf.get_u8(), "slot": buf.get_u8()}

	push_error("[NeuroTato] Unknown opcode: %d" % opcode)
	return {"ok": false}


func send_reset_error(message: String) -> bool:
	var data := message.to_utf8()
	var buf := StreamPeerBuffer.new()
	buf.put_u32(data.size() + 1)
	buf.put_u8(OPCODE_RESET_ERROR)
	buf.put_data(data)
	return _peer.put_data(buf.data_array) == OK


func send_shop_state(state: Dictionary) -> bool:
	var data := JSON.print(state).to_utf8()
	var buf := StreamPeerBuffer.new()
	buf.put_u32(data.size() + 2)
	buf.put_u8(OPCODE_SHOP_STATE)
	buf.put_u8(PROTOCOL_VERSION)
	buf.put_data(data)
	return _peer.put_data(buf.data_array) == OK


func send_state(
	tick: int,
	terminated: bool,
	truncated: bool,
	counts: Dictionary,
	events: Array,
	obs_floats: Array
) -> bool:
	if not is_peer_connected():
		return false

	var flags := 0
	if terminated:
		flags |= FLAG_TERMINATED
	if truncated:
		flags |= FLAG_TRUNCATED

	var payload_size := 40 + obs_floats.size() * 4
	var buf := StreamPeerBuffer.new()
	buf.big_endian = false
	buf.resize(4 + payload_size)
	buf.seek(0)

	# 4 字节帧长前缀
	buf.put_u32(payload_size)

	# 40 字节 STATE 固定头 (<BBBBI4H6f)
	buf.put_u8(OPCODE_STATE)
	buf.put_u8(PROTOCOL_VERSION)
	buf.put_u8(flags)
	buf.put_u8(0)
	buf.put_u32(tick)
	buf.put_u16(int(counts.get("enemies", 0)))
	buf.put_u16(int(counts.get("projectiles", 0)))
	buf.put_u16(int(counts.get("spawns", 0)))
	buf.put_u16(int(counts.get("pickups", 0)))

	for i in range(6):
		buf.put_float(float(events[i]) if i < events.size() else 0.0)

	# 463 个定长 float32 观测值
	for val in obs_floats:
		buf.put_float(float(val))

	var err := _peer.put_data(buf.data_array)
	if err != OK:
		push_error("[NeuroTato] Failed to send STATE frame (err=%d)" % err)
		return false
	return true


func _recv_frame(timeout_ms: int) -> PoolByteArray:
	var header := _recv_exact(4, timeout_ms)
	if header.size() != 4:
		return PoolByteArray()

	var hbuf := StreamPeerBuffer.new()
	hbuf.big_endian = false
	hbuf.data_array = header
	var payload_len := hbuf.get_u32()
	if payload_len <= 0 or payload_len > 1048576:
		push_error("[NeuroTato] Invalid payload length: %d" % payload_len)
		return PoolByteArray()

	return _recv_exact(payload_len, timeout_ms)


func _recv_exact(n_bytes: int, timeout_ms: int) -> PoolByteArray:
	var out := PoolByteArray()
	if not is_peer_connected():
		return out

	var deadline := OS.get_ticks_msec() + timeout_ms
	while out.size() < n_bytes:
		if not is_peer_connected():
			return PoolByteArray()
		var avail := _peer.get_available_bytes()
		if avail > 0:
			var want := int(min(avail, n_bytes - out.size()))
			var res := _peer.get_data(want)
			if res[0] != OK:
				return PoolByteArray()
			out.append_array(res[1])
		else:
			if OS.get_ticks_msec() >= deadline:
				return PoolByteArray()
			OS.delay_usec(200)
	return out
