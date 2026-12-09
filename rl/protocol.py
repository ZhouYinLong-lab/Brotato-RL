from __future__ import annotations

import json
import math
import socket
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PROTOCOL_PATH = Path(__file__).resolve().parent.parent / "configs" / "protocol.json"

# 4 字节小端无符号整型作为帧长度前缀（防 TCP 粘包/拆包）
FRAME_LEN_STRUCT = struct.Struct("<I")

# Client -> Server
# RESET: opcode(u8), seed(i32), wave(i32), frame_skip(i32), char_len(u16),
# weapon_len(u16), UTF-8 character, UTF-8 weapon, optional UTF-8 zone.
# Full-run clients append a NUL separator and flags(u8) after the zone.
RESET_HEADER_STRUCT = struct.Struct("<BiiiHH")
RESET_MULTI_WAVE = b"\x00\x01"
# STEP: opcode(u8), action_mode(u8), action_id(i32), move_x(f32), move_y(f32)
STEP_STRUCT = struct.Struct("<BBiff")
# CLOSE: opcode(u8)
CLOSE_STRUCT = struct.Struct("<B")
# SHOP_ACTION: opcode(u8), version(u8), action(u8), slot(u8)
SHOP_ACTION_STRUCT = struct.Struct("<BBBB")
# SHOP_STATE: opcode(u8), version(u8), UTF-8 JSON snapshot

# Server -> Client
# STATE Header (40 bytes):
#   opcode(u8), version(u8), flags(u8), reserved(u8),
#   tick(u32),
#   n_enemies(u16), n_projectiles(u16), n_spawns(u16), n_pickups(u16),
#   6 * step_events(f32)
STATE_HEADER_STRUCT = struct.Struct("<BBBBI4H6f")

FLAG_TERMINATED = 1 << 0
FLAG_TRUNCATED = 1 << 1

_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Godot 2D 坐标系：+x 向右，+y 向下
# 0: 静止, 1: 上, 2: 右上, 3: 右, 4: 右下, 5: 下, 6: 左下, 7: 左, 8: 左上
DISCRETE_DIRECTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.0, -1.0),
    (_INV_SQRT2, -_INV_SQRT2),
    (1.0, 0.0),
    (_INV_SQRT2, _INV_SQRT2),
    (0.0, 1.0),
    (-_INV_SQRT2, _INV_SQRT2),
    (-1.0, 0.0),
    (-_INV_SQRT2, -_INV_SQRT2),
)


@dataclass(frozen=True)
class ProtocolSpec:
    version: int
    default_host: str
    default_port: int
    default_frame_skip: int
    opcode_reset: int
    opcode_step: int
    opcode_close: int
    opcode_state: int
    action_mode_discrete: int
    action_mode_continuous: int
    num_discrete_actions: int
    max_enemies: int
    max_projectiles: int
    max_spawns: int
    max_pickups: int
    player_dim: int
    enemy_dim: int
    projectile_dim: int
    spawn_dim: int
    pickup_dim: int
    step_events_dim: int
    normalization: dict[str, float]
    opcode_reset_error: int = 11
    opcode_shop_state: int = 12
    opcode_shop_action: int = 13

    @property
    def total_obs_floats(self) -> int:
        return (
            self.player_dim
            + self.max_enemies * self.enemy_dim
            + self.max_projectiles * self.projectile_dim
            + self.max_spawns * self.spawn_dim
            + self.max_pickups * self.pickup_dim
        )

    @property
    def expected_state_bytes(self) -> int:
        return STATE_HEADER_STRUCT.size + self.total_obs_floats * 4

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PROTOCOL_PATH) -> ProtocolSpec:
        raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            version=int(raw["protocol_version"]),
            default_host=str(raw["default_host"]),
            default_port=int(raw["default_port"]),
            default_frame_skip=int(raw["default_frame_skip"]),
            opcode_reset=int(raw["opcodes"]["RESET"]),
            opcode_step=int(raw["opcodes"]["STEP"]),
            opcode_close=int(raw["opcodes"]["CLOSE"]),
            opcode_state=int(raw["opcodes"]["STATE"]),
            action_mode_discrete=int(raw["action"]["mode_discrete"]),
            action_mode_continuous=int(raw["action"]["mode_continuous"]),
            num_discrete_actions=int(raw["action"]["num_discrete_actions"]),
            max_enemies=int(raw["limits"]["max_enemies"]),
            max_projectiles=int(raw["limits"]["max_projectiles"]),
            max_spawns=int(raw["limits"]["max_spawns"]),
            max_pickups=int(raw["limits"]["max_pickups"]),
            player_dim=int(raw["dims"]["player"]),
            enemy_dim=int(raw["dims"]["enemy"]),
            projectile_dim=int(raw["dims"]["projectile"]),
            spawn_dim=int(raw["dims"]["spawn"]),
            pickup_dim=int(raw["dims"]["pickup"]),
            step_events_dim=int(raw["dims"]["step_events"]),
            normalization={k: float(v) for k, v in raw["normalization"].items()},
            opcode_reset_error=int(raw["opcodes"].get("RESET_ERROR", 11)),
            opcode_shop_state=int(raw["opcodes"].get("SHOP_STATE", 12)),
            opcode_shop_action=int(raw["opcodes"].get("SHOP_ACTION", 13)),
        )


@dataclass(frozen=True)
class StepEvents:
    damage_taken: float
    healed: float
    materials_gained: float
    xp_gained: float
    enemies_killed: float
    wave_cleared: float


@dataclass(frozen=True)
class StatePacket:
    tick: int
    terminated: bool
    truncated: bool
    events: StepEvents
    counts: dict[str, int]
    obs: dict[str, np.ndarray]


class ShopPhase(IntEnum):
    UPGRADE = 0
    CRATE = 1
    SHOP = 2


class ShopActionKind(IntEnum):
    BUY = 0
    REROLL = 1
    LOCK = 2
    NEXT_WAVE = 3
    CHOOSE_UPGRADE = 4
    TAKE = 5
    RECYCLE = 6
    COMBINE = 7
    REPLACE_WEAPON = 8  # The slot identifies the shop offer, paired with an owned weapon by the game.


@dataclass(frozen=True)
class ShopAction:
    kind: ShopActionKind
    slot: int = 0


@dataclass(frozen=True)
class ShopOffer:
    slot: int
    item_id: str
    kind: str
    tier: int
    price: int
    locked: bool
    family: str
    sets: tuple[str, ...]
    effects: dict[str, float]
    scaling: dict[str, float]
    dps: float
    mergeable: bool
    ranged: bool | None = None
    hit_rate: float = 0.0
    replacement_gain: float = 0.0
    replacement_cost: int = 0

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> ShopOffer:
        return cls(
            slot=int(raw["slot"]),
            item_id=raw["id"],
            kind=raw["kind"],
            tier=int(raw["tier"]),
            price=int(raw.get("price", 0)),
            locked=raw.get("locked", False),
            family=raw.get("family", ""),
            sets=tuple(raw.get("sets", [])),
            effects=raw.get("effects", {}),
            scaling=raw.get("scaling", {}),
            dps=float(raw.get("dps", 0)),
            mergeable=raw.get("mergeable", False),
            ranged=raw.get("ranged"),
            hit_rate=float(raw.get("hit_rate", 0)),
            replacement_gain=float(raw.get("replacement_gain", 0)),
            replacement_cost=int(raw.get("replacement_cost", 0)),
        )


@dataclass(frozen=True)
class ShopState:
    phase: ShopPhase
    wave: int
    next_wave: int
    materials: int
    currency: int
    hp_currency: bool
    reroll_cost: int
    rerolls: int
    free_weapon_slots: int
    stats: dict[str, float]
    offers: tuple[ShopOffer, ...]
    weapons: tuple[ShopOffer, ...]
    item_count: int
    actions: tuple[ShopAction, ...]
    stat_gains: dict[str, float] = field(default_factory=dict)
    stat_caps: dict[str, float] = field(default_factory=dict)
    structures: int = 0


def _frame(payload: bytes) -> bytes:
    return FRAME_LEN_STRUCT.pack(len(payload)) + payload


def encode_reset(
    spec: ProtocolSpec,
    *,
    seed: int = 0,
    wave: int = 1,
    frame_skip: int | None = None,
    character_id: str = "character_well_rounded",
    weapon_id: str = "weapon_smg_1",
    zone: int | str = 0,
    multi_wave: bool = False,
) -> bytes:
    skip = spec.default_frame_skip if frame_skip is None else int(frame_skip)
    char_bytes = character_id.encode("utf-8")
    weapon_bytes = weapon_id.encode("utf-8")
    header = RESET_HEADER_STRUCT.pack(
        spec.opcode_reset,
        int(seed),
        int(wave),
        skip,
        len(char_bytes),
        len(weapon_bytes),
    )
    zone_name = str(zone)
    zone_bytes = zone_name.encode("utf-8") if zone_name != "0" else b""
    if "\x00" in zone_name:
        raise ValueError("Zone cannot contain NUL")
    options = RESET_MULTI_WAVE if multi_wave else b""
    return _frame(header + char_bytes + weapon_bytes + zone_bytes + options)


def encode_shop_action(spec: ProtocolSpec, action: ShopAction) -> bytes:
    return _frame(SHOP_ACTION_STRUCT.pack(spec.opcode_shop_action, spec.version, action.kind, action.slot))


def decode_shop_state(payload: bytes, spec: ProtocolSpec) -> ShopState:
    if payload[:2] != bytes((spec.opcode_shop_state, spec.version)):
        raise ValueError("Expected a SHOP_STATE packet with the configured protocol version")
    raw = json.loads(payload[2:].decode("utf-8"))
    return ShopState(
        phase=ShopPhase(raw["phase"]),
        wave=int(raw["wave"]),
        next_wave=int(raw["next_wave"]),
        materials=int(raw["materials"]),
        currency=int(raw["currency"]),
        hp_currency=raw["hp_currency"],
        reroll_cost=int(raw["reroll_cost"]),
        rerolls=int(raw["rerolls"]),
        free_weapon_slots=int(raw["free_weapon_slots"]),
        stats=raw["stats"],
        offers=tuple(ShopOffer.from_wire(offer) for offer in raw["offers"]),
        weapons=tuple(ShopOffer.from_wire(weapon) for weapon in raw["weapons"]),
        item_count=int(raw["item_count"]),
        actions=tuple(ShopAction(ShopActionKind(kind), int(slot)) for kind, slot in raw["actions"]),
        stat_gains=raw.get("stat_gains", {}),
        stat_caps=raw.get("stat_caps", {}),
        structures=int(raw.get("structures", 0)),
    )


def encode_step_discrete(spec: ProtocolSpec, action_id: int) -> bytes:
    aid = int(action_id)
    if not (0 <= aid < spec.num_discrete_actions):
        raise ValueError(f"Discrete action_id {aid} out of range [0, {spec.num_discrete_actions})")
    mx, my = DISCRETE_DIRECTIONS[aid]
    payload = STEP_STRUCT.pack(spec.opcode_step, spec.action_mode_discrete, aid, mx, my)
    return _frame(payload)


def encode_step_continuous(spec: ProtocolSpec, move_x: float, move_y: float) -> bytes:
    mx, my = float(move_x), float(move_y)
    norm = math.hypot(mx, my)
    if norm > 1.0:
        mx /= norm
        my /= norm
    payload = STEP_STRUCT.pack(spec.opcode_step, spec.action_mode_continuous, -1, mx, my)
    return _frame(payload)


def encode_close(spec: ProtocolSpec) -> bytes:
    return _frame(CLOSE_STRUCT.pack(spec.opcode_close))


def _make_mask(valid_count: int, max_len: int) -> np.ndarray:
    clamped = max(0, min(int(valid_count), max_len))
    mask = np.zeros(max_len, dtype=np.float32)
    if clamped > 0:
        mask[:clamped] = 1.0
    return mask


def decode_state(payload: bytes, spec: ProtocolSpec) -> StatePacket:
    if payload and payload[0] == spec.opcode_reset_error:
        raise ValueError(f"Godot rejected RESET: {payload[1:].decode('utf-8')}")
    if len(payload) != spec.expected_state_bytes:
        raise ValueError(
            f"State payload size mismatch: got {len(payload)} bytes, "
            f"expected {spec.expected_state_bytes} bytes"
        )

    unpacked = STATE_HEADER_STRUCT.unpack_from(payload, 0)
    opcode, version, flags, _reserved, tick = unpacked[:5]
    n_enemies, n_projectiles, n_spawns, n_pickups = unpacked[5:9]
    ev = unpacked[9:15]

    if opcode != spec.opcode_state:
        raise ValueError(f"Unexpected opcode {opcode}, expected STATE ({spec.opcode_state})")
    if version != spec.version:
        raise ValueError(f"Protocol version mismatch: got {version}, expected {spec.version}")

    # 拷贝为独立可写 ndarray，避免引用底层 bytes 缓冲
    floats = np.frombuffer(payload, dtype="<f4", offset=STATE_HEADER_STRUCT.size).copy()

    cursor = 0

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal cursor
        size = int(np.prod(shape))
        arr = floats[cursor : cursor + size].reshape(shape)
        cursor += size
        return arr

    player = take((spec.player_dim,))
    enemies = take((spec.max_enemies, spec.enemy_dim))
    projectiles = take((spec.max_projectiles, spec.projectile_dim))
    spawns = take((spec.max_spawns, spec.spawn_dim))
    pickups = take((spec.max_pickups, spec.pickup_dim))

    obs = {
        "player": player,
        "enemies": enemies,
        "enemies_mask": _make_mask(n_enemies, spec.max_enemies),
        "projectiles": projectiles,
        "projectiles_mask": _make_mask(n_projectiles, spec.max_projectiles),
        "spawns": spawns,
        "spawns_mask": _make_mask(n_spawns, spec.max_spawns),
        "pickups": pickups,
        "pickups_mask": _make_mask(n_pickups, spec.max_pickups),
    }

    return StatePacket(
        tick=int(tick),
        terminated=bool(flags & FLAG_TERMINATED),
        truncated=bool(flags & FLAG_TRUNCATED),
        events=StepEvents(*map(float, ev)),
        counts={
            "enemies": int(n_enemies),
            "projectiles": int(n_projectiles),
            "spawns": int(n_spawns),
            "pickups": int(n_pickups),
        },
        obs=obs,
    )


def recv_exact(sock: socket.socket, n_bytes: int) -> bytes:
    buf = bytearray(n_bytes)
    view = memoryview(buf)
    received = 0
    while received < n_bytes:
        chunk_len = sock.recv_into(view[received:], n_bytes - received)
        if chunk_len == 0:
            raise ConnectionError("Peer closed socket before sending expected bytes")
        received += chunk_len
    return bytes(buf)


def recv_frame(sock: socket.socket) -> bytes:
    header = recv_exact(sock, FRAME_LEN_STRUCT.size)
    (payload_len,) = FRAME_LEN_STRUCT.unpack(header)
    if payload_len == 0 or payload_len > 1024 * 1024:
        raise ValueError(f"Invalid frame payload length: {payload_len}")
    return recv_exact(sock, payload_len)


def send_frame(sock: socket.socket, framed_bytes: bytes) -> None:
    sock.sendall(framed_bytes)


if __name__ == "__main__":
    # 本地自检：验证配置加载、封包与解包字节对齐
    spec = ProtocolSpec.load()
    dummy_header = STATE_HEADER_STRUCT.pack(
        spec.opcode_state,
        spec.version,
        FLAG_TRUNCATED,
        0,
        180,
        3,
        2,
        1,
        4,
        0.0,
        5.0,
        12.0,
        20.0,
        2.0,
        0.0,
    )
    dummy_obs = np.zeros(spec.total_obs_floats, dtype="<f4").tobytes()
    pkt = decode_state(dummy_header + dummy_obs, spec)
    default_reset = encode_reset(spec)
    default_payload = default_reset[FRAME_LEN_STRUCT.size:]
    dlc_reset = encode_reset(spec, zone="abyssal_terrors")
    assert dlc_reset == _frame(default_payload + b"abyssal_terrors")
    assert encode_reset(spec, multi_wave=True) == _frame(default_payload + RESET_MULTI_WAVE)
    assert encode_reset(spec, zone="abyssal_terrors", multi_wave=True) == _frame(
        dlc_reset[FRAME_LEN_STRUCT.size:] + RESET_MULTI_WAVE
    )
    shop_action = ShopAction(ShopActionKind.BUY, 3)
    assert encode_shop_action(spec, shop_action) == _frame(bytes((13, spec.version, 0, 3)))
    replacement = ShopAction(ShopActionKind.REPLACE_WEAPON, 2)
    assert encode_shop_action(spec, replacement) == _frame(bytes((13, spec.version, 8, 2)))
    print(f"[OK] Protocol v{spec.version} | State packet size: {spec.expected_state_bytes} bytes")
    print(f"[OK] Tick={pkt.tick}, truncated={pkt.truncated}, enemy_mask_sum={pkt.obs['enemies_mask'].sum():.0f}")
    print(f"[OK] Reset frame={len(default_reset)}B, DLC reset={len(dlc_reset)}B, Step frame={len(encode_step_discrete(spec, 3))}B")
    print("[OK] Full-run RESET and SHOP_ACTION framing")
