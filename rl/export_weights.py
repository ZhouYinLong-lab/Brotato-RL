from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from rl.models.student_mlp import ACT_RELU, ACT_TANH, StudentConfig, StudentMLP
from rl.protocol import ProtocolSpec

MAGIC = b"NTAT"
FORMAT_VERSION = 1

# 与 configs/protocol.json 及 state_extractor.gd 保持固定顺序
NORM_KEYS = (
    "pos_scale",
    "vel_scale",
    "hp_scale",
    "speed_scale",
    "radius_scale",
    "materials_scale",
    "spawn_time_scale",
)

HEADER_STRUCT = struct.Struct("<4s7I7fI")
LAYER_HEADER_STRUCT = struct.Struct("<3I")


def export_student_to_bin(
    student: StudentMLP,
    spec: ProtocolSpec,
    output_path: Path,
) -> None:
    student.eval()
    cfg = student.cfg
    action_mode_code = (
        spec.action_mode_discrete
        if cfg.action_mode == "discrete"
        else spec.action_mode_continuous
    )
    norm_vals = [float(spec.normalization[k]) for k in NORM_KEYS]
    layer_specs = student.export_layer_specs()

    chunks: list[bytes] = [
        HEADER_STRUCT.pack(
            MAGIC,
            FORMAT_VERSION,
            spec.version,
            action_mode_code,
            cfg.k_enemies,
            cfg.k_projectiles,
            cfg.k_spawns,
            cfg.k_pickups,
            *norm_vals,
            len(layer_specs),
        )
    ]

    for linear, act_code in layer_specs:
        w = linear.weight.detach().cpu().to(torch.float32).numpy()  # (out_dim, in_dim)
        b = linear.bias.detach().cpu().to(torch.float32).numpy()    # (out_dim,)
        out_dim, in_dim = w.shape
        chunks.append(LAYER_HEADER_STRUCT.pack(in_dim, out_dim, act_code))
        chunks.append(np.ascontiguousarray(w, dtype="<f4").tobytes())
        chunks.append(np.ascontiguousarray(b, dtype="<f4").tobytes())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(chunks)
    output_path.write_bytes(raw)
    print(f"[Export] Wrote {len(raw):,} bytes ({len(raw) / 1024.0:.1f} KB) -> {output_path}")


def verify_bin_against_pytorch(
    bin_path: Path,
    student: StudentMLP,
) -> float:
    raw = bin_path.read_bytes()
    offset = 0
    header = HEADER_STRUCT.unpack_from(raw, offset)
    offset += HEADER_STRUCT.size

    magic = header[0]
    assert magic == MAGIC, f"Invalid magic: {magic!r}"
    num_layers = header[-1]

    layers = []
    for _ in range(num_layers):
        in_dim, out_dim, act_code = LAYER_HEADER_STRUCT.unpack_from(raw, offset)
        offset += LAYER_HEADER_STRUCT.size
        w_count = out_dim * in_dim
        w = np.frombuffer(raw, dtype="<f4", count=w_count, offset=offset).reshape(out_dim, in_dim)
        offset += w_count * 4
        b = np.frombuffer(raw, dtype="<f4", count=out_dim, offset=offset)
        offset += out_dim * 4
        layers.append((w, b, act_code))

    assert offset == len(raw), f"Trailing bytes in binary: {len(raw) - offset}"

    rng = np.random.default_rng(2026)
    x_np = rng.standard_normal(student.input_dim).astype(np.float32)

    # 纯 NumPy 逐层前向（模拟 gd_inference.gd）
    h = x_np.copy()
    for w, b, act_code in layers:
        h = w @ h + b
        if act_code == ACT_RELU:
            h = np.maximum(h, 0.0)
        elif act_code == ACT_TANH:
            h = np.tanh(h)

    with torch.no_grad():
        ref = student.forward_flat(torch.from_numpy(x_np).unsqueeze(0)).squeeze(0).cpu().numpy()

    max_err = float(np.max(np.abs(h - ref)))
    assert max_err < 1e-5, f"Numerical mismatch between .bin and PyTorch: {max_err}"
    print(f"[Verify] PyTorch vs Binary max_abs_err = {max_err:.2e} | sample_out = {np.round(h, 4)}")
    return max_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Export StudentMLP weights to policy.bin for Godot 3.5")
    parser.add_argument("--student-ckpt", type=str, default=None, help="Path to student_best.pt")
    parser.add_argument("--dummy", action="store_true", help="Export untrained dummy policy.bin for Mod smoke test")
    parser.add_argument(
        "--output",
        type=str,
        default="mod/mods-unpacked/Author-NeuroTato/weights/policy.bin",
    )
    args = parser.parse_args()

    spec = ProtocolSpec.load()

    if args.dummy:
        cfg = StudentConfig()
        student = StudentMLP(spec, cfg)
        print(f"[Dummy] Created untrained StudentMLP ({student.count_parameters():,} params)")
    else:
        if not args.student_ckpt:
            raise ValueError("Provide --student-ckpt or pass --dummy")
        ckpt = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
        cfg = StudentConfig.from_dict(ckpt["student_cfg"])
        student = StudentMLP(spec, cfg)
        student.load_state_dict(ckpt["model_state_dict"])
        print(f"[Loaded] StudentMLP ({student.count_parameters():,} params) from {args.student_ckpt}")

    out_path = Path(args.output)
    export_student_to_bin(student, spec, out_path)
    verify_bin_against_pytorch(out_path, student)


if __name__ == "__main__":
    main()
