from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

IGNORED_NAMES = {".gitkeep", ".DS_Store", "Thumbs.db", "__pycache__"}
IGNORED_SUFFIXES = {".import", ".pyc", ".tmp"}


def pack_mod(mod_dir: Path, out_dir: Path, allow_no_weights: bool = False) -> Path:
    manifest_path = mod_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {mod_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ns = str(manifest["namespace"])
    name = str(manifest["name"])
    version = str(manifest["version_number"])
    expected_folder = f"{ns}-{name}"
    if mod_dir.name != expected_folder:
        raise ValueError(
            f"Folder name '{mod_dir.name}' must match '<namespace>-<name>' ('{expected_folder}')"
        )

    weights_path = mod_dir / "weights" / "policy.bin"
    if not weights_path.is_file() and not allow_no_weights:
        raise FileNotFoundError(
            f"Missing {weights_path}. Run `python -m rl.export_weights` first "
            f"(or pass --allow-no-weights to pack without weights)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{expected_folder}-v{version}.zip"
    packed_files: list[str] = []

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in sorted(mod_dir.rglob("*")):
            if file_path.is_dir():
                continue
            if file_path.name in IGNORED_NAMES or file_path.suffix in IGNORED_SUFFIXES:
                continue
            if any(part in IGNORED_NAMES for part in file_path.parts):
                continue

            rel = file_path.relative_to(mod_dir)
            arcname = (Path("mods-unpacked") / expected_folder / rel).as_posix()
            zf.write(file_path, arcname)
            packed_files.append(arcname)

    size_kb = zip_path.stat().st_size / 1024.0
    print(f"[Pack] Created {zip_path} ({size_kb:.1f} KB, {len(packed_files)} files):")
    for f in packed_files:
        print(f"  + {f}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack NeuroTato as a Godot ModLoader 6.x zip")
    parser.add_argument(
        "--mod-dir",
        type=str,
        default="mod/mods-unpacked/Author-NeuroTato",
        help="Path to unpacked mod directory",
    )
    parser.add_argument("--out-dir", type=str, default="dist", help="Output directory for zip")
    parser.add_argument(
        "--allow-no-weights",
        action="store_true",
        help="Allow packing without weights/policy.bin",
    )
    args = parser.parse_args()
    pack_mod(Path(args.mod_dir), Path(args.out_dir), allow_no_weights=args.allow_no_weights)


if __name__ == "__main__":
    main()
