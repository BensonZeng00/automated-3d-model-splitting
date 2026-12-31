from __future__ import annotations

import importlib.util
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

CORE_URI = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
MATERIAL_URI = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
PRODUCTION_URI = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
CORE_NS = "{" + CORE_URI + "}"
MATERIAL_NS = "{" + MATERIAL_URI + "}"
PRODUCTION_NS = "{" + PRODUCTION_URI + "}"
VERSION = "4.0.0"
CORE_DEPENDENCIES = ("numpy", "scipy", "trimesh", "networkx", "manifold3d")
UNIT_TO_MM = {
    "micron": 0.001,
    "millimeter": 1.0,
    "centimeter": 10.0,
    "inch": 25.4,
    "foot": 304.8,
    "meter": 1000.0,
}

FALLBACK_PALETTE = [
    "#F4EE2A",
    "#EC008C",
    "#424379",
    "#A3D8E1",
    "#FCFB79",
    "#C12E1F",
    "#FFFFFF",
    "#018001",
    "#FF7F00",
    "#00A0FF",
]


def normalize_3mf_color(value: str) -> str:
    token = str(value or "").strip().upper()
    if not token.startswith("#"):
        token = "#" + token
    if re.fullmatch(r"#[0-9A-F]{6}", token):
        return token + "FF"
    if re.fullmatch(r"#[0-9A-F]{8}", token):
        return token
    return "#C8C8C8FF"


def dependency_install_command() -> str:
    """Suggest an interpreter-scoped install, usable in PowerShell or POSIX shells."""
    requirements = Path(__file__).resolve().parents[2] / "requirements.txt"
    arguments = [sys.executable, "-m", "pip", "install", "-r", str(requirements)]
    if sys.platform == "win32":
        return "& " + " ".join("'" + argument.replace("'", "''") + "'" for argument in arguments)
    return shlex.join(arguments)


@dataclass
class VendorPaintNode:
    """One node in Bambu's serialized per-source-triangle paint tree."""

    split_sides: int
    special_side: int = 0
    state: int = 0
    children: list["VendorPaintNode"] | None = None


def vendor_paint_state_token(state: int) -> str:
    """Return the canonical Bambu leaf token for a decoded paint state."""
    state = int(state)
    if state == 0:
        return "DEFAULT"
    if state < 3:
        return format(state << 2, "X")
    remainder = state - 3
    stream = [0xC]
    while remainder >= 15:
        stream.append(0xF)
        remainder -= 15
    stream.append(remainder)
    return "".join(format(value, "X") for value in reversed(stream))


def decode_vendor_paint_tree(token: str) -> VendorPaintNode:
    """Decode Bambu/Prusa's reversed hexadecimal TriangleSelector stream.

    Each nibble is either a leaf state or a split instruction.  The 3MF string
    stores the first stream nibble at the right-hand end, and split children are
    serialized in reverse child order.
    """
    raw = str(token).strip().upper()
    if raw == "DEFAULT" or not raw:
        return VendorPaintNode(split_sides=0, state=0)
    if not re.fullmatch(r"[0-9A-F]+", raw):
        raise ValueError(f"Invalid vendor paint token: {token!r}")
    codes = [int(char, 16) for char in reversed(raw)]
    offset = 0

    def decode_node() -> VendorPaintNode:
        nonlocal offset
        if offset >= len(codes):
            raise ValueError(f"Truncated vendor paint token: {token!r}")
        code = codes[offset]
        offset += 1
        split_sides = code & 0b11
        if split_sides:
            special_side = code >> 2
            serialized_children = [decode_node() for _ in range(split_sides + 1)]
            return VendorPaintNode(
                split_sides=split_sides,
                special_side=special_side,
                children=list(reversed(serialized_children)),
            )

        if (code & 0b1100) == 0b1100:
            extension = 0
            while True:
                if offset >= len(codes):
                    raise ValueError(f"Truncated extended vendor paint state: {token!r}")
                next_code = codes[offset]
                offset += 1
                if next_code == 0xF:
                    extension += 15
                    continue
                state = next_code + extension + 3
                break
        else:
            state = code >> 2
        return VendorPaintNode(split_sides=0, state=state)

    root = decode_node()
    if offset != len(codes):
        raise ValueError(
            f"Vendor paint token has trailing data: {token!r} ({offset}/{len(codes)} nibbles consumed)"
        )
    return root


def preflight(input_path: Path) -> dict:
    checks = {
        "python": sys.executable,
        "input_exists": input_path.is_file(),
        "input_suffix": input_path.suffix.lower(),
        "dependencies": {},
    }
    for module_name in CORE_DEPENDENCIES:
        checks["dependencies"][module_name] = importlib.util.find_spec(module_name) is not None
    missing = [name for name, ok in checks["dependencies"].items() if not ok]
    checks["dependency_ready"] = not missing
    checks["missing_dependencies"] = missing
    checks["install_command"] = dependency_install_command() if missing else None
    return checks


def preflight_failures(checks: dict) -> list[str]:
    failures = []
    if not checks["input_exists"]:
        failures.append("input file does not exist")
    if checks["input_suffix"] != ".3mf":
        failures.append("input file is not a .3mf")
    missing = checks["missing_dependencies"]
    if missing:
        failures.append("missing Python dependencies: " + ", ".join(missing))
    return failures
