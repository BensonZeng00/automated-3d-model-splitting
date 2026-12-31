"""One command for a painted solid, one assembled 3MF result."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from .common import VERSION, preflight, preflight_failures


def make_part(name, mesh, material):
    slot, color, status = material
    part = dict(mesh=mesh, part_id=name, color_hex=color, filament_slot_index=slot,
                color_resolution_status=status)
    marks = mesh.metadata.get('markings')
    if marks:
        faces = [marks.get(i, material) for i in range(len(mesh.faces))]
        part["face_filament_slot_indices"] = [m[0] for m in faces]
        part["face_color_hexes"] = [m[1] for m in faces]
    return part


def split(args):
    from .project import read_source_mesh, materials
    from .package_io import export_colored_parts_3mf
    from .solid_split import split_solid
    import trimesh

    source = args.input
    output = args.output or source.with_name(source.stem + "_split_parts.3mf")
    if source.resolve() == output.resolve() or output.suffix.lower() != ".3mf":
        raise ValueError("Use a separate .3mf output path")
    if output.exists() and not args.overwrite:
        raise ValueError("Output already exists. Specify another path or pass --overwrite")

    v, f, tokens, settings = read_source_mesh(source, args.object_id)
    overrides = json.loads(args.color_map_json.read_text(encoding="utf-8")) if args.color_map_json else None
    colors, slots = materials(tokens, settings, overrides)
    mesh = trimesh.Trimesh(v, f, process=False)
    items, palette, cuts = split_solid(mesh, colors, args.interface_clearance_mm,
                                       args.micro_defect_area_mm2, rectangular=args.solid_joints != "plain")
    names = {k: f"P{i:02d}" for i, k in enumerate(sorted(items), 1)}
    parts = [make_part(name, items[k], palette[k]) for k, name in names.items()]
    for cut in cuts:
        for joint in cut.get("joints", ()):
            for key in ("peg", "socket"):
                joint[key] = names[joint[key]]
        for key in ("moving", "fixed"):
            cut[key] = [names[i] for i in cut[key]]
    plan = dict(clearance_mm=args.interface_clearance_mm, cuts=cuts, source_volume_mm3=mesh.volume,
                retained_details=len(palette) - len(items))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        export_colored_parts_3mf(temporary, parts, source.stem, settings.get('_source_application'),
                                 slots, settings, args.output_layout, plan)
        os.replace(temporary, output)
    result = dict(output=str(output), part_count=len(parts), joints=sum(len(c.get("joints", ())) for c in cuts))
    if plan["retained_details"]:
        result["retained_details"] = plan["retained_details"]
    if any(status == "fallback_estimate" for _, _, status in palette):
        result["estimated_colors"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("split", "solid", "inspect"), default="split")
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--object-id", "--model-entry")
    parser.add_argument("--color-map-json", type=Path)
    parser.add_argument("--interface-clearance-mm", type=float, default=.2)
    parser.add_argument("--micro-defect-area-mm2", type=float, default=1.)
    parser.add_argument("--solid-joints", choices=("rectangular", "plain"), default="rectangular")
    parser.add_argument("--output-layout", choices=("assembly", "separate-items"), default="assembly")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    checks = preflight(args.input)
    failures = preflight_failures(checks)
    if args.preflight_only:
        print(json.dumps(dict(preflight=checks)))
        return 2 if failures else 0
    if failures:
        parser.error(", ".join(failures))
    if not all(math.isfinite(x) and x >= 0 for x in (args.interface_clearance_mm, args.micro_defect_area_mm2)):
        parser.error("Clearance and minimum area must be finite and nonnegative")
    try:
        if args.command == "inspect":
            from .project import inspect_models
            result = inspect_models(args.input)
        else:
            result = split(args)
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, BadZipFile, ParseError, ValueError, KeyError, RecursionError) as exc:
        print(f"3MF: {exc}", file=sys.stderr)
        return 2
