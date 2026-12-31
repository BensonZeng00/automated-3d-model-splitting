"""Read a single painted mesh with its project placement and material slots."""
from __future__ import annotations

import json
from pathlib import Path
import posixpath
import zipfile
from xml.etree import ElementTree as ET

import numpy as np

from .common import (CORE_NS, PRODUCTION_NS, FALLBACK_PALETTE, UNIT_TO_MM,
                     decode_vendor_paint_tree, normalize_3mf_color)


def parse_model_xml(data):
    """Some producers omit the default core namespace in external mesh files."""
    root = ET.fromstring(data)
    if root.tag == "model":
        tags = {}
        for node in root.iter():
            if not node.tag.startswith("{"):
                if node.tag not in tags:
                    tags[node.tag] = CORE_NS + node.tag
                node.tag = tags[node.tag]
    return root


def normalize_package_entry(value: str) -> str:
    return str(value or "").replace("\\", "/").lstrip("/")


def parse_3mf_transform(value: str | None) -> np.ndarray:
    """Parse the 3MF 4x3 affine transform into a conventional 4x4 matrix."""
    if not value:
        return np.eye(4, dtype=np.float64)
    values = [float(token) for token in str(value).split()]
    if len(values) != 12:
        raise ValueError(f"Invalid 3MF transform with {len(values)} values; expected 12")
    return np.array(
        [
            [values[0], values[3], values[6], values[9]],
            [values[1], values[4], values[7], values[10]],
            [values[2], values[5], values[8], values[11]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def resolve_component_entry(current_entry: str, path_value: str | None, available_entries: dict) -> str:
    if not path_value:
        return normalize_package_entry(current_entry)
    normalized = normalize_package_entry(path_value)
    if normalized in available_entries:
        return normalized
    relative = normalize_package_entry(
        posixpath.normpath(posixpath.join(posixpath.dirname(normalize_package_entry(current_entry)), path_value))
    )
    if relative in available_entries:
        return relative
    raise ValueError(f"3MF component path not found: {path_value!r} from {current_entry!r}")


def read_models(archive):
    entries = [i for i in archive.infolist() if i.filename.lower().endswith(".model")]
    if sum(i.file_size for i in entries) > 256 * 1024**2:
        raise ValueError("Uncompressed model XML exceeds 256 MiB")
    return {normalize_package_entry(i.filename): parse_model_xml(archive.read(i)) for i in entries}


def mesh_objects(models):
    return {(entry, obj.attrib["id"]): obj for entry, root in models.items()
            for obj in root.findall(f"./{CORE_NS}resources/{CORE_NS}object")
            if obj.find(CORE_NS + "mesh") is not None}


def inspect_models(path):
    with zipfile.ZipFile(path) as archive:
        return [dict(object_id=f"{entry}#{key}", name=obj.get("name"),
                     faces=len(obj.find(f"{CORE_NS}mesh/{CORE_NS}triangles")))
                for (entry, key), obj in mesh_objects(read_models(archive)).items()]


def placement(models, selected):
    """Compose build and component transforms, rejecting ambiguous instances."""
    matches = []
    parents = set()
    objects = {(entry, obj.attrib["id"]): obj for entry, root in models.items()
               for obj in root.findall(f"./{CORE_NS}resources/{CORE_NS}object")}

    def visit(key, world, trail):
        if key in trail:
            raise ValueError("Cyclic 3MF component graph")
        if key == selected:
            matches.append(world)
            parents.update(i for _, i in trail)
            return
        for node in objects[key].findall(f"./{CORE_NS}components/{CORE_NS}component"):
            path = node.get(PRODUCTION_NS + "path") or node.get("path")
            entry = resolve_component_entry(key[0], path, models)
            visit((entry, node.attrib["objectid"]), world @ parse_3mf_transform(node.get("transform")), trail | {key})

    for entry, root in models.items():
        for item in root.findall(f"./{CORE_NS}build/{CORE_NS}item"):
            visit((entry, item.attrib["objectid"]), parse_3mf_transform(item.get("transform")), set())
    if any(not np.allclose(matrix, matches[0], rtol=1e-9, atol=1e-9) for matrix in matches[1:]):
        raise ValueError("Selected mesh has multiple distinct project instances")
    return matches[0] if matches else np.eye(4), parents


def default_slot(archive, object_id, parents):
    name = "Metadata/model_settings.config"
    if name not in archive.namelist():
        return None
    objects = ET.fromstring(archive.read(name)).findall("object")
    slots = set()
    for obj in objects:
        if len(objects) > 1 and obj.get("id") not in parents | {object_id}:
            continue
        part = next((p for p in obj.findall("part") if p.get("id") == object_id), None)
        for node in (part, obj):
            if node is None:
                continue
            attr = node.find("metadata[@key='extruder']")
            if attr is not None and int(attr.get("value", 0)) > 0:
                slots.add(int(attr.get("value")) - 1)
                break
    return slots.pop() if len(slots) == 1 else None


def read_source_mesh(path: Path, model_entry=None):
    with zipfile.ZipFile(path) as archive:
        models = read_models(archive)
        entry, _, key = (model_entry or "").partition("#")
        objects = mesh_objects(models)
        choices = [k for k in objects if (not entry or k[0] == entry) and (not key or k[1] == key)]
        if not choices:
            raise ValueError("No matching mesh in 3MF")
        if len(choices) != 1:
            raise ValueError("Multiple meshes. Run inspect and specify --object-id")
        selected = choices[0]
        entry, key = selected
        root = models[entry]
        mesh = objects[selected].find(CORE_NS + "mesh")
        matrix, parents = placement(models, selected)
        settings_file = "Metadata/project_settings.config"
        settings = json.loads(archive.read(settings_file)) if settings_file in archive.namelist() else {}
        settings["_default_filament_slot"] = default_slot(archive, key, parents)
        main = models.get("3D/3dmodel.model", root)
        settings["_source_application"] = main.findtext(CORE_NS + "metadata[@name='Application']")

    scale = UNIT_TO_MM.get(root.get("unit", "millimeter").lower())
    if not scale:
        raise ValueError("Unsupported 3MF unit")
    if mesh.find(CORE_NS + "vertices") is None or mesh.find(CORE_NS + "triangles") is None:
        raise ValueError("Selected mesh lacks vertices or triangles")
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid project transform")
    vertices = np.array([[float(v.attrib[a]) for a in ("x", "y", "z")] for v in mesh.find(CORE_NS + "vertices")])
    triangles = mesh.find(CORE_NS + "triangles")
    faces = np.array([[int(t.attrib[a]) for a in ("v1", "v2", "v3")] for t in triangles])
    colors = [t.get("paint_color", "DEFAULT") for t in triangles]
    if not colors or not any(c != "DEFAULT" for c in colors):
        raise ValueError("Expected per-triangle paint_color data")
    if max(map(len, colors)) > 16384:
        raise ValueError("Paint token exceeds 16384 characters")
    if faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Invalid mesh coordinates or triangle indices")
    linear = matrix[:3, :3]
    if np.linalg.det(linear) < 0:
        faces = faces[:, [0, 2, 1]]
    return (vertices @ linear.T + matrix[:3, 3]) * scale, faces, colors, settings


def materials(tokens, settings, overrides=None):
    """Preserve distinct slots even when they have identical RGB colors."""
    from .solid_split import dominant_color

    slots = settings.get("filament_colour") or settings.get("filament_multi_colour") or []
    mapping = {token: dominant_color(token) for token in set(tokens)}
    resolved = {}
    for i, code in enumerate(sorted(set(mapping.values()))):
        slot = settings["_default_filament_slot"] if code == "DEFAULT" else decode_vendor_paint_tree(code).state - 1
        if overrides and code in overrides:
            value = overrides[code]
            color = value if isinstance(value, str) else value["hex"]
            resolved[code] = (None, normalize_3mf_color(color), "explicit_override")
        elif slot is not None and 0 <= slot < len(slots):
            resolved[code] = (slot, slots[slot], "source_metadata")
        else:
            color = "#C8C8C8" if code == "DEFAULT" else FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)]
            resolved[code] = (None, color, "fallback_estimate")
    return [resolved[mapping[t]] for t in tokens], slots
