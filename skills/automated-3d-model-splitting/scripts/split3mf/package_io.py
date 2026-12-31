from __future__ import annotations

import json
from pathlib import Path
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

from .common import (CORE_NS, CORE_URI, MATERIAL_NS, MATERIAL_URI, VERSION,
                     normalize_3mf_color, vendor_paint_state_token)


def color_layout(parts, source_palette):
    """Resolve object and triangle colors against a single ordered slot table."""
    palette = [normalize_3mf_color(c) for c in source_palette or ()]
    first = {}
    for i, rgba in enumerate(palette):
        first.setdefault(rgba, i)

    def index(color, slot):
        rgba = normalize_3mf_color(color)
        if slot is not None:
            if not 0 <= slot < len(palette) or palette[slot] != rgba:
                raise ValueError(f"Color {rgba} does not match filament slot {slot}")
            return slot
        if rgba not in first:
            first[rgba] = len(palette)
            palette.append(rgba)
        return first[rgba]

    objects = [index(p["color_hex"], p.get("filament_slot_index")) for p in parts]
    faces = []
    for part in parts:
        colors = part.get("face_color_hexes")
        if colors is None:
            faces.append(None)
            continue
        slots = part.get("face_filament_slot_indices")
        if slots is None:
            slots = [None] * len(colors)
        if len(slots) != len(colors) or len(colors) != len(part["mesh"].faces):
            raise ValueError(f"{part['part_id']}: inconsistent per-face colors")
        faces.append([index(c, i) for c, i in zip(colors, slots)])
    return palette, objects, faces


def rgba_bytes_from_3mf_color(value: str) -> np.ndarray:
    rgba = normalize_3mf_color(value)
    return np.asarray(
        [int(rgba[index : index + 2], 16) for index in (1, 3, 5, 7)],
        dtype=np.uint8,
    )


def load_colored_mesh_objects_3mf(path: Path) -> list[dict]:
    """Load mesh objects, annotations, and per-triangle 3MF color properties."""
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    resources = root.find(CORE_NS + "resources")
    if resources is None:
        raise ValueError(f"{path}: model is missing resources")
    color_groups = resources.findall(MATERIAL_NS + "colorgroup")
    if len(color_groups) != 1:
        raise ValueError(f"{path}: expected one color group, found {len(color_groups)}")
    color_group = color_groups[0]
    color_group_id = color_group.attrib.get("id")
    palette = [
        normalize_3mf_color(element.attrib.get("color", ""))
        for element in color_group.findall(MATERIAL_NS + "color")
    ]

    loaded: list[dict] = []
    for object_element in resources.findall(CORE_NS + "object"):
        mesh_element = object_element.find(CORE_NS + "mesh")
        if mesh_element is None:
            continue
        vertices_parent = mesh_element.find(CORE_NS + "vertices")
        triangles_parent = mesh_element.find(CORE_NS + "triangles")
        vertices = np.asarray(
            [
                [float(vertex.attrib[axis]) for axis in ("x", "y", "z")]
                for vertex in (
                    list(vertices_parent) if vertices_parent is not None else []
                )
            ],
            dtype=np.float64,
        )
        triangle_elements = (
            list(triangles_parent) if triangles_parent is not None else []
        )
        faces = np.asarray(
            [
                [int(triangle.attrib[key]) for key in ("v1", "v2", "v3")]
                for triangle in triangle_elements
            ],
            dtype=np.int64,
        )
        try:
            default_color_index = int(object_element.attrib.get("pindex", "0"))
        except ValueError as exc:
            raise ValueError(
                f"{path}: object {object_element.attrib.get('name')} has invalid pindex"
            ) from exc
        if not 0 <= default_color_index < len(palette):
            raise ValueError(f"{path}: object default color is outside the palette")
        face_color_indices: list[int] = []
        face_paint_color_tokens: list[str | None] = []
        for triangle in triangle_elements:
            triangle_pid = triangle.attrib.get(
                "pid", object_element.attrib.get("pid")
            )
            if triangle_pid is not None and triangle_pid != color_group_id:
                raise ValueError(
                    f"{path}: object {object_element.attrib.get('name')} triangle "
                    f"references unsupported color group {triangle_pid}"
                )
            property_values = [
                triangle.attrib.get("p1"),
                triangle.attrib.get("p2"),
                triangle.attrib.get("p3"),
            ]
            present = [value for value in property_values if value is not None]
            if present and len(set(present)) != 1:
                raise ValueError(
                    f"{path}: object {object_element.attrib.get('name')} uses "
                    "per-vertex color interpolation; recursive inputs require one "
                    "material meaning per triangle"
                )
            color_index = int(present[0]) if present else default_color_index
            if not 0 <= color_index < len(palette):
                raise ValueError(
                    f"{path}: object {object_element.attrib.get('name')} triangle "
                    f"color index {color_index} is outside the palette"
                )
            face_color_indices.append(color_index)
            face_paint_color_tokens.append(triangle.attrib.get("paint_color"))

        metadata_element = object_element.find(
            CORE_NS
            + "metadata[@name='automated-3d-model-splitting:annotation']"
        )
        annotation = {}
        if metadata_element is not None and metadata_element.text:
            annotation = json.loads(metadata_element.text)
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=False,
            metadata={"name": object_element.attrib.get("name", "")},
        )
        if face_color_indices:
            palette_rgba = np.asarray(
                [rgba_bytes_from_3mf_color(color) for color in palette],
                dtype=np.uint8,
            )
            mesh.visual.face_colors = palette_rgba[
                np.asarray(face_color_indices, dtype=np.int64)
            ]
        loaded.append(
            {
                "part_id": object_element.attrib.get("name", ""),
                "mesh": mesh,
                "annotation": annotation,
                "palette": palette,
                "object_color_index": default_color_index,
                "color_hex": palette[default_color_index],
                "filament_slot_index": default_color_index,
                "color_resolution_status": "source_metadata",
                "color_code": annotation.get("color_code", ""),
                "color_name": annotation.get("color_name", ""),
                "face_color_indices": face_color_indices,
                "face_color_hexes": [
                    palette[index] for index in face_color_indices
                ],
                "face_filament_slot_indices": face_color_indices,
                "face_paint_color_tokens": face_paint_color_tokens if any(face_paint_color_tokens) else None,
            }
        )
    return loaded


def format_3mf_float(value: float) -> str:
    number = float(value)
    if abs(number) < 5e-12:
        number = 0.0
    return format(number, ".15g")


def xml_document_bytes(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def write_deterministic_zip_member(archive: zipfile.ZipFile, name: str, data: str | bytes) -> None:
    payload = data.encode("utf-8") if isinstance(data, str) else data
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, payload)


def bambu_project_settings_payload(
    source_project_settings: dict | None,
    source_filament_colors: list[str] | None,
) -> bytes | None:
    """Serialize source Bambu settings without parser-only internal fields."""
    if not isinstance(source_project_settings, dict):
        return None
    settings = {
        str(key): value
        for key, value in source_project_settings.items()
        if not str(key).startswith("_")
    }
    if not settings:
        return None
    if source_filament_colors:
        settings["filament_colour"] = [normalize_3mf_color(value)[:7] for value in source_filament_colors]
    return (json.dumps(settings, ensure_ascii=False, indent=4, sort_keys=True) + "\n").encode("utf-8")


def bambu_model_settings_bytes(
    build_records: list[dict],
    output_layout: str = "assembly",
    assembly_id: int | None = None,
    assembly_name: str = "Split Painted 3MF Assembly",
) -> bytes:
    """Create Bambu object, part, plate, and one-based extruder configuration."""
    config = ET.Element("config")
    if output_layout == "assembly":
        if assembly_id is None:
            raise ValueError("assembly layout requires an assembly id")
        object_element = ET.SubElement(config, "object", {"id": str(int(assembly_id))})
        ET.SubElement(object_element, "metadata", {"key": "name", "value": str(assembly_name)})
        ET.SubElement(object_element, "metadata", {"key": "extruder", "value": "1"})
        ET.SubElement(object_element, "metadata", {"key": "flush_into_infill", "value": "0"})
        ET.SubElement(object_element, "metadata", {"key": "flush_into_support", "value": "0"})
        ET.SubElement(
            object_element,
            "metadata",
            {"face_count": str(sum(int(record["triangles"]) for record in build_records))},
        )
        object_records = [(object_element, record) for record in build_records]
    else:
        object_records = []
        for record in build_records:
            object_id = int(record["object_id"])
            name = str(record["part_id"])
            object_element = ET.SubElement(config, "object", {"id": str(object_id)})
            ET.SubElement(object_element, "metadata", {"key": "name", "value": name})
            slot = record.get("filament_slot_index")
            extruder = int(slot) + 1 if slot is not None else int(record["color_index"]) + 1
            ET.SubElement(object_element, "metadata", {"key": "extruder", "value": str(extruder)})
            ET.SubElement(object_element, "metadata", {"key": "flush_into_infill", "value": "0"})
            ET.SubElement(object_element, "metadata", {"key": "flush_into_support", "value": "0"})
            ET.SubElement(object_element, "metadata", {"face_count": str(int(record["triangles"]))})
            object_records.append((object_element, record))

    for object_element, record in object_records:
        object_id = int(record["object_id"])
        name = str(record["part_id"])
        slot = record.get("filament_slot_index")
        extruder = int(slot) + 1 if slot is not None else int(record["color_index"]) + 1
        part_element = ET.SubElement(
            object_element,
            "part",
            {"id": str(object_id), "subtype": "normal_part"},
        )
        ET.SubElement(part_element, "metadata", {"key": "name", "value": name})
        ET.SubElement(part_element, "metadata", {"key": "extruder", "value": str(extruder)})
        ET.SubElement(
            part_element,
            "metadata",
            {"key": "matrix", "value": "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"},
        )
        ET.SubElement(
            part_element,
            "mesh_stat",
            {
                "face_count": str(int(record["triangles"])),
                "edges_fixed": "0",
                "degenerate_facets": "0",
                "facets_removed": "0",
                "facets_reversed": "0",
                "backwards_edges": "0",
            },
        )

    plate = ET.SubElement(config, "plate")
    ET.SubElement(plate, "metadata", {"key": "plater_id", "value": "1"})
    ET.SubElement(plate, "metadata", {"key": "plater_name", "value": ""})
    ET.SubElement(plate, "metadata", {"key": "locked", "value": "false"})
    plate_records = (
        [{"object_id": int(assembly_id)}]
        if output_layout == "assembly"
        else build_records
    )
    for instance_id, record in enumerate(plate_records):
        model_instance = ET.SubElement(plate, "model_instance")
        ET.SubElement(model_instance, "metadata", {"key": "object_id", "value": str(record["object_id"])})
        ET.SubElement(model_instance, "metadata", {"key": "instance_id", "value": "0"})
        ET.SubElement(model_instance, "metadata", {"key": "identify_id", "value": str(instance_id + 1)})

    assemble = ET.SubElement(config, "assemble")
    for record in plate_records:
        ET.SubElement(
            assemble,
            "assemble_item",
            {
                "object_id": str(record["object_id"]),
                "instance_id": "0",
                "transform": "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1",
                "offset": "0 0 0",
            },
        )
    return xml_document_bytes(config)


def bambu_slice_info_bytes(source_application: str) -> bytes:
    version = str(source_application).removeprefix("BambuStudio-")
    config = ET.Element("config")
    header = ET.SubElement(config, "header")
    ET.SubElement(header, "header_item", {"key": "X-BBL-Client-Type", "value": "slicer"})
    ET.SubElement(header, "header_item", {"key": "X-BBL-Client-Version", "value": version})
    return xml_document_bytes(config)


def export_colored_parts_3mf(
    path: Path, parts: list[dict], title: str,
    source_application: str | None = None,
    source_filament_colors: list[str] | None = None,
    source_project_settings: dict | None = None,
    output_layout: str = "assembly",
    plan: dict | None = None,
) -> None:
    from .package_stream import MeshPayloadStore
    with MeshPayloadStore() as payloads:
        _export_colored_parts_3mf(
            path, parts, title, source_application, source_filament_colors,
            source_project_settings, output_layout, plan, _payloads=payloads)


def _export_colored_parts_3mf(
    path: Path,
    parts: list[dict],
    title: str,
    source_application: str | None = None,
    source_filament_colors: list[str] | None = None,
    source_project_settings: dict | None = None,
    output_layout: str = "assembly",
    plan: dict | None = None,
    *, _payloads,
) -> None:
    """Write printable meshes as one assembly or legacy parallel build items."""
    if output_layout not in {"assembly", "separate-items"}:
        raise ValueError(f"unknown output layout: {output_layout}")
    ET.register_namespace("", CORE_URI)
    ET.register_namespace("m", MATERIAL_URI)
    ordered_colors, part_color_indices, face_color_indices = color_layout(parts, source_filament_colors)

    model = ET.Element(
        CORE_NS + "model",
        {
            "unit": "millimeter",
            "{http://www.w3.org/XML/1998/namespace}lang": "en-US",
            "requiredextensions": "m",
        },
    )
    title_metadata = ET.SubElement(model, CORE_NS + "metadata", {"name": "Title"})
    title_metadata.text = title
    application_metadata = ET.SubElement(model, CORE_NS + "metadata", {"name": "Application"})
    project_settings_payload = bambu_project_settings_payload(source_project_settings, ordered_colors)
    bambu_project_compatible = bool(
        source_application
        and str(source_application).startswith("BambuStudio-")
        and project_settings_payload
    )
    application_metadata.text = str(source_application) if bambu_project_compatible else f"automated-3d-model-splitting {VERSION}"
    generator_metadata = ET.SubElement(model, CORE_NS + "metadata", {"name": "automated-3d-model-splitting:Generator"})
    generator_metadata.text = f"automated-3d-model-splitting {VERSION}"
    if bambu_project_compatible:
        version_metadata = ET.SubElement(model, CORE_NS + "metadata", {"name": "BambuStudio:3mfVersion"})
        version_metadata.text = "1"
    if plan is not None:
        metadata = ET.SubElement(model, CORE_NS + "metadata", {"name": "split3mf:disassembly"})
        metadata.text = json.dumps(plan, separators=(",", ":"))
    resources = ET.SubElement(model, CORE_NS + "resources")

    color_group_id = 1
    color_group = ET.SubElement(resources, MATERIAL_NS + "colorgroup", {"id": str(color_group_id)})
    for rgba in ordered_colors:
        ET.SubElement(color_group, MATERIAL_NS + "color", {"color": rgba})

    build_records = []
    for part_offset, part in enumerate(parts):
        offset = part_offset + 2
        mesh = part["mesh"]
        rgba = normalize_3mf_color(part["color_hex"])
        part_color_index = int(part_color_indices[part_offset])
        object_element = ET.SubElement(
            resources,
            CORE_NS + "object",
            {
                "id": str(offset),
                "type": "model",
                "name": str(part["part_id"]),
                "pid": str(color_group_id),
                "pindex": str(part_color_index),
            },
        )
        annotation = dict(part.get("annotation", {}))
        annotation.update(
            {
                "part_id": str(part["part_id"]),
                "color_code": str(part.get("color_code", "")),
                "color_name": str(part.get("color_name", "")),
                "color_hex": rgba,
                "filament_slot_index": part.get("filament_slot_index"),
            }
        )
        object_metadata = ET.SubElement(
            object_element,
            CORE_NS + "metadata",
            {"name": "automated-3d-model-splitting:annotation"},
        )
        object_metadata.text = json.dumps(annotation, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        per_face_indices = face_color_indices[part_offset]
        paint_tokens = part.get("face_paint_color_tokens")
        if paint_tokens is not None:
            if len(paint_tokens) != len(mesh.faces) or not all(paint_tokens):
                raise ValueError(f"{part['part_id']}: incomplete paint tokens")
        elif per_face_indices is not None:
            tokens = [vendor_paint_state_token(i + 1) for i in range(len(ordered_colors))]
            paint_tokens = [tokens[i] for i in per_face_indices]
        payload_index = _payloads.add_mesh(
            mesh, per_face_indices, color_group_id, paint_tokens, format_3mf_float)
        ET.SubElement(object_element, "_split3mf_payload", {"index": str(payload_index)})
        build_records.append(
            {
                "object_id": offset,
                "part_id": str(part["part_id"]),
                "color_hex": rgba,
                "color_index": part_color_index,
                "filament_slot_index": part.get("filament_slot_index"),
                "vertices": int(len(mesh.vertices)),
                "triangles": int(len(mesh.faces)),
            }
        )

    assembly_id = None
    if output_layout == "assembly":
        assembly_id = max(int(record["object_id"]) for record in build_records) + 1
        assembly_object = ET.SubElement(
            resources,
            CORE_NS + "object",
            {
                "id": str(assembly_id),
                "type": "model",
                "name": str(title),
            },
        )
        assembly_metadata = ET.SubElement(
            assembly_object,
            CORE_NS + "metadata",
            {"name": "automated-3d-model-splitting:assembly"},
        )
        assembly_metadata.text = json.dumps(
            {
                "component_count": len(build_records),
                "layout": "assembly",
                "generator_version": VERSION,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        components_element = ET.SubElement(assembly_object, CORE_NS + "components")
        for record in build_records:
            ET.SubElement(
                components_element,
                CORE_NS + "component",
                {"objectid": str(record["object_id"])},
            )

    build = ET.SubElement(model, CORE_NS + "build")
    if output_layout == "assembly":
        ET.SubElement(build, CORE_NS + "item", {"objectid": str(assembly_id)})
    else:
        for record in build_records:
            ET.SubElement(build, CORE_NS + "item", {"objectid": str(record["object_id"])})

    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""
    relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        write_deterministic_zip_member(archive, "[Content_Types].xml", content_types)
        write_deterministic_zip_member(archive, "_rels/.rels", relationships)
        _payloads.write_model(archive, xml_document_bytes(model))
        if bambu_project_compatible and project_settings_payload is not None:
            write_deterministic_zip_member(archive, "Metadata/project_settings.config", project_settings_payload)
            write_deterministic_zip_member(
                archive,
                "Metadata/model_settings.config",
                bambu_model_settings_bytes(
                    build_records,
                    output_layout=output_layout,
                    assembly_id=assembly_id,
                    assembly_name=title,
                ),
            )
            write_deterministic_zip_member(
                archive,
                "Metadata/slice_info.config",
                bambu_slice_info_bytes(str(source_application)),
            )
