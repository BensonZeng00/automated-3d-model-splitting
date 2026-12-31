"""Exercise the default split path with a small vendor-painted project."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthetic_fixture import CORE_NS, write_fixture

SCRIPTS = Path(__file__).resolve().parents[2] / 'skills/automated-3d-model-splitting/scripts'


def test_solid_cli_package_and_plan(tmp_path):
    source = write_fixture(tmp_path / 'painted cube.3mf')
    output = tmp_path / 'assembly.3mf'
    command = [sys.executable, str(SCRIPTS / 'split_painted_3mf.py'),
               '--input', str(source), '--output', str(output)]
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
    summary = json.loads(result.stdout)
    assert summary == dict(output=str(output), part_count=2, joints=0)
    assert set(tmp_path.iterdir()) == {source, output}
    with zipfile.ZipFile(output) as archive:
        root = ET.fromstring(archive.read('3D/3dmodel.model'))
    plan = json.loads(root.findtext(f"{{{CORE_NS}}}metadata[@name='split3mf:disassembly']"))
    original = output.read_bytes()
    for alias in ("split", "solid"):
        subprocess.run(command[:2] + [alias, "--overwrite"] + command[2:], cwd=tmp_path, check=True)
        assert output.read_bytes() == original
    assert subprocess.run(command, cwd=tmp_path).returncode == 2
    assert subprocess.run(command[:-1] + [str(source), "--overwrite"], cwd=tmp_path).returncode == 2
    assert set(tmp_path.iterdir()) == {source, output}
    [cut] = plan['cuts']
    assert cut['moving'] == ['P02'] and cut['fixed'] == ['P01']
    assert cut['outward'] == [0, 0, 1]
    sys.path.insert(0, str(SCRIPTS))
    from split3mf.package_io import load_colored_mesh_objects_3mf
    parts = load_colored_mesh_objects_3mf(output)
    assert [part['color_hex'] for part in parts] == ['#000000FF', '#FFFFFFFF']
    assert all(part['mesh'].is_volume for part in parts)
    gap = parts[1]['mesh'].bounds[0, 2] - parts[0]['mesh'].bounds[1, 2]
    assert abs(gap - plan['clearance_mm']) < .001


def test_external_mesh_without_default_namespace(tmp_path):
    source = write_fixture(tmp_path / "fixture.3mf")
    external = tmp_path / "external.3mf"
    main = f"""<model xmlns="{CORE_NS}" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">
      <resources><object id="2" type="model"><components>
        <component p:path="/3D/Objects/mesh.model" objectid="1" />
      </components></object></resources>
      <build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 7 8 9" /></build>
    </model>"""
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(external, "w") as archive:
        data = original.read("3D/3dmodel.model").replace(f' xmlns="{CORE_NS}"'.encode(), b"")
        archive.writestr("3D/3dmodel.model", main)
        archive.writestr("3D/Objects/mesh.model", data.split(b"<build>")[0] + b"</model>")
    sys.path.insert(0, str(SCRIPTS))
    from split3mf.project import read_source_mesh
    vertices, faces, colors, _ = read_source_mesh(external)
    assert vertices.min(axis=0).tolist() == [7, 8, 9]
    assert len(faces) == 768 and set(colors) == {"4", "8"}


def test_selection_mirrored_units_and_multiple_instances(tmp_path):
    import pytest
    import trimesh
    sys.path.insert(0, str(SCRIPTS))
    from split3mf.project import inspect_models, read_source_mesh

    source = write_fixture(tmp_path / 'source.3mf')
    with zipfile.ZipFile(source) as archive:
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
    model.set("unit", "centimeter")
    resources = model.find(f"{{{CORE_NS}}}resources")
    duplicate = ET.fromstring(ET.tostring(resources[0]))
    duplicate.set("id", "2")
    resources.append(duplicate)
    build = model.find(f"{{{CORE_NS}}}build")
    build[0].set("transform", "-1 0 0 0 1 0 0 0 1 5 0 0")

    def save():
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("3D/3dmodel.model", ET.tostring(model))

    save()
    first, second = inspect_models(source)
    assert first["object_id"] != second["object_id"]
    with pytest.raises(ValueError, match="Multiple meshes"):
        read_source_mesh(source)
    v, f, _, _ = read_source_mesh(source, first["object_id"])
    mesh = trimesh.Trimesh(v, f, process=False)
    assert mesh.is_volume and mesh.bounds[:, 0].tolist() == [-50, 50]
    ET.SubElement(build, f"{{{CORE_NS}}}item", {"objectid": "1"})
    save()
    with pytest.raises(ValueError, match="distinct project instances"):
        read_source_mesh(source, first["object_id"])


def test_default_and_explicit_slots_use_material_identity():
    sys.path.insert(0, str(SCRIPTS))
    from split3mf.project import materials
    settings = dict(filament_colour=["#FFFFFF", "#FFFFFF"], _default_filament_slot=1)
    (default, first, second), _ = materials(["DEFAULT", "4", "8"], settings)
    assert default == second and default != first
