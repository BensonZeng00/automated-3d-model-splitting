"""Build every source via the default CLI. Check the serialized assembly."""
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET
import zipfile

import manifold3d as md
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / 'scripts'))
from split3mf.common import CORE_NS, vendor_paint_state_token
from split3mf.package_io import load_colored_mesh_objects_3mf
from split3mf.project import materials, read_source_mesh
from split3mf.solid_joints import _crossings
from split3mf.solid_split import split_solid


def sources():
    roots = [SKILL.parents[1] / "example"]
    if os.getenv("SPLIT_EXTRA_MODELS"):
        roots.append(Path(os.environ["SPLIT_EXTRA_MODELS"]))
    return sorted(p for root in roots for p in root.rglob("*.3mf") if not p.stem.endswith("_split_parts"))


def path_gap(meshes, cut):
    """For translation along Z, the moving underside must clear the fixed top."""
    axes = trimesh.geometry.align_vectors(cut["outward"], [0, 0, 1])[:3, :3]
    pitch = .35
    xy = np.vstack([meshes[i].vertices @ axes[:2].T for i in cut["moving"]])
    origin = xy.min(0) + pitch/2
    shape = np.ceil(np.ptp(xy, axis=0)/pitch).astype(int)
    gap = np.zeros(shape)
    for group, sign in (("moving", 1), ("fixed", -1)):
        depth = np.full(shape, np.inf)
        for key in cut[group]:
            mesh = meshes[key]
            points = mesh.vertices @ axes.T
            points[:, :2] = (points[:, :2] - origin)/pitch
            x, y, z, _ = _crossings(points, mesh.faces, shape)
            np.minimum.at(depth, (x, y), sign*z)
        gap += depth
    return gap.min()


def check_assembly(meshes, cuts):
    groups = {frozenset([key]) for key in meshes}
    for cut in reversed(cuts):
        moving, fixed = (frozenset(cut[k]) for k in ("moving", "fixed"))
        groups.remove(moving)
        groups.remove(fixed)
        groups.add(moving | fixed)
        for joint in cut.get("joints", ()):
            peg, socket = joint["peg"], joint["socket"]
            assert (peg in moving and socket in fixed) or (peg in fixed and socket in moving)
            sign = -1 if peg in moving else 1
            np.testing.assert_allclose(joint["insertion"], sign*np.array(cut["outward"]), atol=1e-6)
        assert 0 < path_gap(meshes, cut) < 1, cut
    assert groups == {frozenset(meshes)}

    solids = {k: md.Manifold(md.Mesh64(m.vertices.copy(), m.faces.astype(np.uint64))) for k, m in meshes.items()}
    assert all(m.status() == md.Error.NoError and m.volume() > 0 for m in solids.values())
    for i, j in combinations(meshes, 2):
        a, b = meshes[i].bounds, meshes[j].bounds
        if (a[1] > b[0]).all() and (a[0] < b[1]).all():
            overlap = solids[i] ^ solids[j]
            assert overlap.status() == md.Error.NoError and overlap.is_empty(), (i, j)


def exterior_areas(original, tree, slots, part, colors):
    """Estimate misassigned and matched exterior area, including clipped triangles."""
    centers = part.triangles_center
    distance, index = tree.query(centers, distance_upper_bound=.8)
    # Unchanged faces match directly. For new triangles near the shell, test
    # the centroid against nearby source faces to exclude pockets and pegs.
    near = np.flatnonzero((distance > 1e-5) & (distance < .8))
    triangles = np.asarray(original.triangles)
    for start in range(0, len(near), 4096):
        ids = near[start:start + 4096]
        candidates = tree.query(centers[ids], k=min(8, tree.n))[1].reshape(len(ids), -1)
        points = np.repeat(centers[ids], candidates.shape[1], axis=0)
        # Extremely short edges can make a projection undefined. Keep
        # searching the other nearby faces in that case.
        with np.errstate(invalid="ignore", divide="ignore"):
            closest = trimesh.triangles.closest_point(triangles[candidates.ravel()], points)
        error = np.linalg.norm(points - closest, axis=1).reshape(candidates.shape)
        error[~np.isfinite(error)] = np.inf
        index[ids] = candidates[np.arange(len(ids)), error.argmin(axis=1)]
        distance[ids] = error.min(axis=1)
    exterior = np.flatnonzero(distance <= 1e-5)
    source = slots[index[exterior]]
    wrong = exterior[(source >= 0) & (source != np.asarray(colors)[exterior])]
    return part.area_faces[wrong].sum(), part.area_faces[exterior].sum()


def check_paint(original, colors, records):
    tree = cKDTree(original.triangles_center)
    slots = np.array([c[0] if c[0] is not None else -1 for c in colors])
    total = matched = 0.
    for record in records:
        wrong, area = exterior_areas(original, tree, slots, record["mesh"], record["face_color_indices"])
        # Allow one 0.4 mm line around an equal-area square on each piece.
        # Also limit the aggregate so many small errors cannot accumulate.
        assert wrong <= max(1., 4 * .4 * np.sqrt(area)), (record["part_id"], wrong, area)
        total += wrong
        matched += area
    assert matched > 0 and total <= max(1., .01 * matched), (total, matched)


def test_miscut_counts_clipped_faces_and_excludes_cut_walls():
    original = trimesh.creation.box(extents=[2., 2., 2.])
    half = trimesh.creation.box(extents=[1., 2., 2.])
    half.apply_translation([.5, 0, 0])
    colors = np.zeros(len(half.faces), dtype=int)
    colors[half.face_normals[:, 2] > 0] = 1
    slots = np.zeros(len(original.faces), dtype=int)
    wrong, area = exterior_areas(original, cKDTree(original.triangles_center), slots, half, colors)
    assert (wrong, area) == pytest.approx((2., 12.))
    record = dict(mesh=half, face_color_indices=colors, part_id="half")
    with pytest.raises(AssertionError):
        check_paint(original, [(0, None, None)] * len(slots), [record])


def test_wraparound_band_leaves_the_host_rim_intact():
    original = trimesh.creation.icosphere(subdivisions=4, radius=12.)
    x, y, z = original.triangles_center.T
    band = (np.abs(np.arctan2(y, x)) < np.deg2rad(300) / 2) & (np.abs(z) < 3.5)
    parts, palette, _ = split_solid(original, band, rectangular=False)
    assert len(parts) == 2
    piece = parts[palette.index(True)]
    wrong, area = exterior_areas(original, cKDTree(original.triangles_center), band,
                                 piece, np.ones(len(piece.faces), dtype=bool))
    assert wrong < 1.
    # Don't pass by shrinking away the wraparound portion.
    assert area - wrong > .75 * original.area_faces[band].sum()


@pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="full 3MF suite is opt-in")
@pytest.mark.parametrize("source", sources(), ids=lambda p: p.stem if isinstance(p, Path) else None)
def test_split_model(source, tmp_path):
    output = tmp_path / "assembly.3mf"
    command = [sys.executable, "-B", str(SKILL / "scripts/split_painted_3mf.py"),
               "--input", str(source), "--output", str(output)]
    result = subprocess.run(command, check=True, cwd=tmp_path, stdout=subprocess.PIPE)
    assert list(tmp_path.iterdir()) == [output]
    with zipfile.ZipFile(output) as archive:
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
        assert len(model.findall(f".//{CORE_NS}item")) == 1
        plan = json.loads(model.findtext(CORE_NS + "metadata[@name='split3mf:disassembly']"))
        count = len(model.findall(f".//{CORE_NS}component"))
        del model
    records = load_colored_mesh_objects_3mf(output)
    meshes = {p["part_id"]: p["mesh"] for p in records}
    assert count == len(meshes) == len(records) == json.loads(result.stdout)["part_count"] > 1
    assert all(m.is_volume and m.body_count == 1 for m in meshes.values())
    vertices, faces, tokens, settings = read_source_mesh(source)
    original = trimesh.Trimesh(vertices, faces, process=False)
    colors, _ = materials(tokens, settings)
    # Ignore sub-mm² specks, just as in production. Check slots, not RGB.
    areas = np.bincount([c[0] if c[0] is not None else len(colors) for c in colors], weights=original.area_faces)
    expected = set(np.flatnonzero(areas >= 1.)) - {len(colors)}
    actual = {i for rec in records for i in rec["face_color_indices"]}
    assert expected <= actual
    check_paint(original, colors, records)
    for part in records:
        if part["face_paint_color_tokens"]:
            assert all(t == vendor_paint_state_token(i+1) for t, i in
                       zip(part["face_paint_color_tokens"], part["face_color_indices"]))
    assert .95 < sum(m.volume for m in meshes.values()) / original.volume <= 1
    bounds = np.stack([m.bounds for m in meshes.values()])
    np.testing.assert_allclose([bounds[:, 0].min(0), bounds[:, 1].max(0)], original.bounds, atol=1.)
    check_assembly(meshes, plan["cuts"])
