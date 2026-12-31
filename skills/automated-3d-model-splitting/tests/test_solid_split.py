"""Directional cuts on synthetic geometry, independent of public golden models."""
from io import BytesIO
from pathlib import Path
import sys

import manifold3d as md
import networkx as nx
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from split3mf.solid_split import dominant_color, first_cut, partitions, regions, split_solid


def test_paint_area_not_leaf_count():
    # State 2 covers half plus one eighth. State 1 has three smaller leaves.
    assert dominant_color("4448381") == "8"
    assert dominant_color("0C") == "0C"


def test_cycle_then_nested_cuts():
    graph = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5)])
    cuts = [(set(branch), rest) for _, branch, rest in partitions(graph, 3)]
    assert cuts == [({0}, {1, 2, 3, 4, 5}), ({1, 2}, {3, 4, 5}), ({4, 5}, {3})]
    assert len(graph) == 6


def as_solid(mesh):
    return md.Manifold(md.Mesh64(mesh.vertices.copy(), mesh.faces.astype(np.uint64)))


def test_straight_assembly_with_inlay_and_wraparound():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=20)
    z = mesh.triangles_center[:, 2]
    colors = np.where(z < -4, "lower", np.where(z > 18, "cap", "body"))
    colors[0] = "speck"
    mesh.apply_transform(trimesh.transformations.rotation_matrix(.8, [2, 1, 0]))
    parts, palette, cuts = split_solid(mesh, colors)
    assert set(palette) == {"lower", "body", "cap"}
    assert len(parts) == 3 and all(m.is_volume and m.body_count == 1 for m in parts.values())
    assert .97 < sum(m.volume for m in parts.values())/mesh.volume < 1
    assert [cut["flat"] for cut in cuts] == [False, True]
    for cut in cuts:
        for i in cut["moving"]:
            for j in cut["fixed"]:
                a, b = as_solid(parts[i]), as_solid(parts[j])
                for step in (0, .5, 3, 12):
                    overlap = a.translate(np.array(cut["outward"]) * step) ^ b
                    assert overlap.status() == md.Error.NoError
                    assert overlap.is_empty()


def test_wavy_seam_keeps_exterior_faces_on_their_painted_side():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=10)
    x, y, z = mesh.triangles_center.T
    colors = z > 1.6 * np.sin(8 * np.arctan2(y, x))
    parts, palette, _ = split_solid(mesh, colors, rectangular=False)
    source = cKDTree(mesh.triangles_center)
    assert len(parts) == 2
    for i, part in parts.items():
        # Match uncut exterior triangles only. Exclude new interface walls.
        dist, index = source.query(part.triangles_center)
        exterior = dist < 1e-5
        assert part.area_faces[exterior].sum() > .9 * mesh.area_faces[colors == palette[i]].sum()
        assert part.area_faces[exterior & (colors[index] != palette[i])].sum() < 1

        # Inspect the cut itself, excluding its intentional corner at the shell.
        inside = np.linalg.norm(part.triangles_center, axis=1) < 9.9
        pairs = inside[part.face_adjacency].all(axis=1)
        angles = part.face_adjacency_angles[pairs]
        assert np.mean(angles > np.deg2rad(30)) < .01


def test_open_input_is_never_exported_as_solid():
    mesh = trimesh.creation.box()
    mesh.update_faces(np.arange(len(mesh.faces)-1))
    with pytest.raises(ValueError, match="closed"):
        split_solid(mesh, ["one"]*len(mesh.faces))


def test_short_neck_and_multicolor_inlay():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 40), (1, 2, 10), (2, 3, 30), (3, 4, 2)])
    nx.set_node_attributes(graph, dict(enumerate([500, 200, 100, 400, 5])), 'area')
    assert first_cut(graph) == (1, 2)

    inlay = nx.complete_graph(4)
    nx.set_node_attributes(inlay, dict(enumerate([1000, 15, 8, 3])), 'area')
    [(root, group, rest)] = partitions(inlay, 0)
    assert root == 1 and set(group) == {1, 2, 3} and rest == {0}
    assert [set(g) for _, g, _ in partitions(group, root)] == [{2}, {3}]


def test_small_marking_preserved_while_repeated_fleck_is_absorbed():
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=8)
    z = mesh.triangles_center[:, 2]
    colors = np.where(z > 0, 1, 0)
    colors[z.argmin()] = 1
    colors[z.argmax()] = 2
    labels, _, palette = regions(mesh, colors, 1.)
    assert sorted(palette) == [0, 1, 2]
    assert palette[labels[z.argmin()]] == 0 and palette[labels[z.argmax()]] == 2
    assert len(regions(mesh, colors, 0.)[2]) == 4


def test_adjacent_inlay_colors_share_insertion_axis():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=20)
    x, y, z = mesh.triangles_center.T
    colors = np.where(z < 19, 0, np.where(x < 0, 1, np.where(y < 0, 2, 3)))
    parts, palette, cuts = split_solid(mesh, colors)
    assert len(parts) == len(set(palette)) == 4
    assert all(part.is_volume and part.body_count == 1 for part in parts.values())
    assert len(cuts[0]['moving']) == 3
    assert all(cut['flat'] and np.allclose(cut['outward'], cuts[0]['outward']) for cut in cuts)
    for cut in cuts:
        for i in cut['moving']:
            for j in cut['fixed']:
                assert (as_solid(parts[i]) ^ as_solid(parts[j])).is_empty()
    for i in cuts[0]['moving']:
        item = parts[i].copy()
        item.apply_transform(trimesh.geometry.align_vectors(cuts[0]['outward'], [0, 0, 1]))
        item.apply_translation(-item.bounds.mean(axis=0))
        stl = trimesh.load(BytesIO(item.export(file_type="stl")), file_type="stl")
        assert stl.is_volume and stl.body_count == 1


def test_rounded_protrusion_keeps_its_widest_ring():
    # The widest ring is above the attachment, so an inset extrusion
    # narrows the exposed surface all the way around that ring.
    block = md.Manifold.cube([24, 24, 8]).translate([-12, -12, -8])
    knob = md.Manifold.sphere(4, 64).translate([0, 0, 1.2])
    raw = (block + knob).to_mesh64()
    mesh = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
    colors = np.where(mesh.triangles_center[:, 2] > 0, "knob", "block")
    rotation = trimesh.transformations.rotation_matrix(.7, [1, 2, 0])
    mesh.apply_transform(rotation)
    parts, palette, [cut] = split_solid(mesh, colors)
    assert not cut["flat"]
    tip = parts[palette.index("knob")]
    base = parts[palette.index("block")]
    assert tip.is_volume and base.is_volume
    assert (as_solid(tip) ^ as_solid(base)).is_empty()
    tip.apply_transform(np.linalg.inv(rotation))
    assert np.allclose(tip.extents[:2], [8, 8], atol=.04)


def joint_blocks(upper, lower, width=16):
    return {i: trimesh.creation.box([width, 12, height]).apply_translation(
        [0, 0, sign*(height/2 + .1)])
        for i, (sign, height) in enumerate(((1, upper), (-1, lower)))}


@pytest.mark.parametrize("lower,peg", [(7, 0), (2, 1)])
def test_rectangular_joint_guides_insertion_and_avoids_thin_wall(lower, peg):
    from split3mf.solid_joints import add_rectangular_joints
    parts = joint_blocks(7, lower)
    cut = dict(moving=[0], fixed=[1], flat=False, outward=[0, 0, 1])
    add_rectangular_joints(parts, [cut], .2)
    [joint] = cut["joints"]
    assert (joint['peg'], joint['socket']) == (peg, 1-peg)
    assert sorted(joint['size_mm']) == [4, 8]
    assert joint['end_gap_mm'] == pytest.approx(.3)
    assert np.max(np.abs(joint['tip_center'][:2])) <= .25
    assert all(m.is_volume and m.body_count == 1 for m in parts.values())
    upper, base = map(as_solid, parts.values())
    for height in (0, 1, 2, 3):
        assert (upper.translate([.15, -.15, height]) ^ base).is_empty()
    for offset in ([.3, 0, 0], [0, -.3, 0]):
        assert not (upper.translate(offset) ^ base).is_empty()


@pytest.mark.parametrize("depth,width,flat", [(2, 16, False), (7, 4, False), (7, 16, True)])
def test_rectangular_joint_skips_unsupported_cuts(depth, width, flat):
    from split3mf.solid_joints import add_rectangular_joints
    parts = joint_blocks(depth, depth, width)
    original = parts.copy()
    cut = dict(moving=[0], fixed=[1], flat=flat, outward=[0, 0, 1])
    add_rectangular_joints(parts, [cut], .2)
    assert "joints" not in cut
    assert parts == original


def test_distinct_contact_patches_share_one_insertion_axis():
    from split3mf.solid_joints import add_rectangular_joints

    # A single bridge touches the base twice. A third, independent foot
    # is part of the same moving group. The space below the span stays open.
    def box(x, z, width, height, depth):
        return md.Manifold.cube([width, height, depth], center=True).translate([x, 0, z])

    bridge = (box(-15, 3.1, 16, 12, 6) + box(0, 3.1, 8, 5, 6)
              + box(-7.5, 7, 20, 4, 3))
    raw = bridge.to_mesh64()
    parts = {0: trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False),
             1: trimesh.creation.box([9, 4, 5]).apply_translation([15, 0, 2.6]),
             2: trimesh.creation.box([52, 20, 12]).apply_translation([0, 0, -6.1])}
    for part in parts.values():
        part.apply_transform(trimesh.transformations.rotation_matrix(np.pi/4, [0, 0, 1]))
    cut = dict(moving=[0, 1], fixed=[2], outward=[0, 0, 1], flat=False)
    add_rectangular_joints(parts, [cut], .2)
    joints = cut['joints']
    assert sorted(j['peg'] for j in joints) == [0, 0, 1]
    assert all(j['socket'] == 2 and np.allclose(j['insertion'], [0, 0, -1]) for j in joints)
    assert max(j["size_mm"] for j in joints) == (8, 4)
    small = next(j for j in joints if j['peg'] == 1)
    assert small['size_mm'][0] < 8
    assert min(abs(v) for v in small['width_axis'][:2]) > .3
    assert all(p.is_volume and p.body_count == 1 for p in parts.values())
    base = as_solid(parts[2])
    for i in cut['moving']:
        for step in (0, 1, 3, 6):
            assert (as_solid(parts[i]).translate([0, 0, step]) ^ base).is_empty()


def test_unprintable_detail_retains_paint_without_a_phantom_part():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=12)
    z = mesh.triangles_center[:, 2]
    colors = np.where(z > 0, 1, 0)
    colors[z.argmax()] = 2
    parts, palette, [cut] = split_solid(mesh, colors, min_area=.1)
    assert set(cut['moving'] + cut['fixed']) == set(parts)
    assert len(parts) == 2
    host = parts[palette.index(1)]
    [(face, color)] = host.metadata['markings'].items()
    assert color == 2
    np.testing.assert_allclose(host.triangles_center[face], mesh.triangles_center[z.argmax()], atol=.15)
