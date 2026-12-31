"""Split a closed painted source by directional cuts, without remeshing its exterior."""

from collections import Counter

import manifold3d as md
import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import trimesh

from .common import decode_vendor_paint_tree, vendor_paint_state_token
from .solid_joints import add_rectangular_joints


class UnsafeCut(ValueError):
    """A cut would create empty, detached or impractically small material."""


def dominant_color(token):
    """Use area, not leaf count: a two-edge split has one half and two quarters."""
    areas = Counter()

    def collect(node, weight):
        if not node.children:
            areas[node.state] += weight
            return
        weights = (.25, .25, .5) if node.split_sides == 2 else [1 / len(node.children)] * len(node.children)
        for child, fraction in zip(node.children, weights):
            collect(child, weight * fraction)

    collect(decode_vendor_paint_tree(token), 1.)
    return vendor_paint_state_token(areas.most_common(1)[0][0])


def regions(mesh, colors, min_area):
    if len(colors) != len(mesh.faces):
        raise ValueError("One paint label per triangle is required")
    material_ids = {color: i for i, color in enumerate(dict.fromkeys(colors))}
    ids = np.array([material_ids[c] for c in colors])
    adj = mesh.face_adjacency
    same = ids[adj[:, 0]] == ids[adj[:, 1]]
    groups = trimesh.graph.connected_components(adj[same], nodes=np.arange(len(ids)), engine="scipy")
    areas = mesh.area_faces
    # Ignore isolated flecks of a widely used material, but preserve a
    # small marking when it accounts for a substantial share of its color.
    totals = np.bincount(ids, weights=areas)
    threshold = np.maximum(min_area, np.minimum(5 * min_area, totals * .1))
    groups = sorted((g for g in groups if areas[g].sum() >= threshold[ids[g[0]]]),
                    key=lambda g: -areas[g].sum())
    if len(groups) < 2:
        raise ValueError("Need at least two printable paint regions")
    labels = np.full(len(colors), -1, dtype=int)
    for index, group in enumerate(groups):
        labels[group] = index
    # Keep all original triangles. A paint speck must never punch a hole.
    noise = labels < 0
    if noise.any():
        centers = mesh.triangles_center
        nearest = cKDTree(centers[~noise]).query(centers[noise])[1]
        labels[noise] = labels[~noise][nearest]
    pairs = labels[mesh.face_adjacency]
    graph = nx.Graph()
    border = pairs[:, 0] != pairs[:, 1]
    edges, inverse = np.unique(np.sort(pairs[border]), axis=0, return_inverse=True)
    a, b = mesh.face_adjacency_edges[border].T
    lengths = np.linalg.norm(mesh.vertices[a] - mesh.vertices[b], axis=1)
    weights = np.bincount(inverse.ravel(), weights=lengths)
    graph.add_weighted_edges_from(zip(*edges.T.tolist(), weights))
    nx.set_node_attributes(graph, dict(enumerate(np.bincount(labels, weights=areas))), 'area')
    if len(graph) != len(groups) or not nx.is_connected(graph):
        raise ValueError("Paint regions must belong to one edge-connected surface")
    return labels, graph, [colors[group[0]] for group in groups]


def first_cut(graph):
    """Prefer a short seam that separates two substantial subassemblies."""
    areas = nx.get_node_attributes(graph, 'area')
    total = sum(areas.values())
    best, root, child = 0, max(graph, key=lambda i: (graph.degree[i], -i)), None
    for a, b in nx.bridges(graph):
        side = nx.node_connected_component(nx.restricted_view(graph, [], [(a, b)]), a)
        area = sum(areas[i] for i in side)
        smaller = min(area, total - area)
        score = smaller / graph[a][b]['weight']
        if smaller >= .2 * total and score > best:
            best = score
            root, child = sorted((a, b), key=lambda i: (-graph.degree[i], i))
    return root, child


def partitions(graph, root, first=None):
    """Detach a branch with its dependants. In a cycle, cut only what detaches."""
    # Clear peripheral details before cutting across a junction.
    neighbors = set(graph[root])
    order = sorted(neighbors, key=lambda i: (i != first, len(neighbors.intersection(graph[i])), i))
    graph = graph.copy()
    for child in order:
        if child not in graph:
            continue
        rest = nx.node_connected_component(nx.restricted_view(graph, [child], []), root)
        # Adjacent colors of a small inlay need a common backing.
        if neighbors.intersection(graph[child]):
            cluster = nx.node_connected_component(nx.restricted_view(graph, [root], []), child)
            if sum(graph.nodes[i]['area'] for i in cluster) < .05 * graph.nodes[root]['area']:
                rest -= cluster
        branch = graph.subgraph(set(graph) - rest).copy()
        yield child, branch, rest
        graph.remove_nodes_from(branch)


def pull_direction(mesh, positive, negative, seam, moving, mean_normal):
    """Rank sampled directions, then refine wrapped seams using projected vertices."""
    def sample(mask):
        ids = np.flatnonzero(mask)
        cumulative = np.cumsum(mesh.area_faces[ids])
        count = min(len(ids), 30000, max(1, int(cumulative[-1] * 2)))
        positions = np.linspace(0, cumulative[-1], count)
        return mesh.triangles_center[ids[np.searchsorted(cumulative, positions)]]

    front, back = sample(positive), sample(negative)
    pitch = max(1.3, np.linalg.norm(mesh.extents) / 320)

    def cost(direction, fine=False):
        rotation = trimesh.geometry.align_vectors(direction, [0, 0, 1])[:3, :3]
        p = front @ rotation.T / pitch
        q = back @ rotation.T / pitch
        origin = p.min(axis=0) - 3
        shape = np.ceil(np.ptp(p[:, :2], axis=0) + 7).astype(int)
        depths = np.full(shape, -np.inf)
        indices = np.clip((q - origin)[:, :2].astype(int), 0, shape - 1)
        np.maximum.at(depths, tuple(indices.T), q[:, 2])
        cells = tuple((p - origin)[:, :2].astype(int).T)
        if fine:
            underside = np.full(shape, -np.inf)
            np.maximum.at(underside, cells, -p[:, 2])
            overlap = np.maximum(0, depths + underside)
            return np.count_nonzero(overlap) + pitch * overlap.sum()
        nearby = ndimage.maximum_filter(depths, 3)[cells]
        return np.clip(nearby - p[:, 2], 0, 15).sum()

    direction = min(trimesh.creation.icosphere(subdivisions=2).vertices, key=cost)
    # A seam spanning the pull depth can wrap around both sides of a limb.
    # Refine only these cuts, down to one extrusion width in projection.
    wrapped = (direction @ mean_normal < .3 and
               np.ptp(seam @ direction) >= np.ptp(moving @ direction) - 1.2)
    if wrapped:
        front, back = moving, mesh.vertices[np.unique(mesh.faces[negative])]
        pitch = max(.4, np.linalg.norm(mesh.extents) / 640)
        for delta in (.08, .04, .02):
            u, v = trimesh.geometry.align_vectors(direction, [0, 0, 1])[:2, :3] * delta
            axes = [direction + i*u + j*v for i in (-1, 0, 1) for j in (-1, 0, 1)]
            direction = min(trimesh.unitize(axes), key=lambda axis: cost(axis, fine=True))
    return direction, wrapped


def height_tool(height, origin, step, top):
    """Close a regular triangulated floor with perimeter walls and a flat lid."""
    x, y = np.indices(height.shape)
    floor = np.column_stack((origin[0] + x.ravel()*step, origin[1] + y.ravel()*step, height.ravel()))
    grid = np.arange(len(floor)).reshape(height.shape)
    a = grid[:-1, :-1].ravel()
    b = a + height.shape[1]
    rim = np.r_[grid[:-1, 0], grid[-1, :-1], grid[:0:-1, -1], grid[0, :0:-1]]
    lid = floor[rim].copy()
    lid[:, 2] = top
    upper = np.arange(len(rim)) + len(floor)
    nxt = np.roll(upper, -1)
    faces = np.vstack([
        np.column_stack((a, b+1, b)), np.column_stack((a, a+1, b+1)),
        np.column_stack((rim, np.roll(rim, -1), nxt)), np.column_stack((rim, nxt, upper)),
        np.column_stack((upper, nxt, np.full_like(upper, len(floor)+len(lid)))),
    ])
    return md.Manifold(md.Mesh64(np.vstack((floor, lid, lid.mean(axis=0))), faces.astype(np.uint64)))


def curved_tools(vertices, front, back, seam, clearance, protect=None, relief=False, *, wrapped=False, larger_front=False):
    # One height per projected position guarantees a straight withdrawal path.
    moving = vertices[np.unique(front)]
    target = moving[:, :2]
    span = np.ptp(target, axis=0).max()
    # Resolve small seams down to one extrusion width. On a retry, bridge
    # narrow folds with the regular two-width grid.
    pitch = np.clip(span / 48, .4, .8) if protect is None else .8
    step = max(.4 if relief or wrapped else pitch, span / 400)
    origin = target.min(axis=0) - 6*step
    shape = np.ceil(np.ptp(target, axis=0) / step + 13).astype(int)
    overlaps = ((vertices[:, :2] >= origin) & (vertices[:, :2] <= origin + shape*step)).all(axis=1)
    back = back[overlaps[back].any(axis=1)]

    def index(points):
        return tuple(np.clip(np.rint((points[:, :2] - origin)/step).astype(int), 0, shape-1).T)

    def envelope(faces, corners, sign):
        tri = vertices[faces]
        depth = np.full(shape, -np.inf)
        midpoints = ((tri + np.roll(tri, 1, axis=1))/2).reshape(-1, 3)
        samples = corners, tri.mean(axis=1), midpoints
        for points in samples:
            np.maximum.at(depth, index(points), sign*points[:, 2])
        return sign * depth, np.vstack(samples) if wrapped else corners

    lower, fixed = envelope(back, vertices[np.unique(back)], 1)
    upper, moving = envelope(front, moving, -1)
    lower = ndimage.maximum_filter(lower, 3)
    upper = ndimage.minimum_filter(upper, 3)
    pins = index(seam)
    height = np.full(shape, np.nan)
    height[pins] = seam[:, 2]
    nearest = ndimage.distance_transform_edt(np.isnan(height), return_distances=False, return_indices=True)
    height = ndimage.gaussian_filter(height[tuple(nearest)], 3/step)
    # Reserve 1.2 mm (three 0.4 mm extrusion widths) on either side where
    # possible. Resolve conflicting depth bounds at their midpoint.
    margin = 1.2
    conflict = lower + 2*margin > upper
    midpoint = (lower[conflict] + upper[conflict]) / 2
    if protect is not None:
        occluded = lower[conflict] - upper[conflict] > 2*margin
        bound = upper[conflict] - margin if protect else lower[conflict] + margin
        midpoint[occluded] = bound[occluded]
    for radius in (2, 1.5, 1, .8, .6):
        height = np.clip(height, lower+margin, upper-margin)
        height[conflict] = midpoint
        height = ndimage.gaussian_filter(height, radius/step)
        height[pins] = seam[:, 2]
    height = ndimage.gaussian_filter(height, 1 if relief else 1/step)
    # Steep pull surfaces skim the shell and leave fragile lips. Let the
    # removable part take up to one grid cell more material there.
    slope = np.hypot(*np.gradient(height, step))
    height -= np.clip((slope - .7)*.5, 0, .8)

    # Evaluate errors at the original surface positions, not rounded grid
    # corners. Only samples within reach of the cut can constrain the fit.
    reach = np.ptp(seam[:, 2]) if wrapped else margin

    def samples(points, sign):
        uv = (points[:, :2] - origin).T / step
        depth = points[:, 2]
        surface = ndimage.map_coordinates(height, uv, order=1, mode="nearest")
        near = sign * (depth - surface) > -reach
        return uv[:, near], depth[near], index(points[near]), sign

    def correction(uv, depth, cells, sign, surface):
        dz = depth - ndimage.map_coordinates(surface, uv, order=1, mode="nearest")
        error = np.zeros_like(height)
        np.maximum.at(error, cells, sign * dz)
        return sign * error

    # At an undercut, keep a small detail from taking a lip off the larger
    # surface, regardless of which side moves during assembly.
    primary, secondary = samples(fixed, 1), samples(moving, -1)
    if larger_front:
        primary, secondary = secondary, primary
    floor, ceiling = height - reach, height + reach
    sign = primary[-1]
    for _ in range(6):
        first, second = correction(*primary, height), correction(*secondary, height)
        if wrapped:
            # Protect the host between samples on steep slopes. A small
            # displacement across the seam can require a large depth change.
            first = .5 * (first + sign * ndimage.maximum_filter(sign * first, 3))
            second *= .5
        # Spread the residual over neighboring cells while retaining broad folds.
        fit = np.clip(height + np.where(first != 0, first, second), floor, ceiling)
        height += 1.5 * ndimage.gaussian_filter(fit - height, .6/step)
    dx, dy = np.gradient(height, step)
    gap = clearance/2 * np.sqrt(1 + dx*dx + dy*dy)
    if wrapped:
        # Cover the last host samples still reaching past the clearance.
        residual = sign * correction(*primary, height + sign*gap)
        height += sign * ndimage.maximum_filter(residual, 3)
    top = max(vertices[:, 2].max(), (height+gap).max()) + 1
    return [height_tool(h, origin, step, top) for h in (height+gap, height-gap)]


def flat_tools(vertices, faces, depth, clearance, backing=None):
    """A printable flat back and perpendicular pocket walls for shallow relief."""
    tri = vertices[faces]
    join = md.JoinType.Round
    profile = md.CrossSection(tri[:, :, :2]).simplify(.08)
    profile = profile.offset(.18, join).offset(-.18, join).simplify(.06)
    floor = tri[:, :, 2].min() - depth
    gap = clearance/2
    insert, pocket = profile.offset(-gap, join), profile.offset(gap, join)
    if backing is not None:
        # Open the pocket through the rim wherever a thinner-than-one-line
        # wall would remain between adjacent colors of the same inlay.
        stock = backing.slice(floor)
        # Limit cleanup to the pocket edge. Slightly overlap the rim to
        # avoid coincident walls when exporting single-precision STL.
        outside = stock.offset(1., join) - stock.offset(-.025, join)
        opened = (pocket + outside).offset(.25, join).offset(-.25, join)
        pocket = (opened ^ pocket.offset(.5, join)).simplify(.02)
    top = vertices[:, 2].max() + 1
    return [mask.extrude(top-z).translate([0, 0, z])
            for mask, z in ((insert, floor+gap), (pocket, floor-gap))]


def main_component(solid):
    components = sorted(solid.decompose(), key=lambda m: -m.volume())
    if solid.status() != md.Error.NoError:
        raise ValueError(f"Solid operation failed ({solid.status()})")
    if not components or components[0].volume() <= 0:
        raise UnsafeCut(f"Empty directional cut ({solid.status()})")
    return components[0], sum(abs(m.volume()) for m in components[1:])


def separate(mesh, solid, positive, negative, clearance, layers, inlay_axis=None):
    front, back = mesh.faces[positive], mesh.faces[negative]
    boundary = np.intersect1d(front, back)
    seam = mesh.vertices[boundary]
    wrapped = False
    if inlay_axis is not None:
        direction, flat = inlay_axis, True
    else:
        _, _, axes = np.linalg.svd(seam - seam.mean(axis=0), full_matrices=False)
        normal = axes[-1]
        area = mesh.area_faces[positive]
        outward = area @ mesh.face_normals[positive]
        if normal @ outward < 0:
            normal = -normal
        moving = mesh.vertices[np.unique(front)]
        depth = np.ptp(moving @ normal)
        footprint = normal @ outward
        # A band wrapping a limb has little net projected area. A rounded
        # protrusion deeper than its equivalent attachment radius needs a
        # cut at the root: extruding its outline would plane off its sides.
        relief = depth < 8 and footprint > .3 * area.sum()
        flat = relief and np.pi * depth**2 <= footprint
        direction = normal
        if not relief:
            direction, wrapped = pull_direction(mesh, positive, negative, seam, moving, outward / area.sum())
    if wrapped:
        # A tiny triangle with all corners on the seam can pin a whole
        # fold to a paint spike. Ignore it only in the fit, never in the solid.
        on_seam = np.zeros(len(mesh.vertices), dtype=bool)
        on_seam[boundary] = True

        def supported(faces, areas):
            slivers = on_seam[faces].all(axis=1) & (areas < .5 * .2**2)
            return faces[~slivers]

        a, b = supported(front, area), supported(back, mesh.area_faces[negative])
        rim = np.intersect1d(a, b)
        if len(rim) >= 3:
            front, back, seam = a, b, mesh.vertices[rim]
    protect = None
    while True:
        rotation = trimesh.geometry.align_vectors(direction, [0, 0, 1])[:3, :3]
        vertices = mesh.vertices @ rotation.T
        transform = np.column_stack((rotation.T, np.zeros(3)))
        if flat:
            backing = solid.transform(np.column_stack((rotation, np.zeros(3)))) if inlay_axis is not None else None
            tools = flat_tools(vertices, front, 1.5 * layers, clearance, backing)
        else:
            tools = curved_tools(vertices, front, back, seam @ rotation.T, clearance, protect, relief,
                                 wrapped=wrapped and protect is None,
                                 larger_front=area.sum() > mesh.area_faces[negative].sum())
        small, large = [tool.transform(transform) for tool in tools]
        pieces, scraps = zip(main_component(solid ^ small), main_component(solid - large))
        waste = sum(scraps)
        if waste <= min(10, .05 * min(part.volume() for part in pieces)):
            break
        if flat or protect is not None:
            raise UnsafeCut(f"Directional cut leaves {waste:.1f} mm³ disconnected")
        # A folded lip can end up as islands on the other side. Retry once
        # with conflicting depths assigned to the side that owns the lip.
        protect = scraps[1] > scraps[0]
        # A twisted seam's fitted normal may run across the pull direction.
        if normal @ direction > .6:
            direction = normal
    return pieces, direction, flat, waste


def split_solid(mesh, colors, clearance=.2, min_area=1., *, rectangular=True):
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Solid splitting requires one closed, outward-oriented mesh")
    labels, graph, palette = regions(mesh, colors, min_area)
    source = md.Manifold(md.Mesh64(np.asarray(mesh.vertices).copy(), mesh.faces.astype(np.uint64)))
    parts, cuts = {}, []
    original = labels.copy()

    def visit(solid, group, root, first=None, inlay_axis=None):
        for child, branch, rest in partitions(group, root, first):
            positive = np.isin(labels, list(branch))
            negative = np.isin(labels, list(rest))
            # A tiny marking on an occluded surface can sweep up a distant
            # limb. Retain its paint if it cannot form a useful insert.
            area = sum(branch.nodes[i]['area'] for i in branch)
            try:
                (piece, remainder), axis, flat, waste = separate(
                    mesh, solid, positive, negative, clearance, 1 + nx.eccentricity(branch, child), inlay_axis)
                if piece.volume() < 1 or piece.volume() > area**1.5:
                    raise UnsafeCut("Cut volume is inconsistent with the painted area")
            except UnsafeCut:
                if area > min(100, .01 * mesh.area):
                    raise
                labels[positive] = root
                continue
            solid = remainder
            cuts.append(dict(moving=sorted(branch), fixed=sorted(rest), outward=axis.tolist(),
                             flat=bool(flat), discarded_mm3=waste))
            shared_rim = flat and len(set(group[root]).intersection(branch)) > 1
            visit(piece, branch, child, inlay_axis=axis if shared_rim else inlay_axis)
        # Older Manifold 3.x releases have no optional edge simplifier.
        if clearance and hasattr(solid, "simplify"):
            # Collapsing narrow edges can leave detached tetrahedra. Only
            # accept the simplified component if the loss is sub-extrusion.
            simplified, debris = main_component(solid.simplify(min(.005, clearance/10)))
            if debris < .01:
                solid = simplified
        result = solid.to_mesh64()
        item = trimesh.Trimesh(result.vert_properties[:, :3], result.tri_verts, process=False)
        if inlay_axis is not None:
            # Touching pocket edges can leave a zero-width fold. Weld its
            # vertices and remove BOTH coincident faces before STL rounding.
            item.merge_vertices(digits_vertex=5)
            # Retain thin triangles with distinct indices: dropping one opens a hole.
            faces = np.sort(item.faces, axis=1)
            _, ids, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
            item.update_faces((np.diff(faces, axis=1) > 0).all(axis=1) & (counts[ids.ravel()] == 1))
            item.remove_unreferenced_vertices()
        if not item.is_volume:
            raise ValueError(f"Invalid solid for region {root}")
        parts[root] = item

    visit(source, graph, *first_cut(graph))
    if not cuts:
        raise ValueError("No printable interface found")
    # Keep source region IDs throughout recursion, then drop merged leaves.
    for cut in cuts:
        for side in ('moving', 'fixed'):
            cut[side] = [i for i in cut[side] if i in parts]
    if rectangular:
        add_rectangular_joints(parts, cuts, clearance)
    if len(parts) < len(palette):
        restore_markings(mesh, original, labels, palette, parts)
    return parts, palette, cuts


def restore_markings(mesh, original, labels, palette, parts):
    """Transfer retained paint to matching exterior triangles, never the pocket."""
    marks = original != labels
    for host in np.unique(labels[marks]):
        target = parts[host]
        indices = np.flatnonzero(marks & (labels == host))
        centers = mesh.triangles_center[indices]
        tree = cKDTree(target.triangles_center)
        distance, faces = tree.query(centers, distance_upper_bound=.15)
        close = distance < .15
        src, dst = indices[close], faces[close]
        aligned = (mesh.face_normals[src] * target.face_normals[dst]).sum(axis=1) > .8
        target.metadata['markings'] = {int(j): palette[original[i]]
                                       for i, j in zip(src[aligned], dst[aligned])}
