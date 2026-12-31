"""Straight rectangular locating keys for the curved cuts of a solid split."""

from collections import defaultdict

import manifold3d as md
import numpy as np
from scipy import ndimage
import trimesh


# Rectangular aspect ratio and rim shrink with the available contact area.
_WIDTHS = (8., 6., 4.5, 3.2, 2.4)
_MIN_HEIGHT = 1.6
_WALL = 1.2
_BEVEL = .4


def _crossings(points, faces, shape):
    """Rasterize orthographic rays at grid nodes and retain entry/exit signs."""
    xy = points[faces, :2]
    lo = np.maximum(np.ceil(xy.min(axis=1)).astype(int), 0)
    hi = np.minimum(np.floor(xy.max(axis=1)).astype(int), np.array(shape)-1)
    size = np.maximum(hi + 1 - lo, 0)
    counts = size.prod(axis=1)
    ids = np.repeat(np.arange(len(faces)), counts)
    offsets = np.arange(len(ids)) - (np.cumsum(counts) - counts)[ids]
    x, y = np.divmod(offsets, size[ids, 1]) + lo[ids].T

    a, b, c = points[faces[ids]].transpose(1, 0, 2)
    u, v = b-a, c-a
    dx, dy = x-a[:, 0], y-a[:, 1]
    det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    with np.errstate(invalid='ignore', divide='ignore'):
        s = (dx*v[:, 1] - dy*v[:, 0]) / det
        t = (dy*u[:, 0] - dx*u[:, 1]) / det
        inside = (s >= 0) & (t >= 0) & (s+t <= 1) & (det != 0)
    z = a[inside, 2] + s[inside]*u[inside, 2] + t[inside]*v[inside, 2]
    return x[inside], y[inside], z, det[inside]


def _surface(group, sign, parts, axes, origin, shape, pitch):
    """First continuous material interval seen from the joint, in signed depth."""
    near = np.full(shape, np.inf)
    far = near.copy()
    owner = np.full(shape, -1)
    for i in group:
        mesh = parts[i]
        points = mesh.vertices @ axes.T
        points[:, :2] = (points[:, :2] - origin) / pitch
        x, y, z, det = _crossings(points, mesh.faces, shape)
        entry = det * sign < 0
        depth = np.full(shape, np.inf)
        np.minimum.at(depth, (x[entry], y[entry]), sign*z[entry])
        closer = depth < near
        near[closer], owner[closer] = depth[closer], i
        depth.fill(np.inf)
        np.minimum.at(depth, (x[~entry], y[~entry]), sign*z[~entry])
        far[closer] = depth[closer]
    return near, far, owner


def _contacts(moving, fixed, pitch, gap):
    """Separate disjoint patches even when both belong to the same pair."""
    a, end_a, i = moving
    b, end_b, j = fixed
    valid = (a+b < gap+.45) & np.isfinite(end_a) & np.isfinite(end_b)
    pairs = i * (j.max()+1) + j
    for key in np.unique(pairs[valid]):
        labels, _ = ndimage.label(valid & (pairs == key))
        floors = None
        for tag, box in enumerate(ndimage.find_objects(labels), 1):
            mask = labels[box] == tag
            if mask.sum()*pitch**2 < (_WIDTHS[-1]+2*gap)*(_MIN_HEIGHT+2*gap):
                continue
            dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * pitch
            xy = np.argwhere(dist >= _MIN_HEIGHT/2+gap+.35)
            if len(xy):
                # Bound the work on large patches. Prefer central sites on tied plateaus.
                score = dist[tuple(xy.T)] - 1e-6*np.linalg.norm(xy-xy.mean(0), axis=1)
                order = np.argsort(-score)
                step = max(1, int(np.sqrt(len(xy)/120)))
                _, first = np.unique(xy[order]//step, axis=0, return_index=True)
                take = order[np.sort(first)]
                sites = xy[take] + [s.start for s in box]
                if floors is None:
                    floors = [_floor_limit(side, tuple(sites[0]), pitch) for side in (moving, fixed)]
                yield labels == tag, sites, score[take], floors


def _floor_limit(side, index, pitch):
    """Reserve lateral stock around the pocket on its host, even for a narrow peg."""
    _, end, owner = side
    stocked = ndimage.distance_transform_edt(owner == owner[index])*pitch > _WALL
    return np.where(stocked, end, -np.inf)


def _placement(sides, valid, sites, distance, floors, pitch, gap):
    """Search in the interface plane, keeping the original translation axis."""
    (a, end_a, _), (b, end_b, _) = sides
    floor_a, floor_b = floors
    for width in _WIDTHS:
        height = max(_MIN_HEIGHT, round(width/2, 1))
        radius = np.array([width, height])/2 + gap
        margin = max(.35, .2*height)
        eligible = distance >= radius[1]+margin
        centers = sites[eligible]
        if not len(centers):
            continue
        n = int(np.linalg.norm(radius+margin)/pitch)+1
        offsets = (np.indices((2*n+1, 2*n+1)).reshape(2, -1)-n).T
        best = None
        for theta in np.arange(12)*np.pi/12:
            c, s = np.cos(theta), np.sin(theta)
            rotation = np.array([[c, s], [-s, c]])
            edge = (abs(offsets @ rotation.T)*pitch-radius).max(1)
            # Only raster lookups per candidate. Build solids for the winner alone.
            x, y = centers.T[:, :, None] + offsets[edge <= margin].T[:, None, :]
            fits = valid[x, y].all(1)
            if not fits.any():
                continue
            ids = centers[fits]
            ix = tuple(ids.T[:, :, None] + offsets[edge <= .4*pitch].T[:, None, :])
            top, bottom = a[ix].max(1), b[ix].max(1)
            spread = top + bottom
            for rev, (plug, slot, p, q) in enumerate(((top, bottom, end_a, floor_b),
                                                     (bottom, top, end_b, floor_a))):
                # Use the shallowest stock under the whole rim. Reserve the
                # end gap and half a grid step for variation between samples.
                available = q[x[fits], y[fits]].min(1) - slot - _WALL - gap - .1 - pitch/2
                depth = np.minimum(1+width/4, available)
                ok = (spread < 5.5) & (p[ix].min(1) > plug+.8) & (depth >= 1.5)
                if not ok.any():
                    continue
                score = np.where(ok, distance[eligible][fits] - 1.4*spread + depth - rev, -np.inf)
                k = score.argmax()
                if best is None or score[k] > best[0]:
                    best = (score[k], rev, ids[k], (width, height), -slot[k]-depth[k],
                            plug[k]+.5, rotation)
        if best is not None:
            return best


def _joints(parts, cut, gap):
    axes = trimesh.geometry.align_vectors(cut['outward'], [0, 0, 1])[:3, :3]
    groups = cut['moving'], cut['fixed']
    xy = [np.vstack([parts[i].vertices @ axes[:2].T for i in group]) for group in groups]
    lo = np.maximum(*(p.min(axis=0) for p in xy))
    span = np.minimum(*(p.max(axis=0) for p in xy)) - lo
    if span.min() < _MIN_HEIGHT + 2*gap:
        return
    pitch = max(.3, span.max()/480)
    pad = int(np.ceil((7+2*gap)/pitch))
    origin = lo + pitch/2 - pad*pitch
    shape = np.ceil(span/pitch - .5).astype(int) + 2*pad
    sides = [_surface(group, sign, parts, axes, origin, shape, pitch)
             for group, sign in zip(groups, (1, -1))]
    for contact in _contacts(*sides, pitch, gap):
        placement = _placement(sides, *contact, pitch, gap)
        if placement is None:
            continue
        _, reverse, index, size, tip, root, rotation = placement
        center = (origin + index*pitch) @ axes[:2]
        frame = axes.copy()
        frame[:2] = rotation @ axes[:2]
        pair = [int(side[2][tuple(index)]) for side in sides]
        if reverse:
            frame[1:] *= -1
            pair.reverse()
        yield _tools(*pair, frame, center, size, tip, root, gap)


def _tools(peg_id, socket_id, axes, center, size, tip, root, gap):
    transform = np.column_stack((axes.T, center))
    x, y = np.array(size)/2
    peg = md.Manifold.hull_points(np.array([
        [i*(x-inset), j*(y-inset), z] for i in (-1, 1) for j in (-1, 1)
        for inset, z in ((0, root), (0, tip+_BEVEL), (_BEVEL, tip))]))
    floor = tip - gap - .1
    socket = md.Manifold.cube([2*(x+gap), 2*(y+gap), root-floor]).translate([-x-gap, -y-gap, floor])
    info = dict(peg=peg_id, socket=socket_id, size_mm=size, side_gap_mm=gap,
                end_gap_mm=gap+.1, bevel_mm=_BEVEL, tip_center=(center+tip*axes[2]).tolist(),
                insertion=(-axes[2]).tolist(), width_axis=axes[0].tolist(), tool_length_mm=float(root-tip))
    return info, peg.transform(transform), socket.transform(transform)


def add_rectangular_joints(parts, cuts, clearance):
    """Plan after all cuts so another split cannot bisect a peg or its socket."""
    edits = defaultdict(list)
    for cut in cuts:
        if cut['flat']:
            continue
        for info, peg, socket in _joints(parts, cut, clearance):
            pair = [(info['peg'], True, peg), (info['socket'], False, socket)]
            # A thin intermediate piece can carry two pegs, but opposing holes
            # must leave a wall between them.
            if any(tool.min_gap(other, _WALL) < _WALL for i, add, tool in pair
                   for positive, other in edits.get(i, ()) if not (add and positive)):
                continue
            for i, add, tool in pair:
                edits[i].append((add, tool))
            cut.setdefault('joints', []).append(info)

    for i, operations in edits.items():
        item = parts[i]
        solid = md.Manifold(md.Mesh64(item.vertices.copy(), item.faces.astype(np.uint64)))
        for add, tool in operations:
            solid = solid + tool if add else solid - tool
        if solid.status() != md.Error.NoError or len(solid.decompose()) != 1:
            raise ValueError(f"Invalid rectangular joint on region {i}")
        raw = solid.to_mesh64()
        parts[i] = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
