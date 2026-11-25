"""Source silhouette evidence for motion through an image edge while still visible."""

import numpy as np


EDGES = {'left': (0, 0), 'right': (0, 1), 'top': (1, 0), 'bottom': (1, 1)}


def edge_coordinates(points, edge):
    """Use zero on the edge and positive coordinates inside the frame."""
    axis, reverse = EDGES[edge]
    value = np.asarray(points)[..., axis]
    return 1. - value if reverse else value


def crop_spans(masks):
    """Find sustained, directional edge contact in a positive instance track."""
    height, width = masks.shape[1:]
    centroids = np.full((len(masks),2), np.nan)
    extent = {side: np.zeros(len(masks)) for side in EDGES}
    contacts = {side: np.zeros(len(masks), bool) for side in EDGES}
    for t, image in enumerate(masks):
        y,x = np.nonzero(image)
        if len(x) < 12:
            continue
        uv = (np.column_stack((x,y))+.5) / [width,height]
        centroids[t] = uv.mean(0)
        for side, (axis, _) in EDGES.items():
            inward = edge_coordinates(uv, side)
            dimension = (width,height)[axis]
            boundary = inward <= .51/dimension
            edge_length = (height,width)[axis]
            contacts[side][t] = np.count_nonzero(boundary) >= max(3, round(edge_length*.01))
            if contacts[side][t]:
                extent[side][t] = np.quantile(inward, .98)
    spans = []
    for side, contact in contacts.items():
        times = np.flatnonzero(contact)
        for run in np.split(times, np.flatnonzero(np.diff(times)>1)+1):
            if len(run) < 3:
                continue
            start, end = int(run[0]), int(run[-1])
            axis = edge_coordinates(centroids, side)
            def motion(before, after):
                if not np.isfinite(before).any() or not np.isfinite(after).any():
                    return 0.
                return float(np.nanmedian(before) - np.nanmedian(after))
            exit_amount = motion(axis[max(0,start-4):start], axis[run[:3]])
            entry_amount = motion(axis[end+1:end+5], axis[run[-3:]])
            evidence = 'The moving source silhouette sustains contact with the image boundary.'
            if max(exit_amount, entry_amount) < .04:
                continue
            spans.append(dict(side=side, direction='exit' if exit_amount >= entry_amount else 'entry',
                              frames=[start,end], evidence=evidence,
                              samples=[dict(frame=int(t), inward_extent=float(extent[side][t])) for t in run]))
    return spans


def validate_crop(span, n, shown):
    start, end = span['frames']
    samples = span['samples']
    if (span.get('side') not in EDGES or span.get('direction') not in ('entry','exit')
            or not span.get('evidence') or type(start) is not int or type(end) is not int
            or not 0 <= start < end < n or not shown[start:end+1].all()
            or [row['frame'] for row in samples] != list(range(start,end+1))
            or any(not 0 < row['inward_extent'] <= 1 for row in samples)):
        raise ValueError('Continuous crop needs contiguous visible source samples at an image edge')


def project_points(bundle, vertices, frame):
    camera = bundle['c2w'][frame]
    points = (vertices-camera[:3,3]) @ camera[:3,:3]
    projected = points @ bundle['K'][frame].T
    height,width = bundle['depth'].shape[1:]
    return (projected[..., :2]/projected[..., 2:].clip(1e-5)+.5)/[width,height], points[...,2]


def projected_edges(bundle, vertices, frame, edge):
    uv, depth = project_points(bundle, vertices, frame)
    inside = edge_coordinates(uv,edge)
    return inside.min(axis=-1), inside.max(axis=-1), (depth>0).all(axis=-1)


def visible_station_costs(bundle, vertices, tracks, frames, costs):
    """Keep measured visible stations as guides when retiming a crop."""
    used = set()
    for key in tracks:
        t = key['frame']
        if t not in frames:
            continue
        rings = vertices.reshape(len(vertices),-1,4,3).mean(axis=2)
        index = np.clip(np.asarray(key['stations']),0,1)*(rings.shape[1]-1)
        low = index.astype(int)
        strength = (index-low)[None,:,None]
        samples = (1-strength)*rings[:,low] + strength*rings[:,np.minimum(low+1,rings.shape[1]-1)]
        uv, depth = project_points(bundle,samples,t)
        distance = np.linalg.norm(uv-np.asarray(key['points']),axis=-1)
        costs[t] += 2*np.mean(np.minimum(distance,.35)+.10*(depth<=0),axis=-1)
        used.add(t)
    return sorted(used)


def projection_costs(bundle, vertices, spans):
    """Project before viewport clipping so the crop can constrain the sweep's pose."""
    penalties = np.zeros((len(bundle['c2w']),len(vertices)))
    allowed = np.ones_like(penalties, dtype=bool)
    frames = set()
    for span in spans:
        side = span['side']
        axis, _ = EDGES[side]
        height,width = bundle['depth'].shape[1:]
        tolerance = 2/(width,height)[axis]
        for sample in span['samples']:
            t = sample['frame']
            source_extent = sample['inward_extent']
            near, far, in_front = projected_edges(bundle,vertices,t,side)
            # Require partial occupancy, and use the visible extent to choose the
            # amount that leaves the image without assuming a hidden landmark.
            errors = np.maximum(near,0) + np.maximum(-far,0)
            penalties[t] += 8*errors + 3*abs(far-source_extent)
            allowed[t] &= (near<=tolerance) & (far>tolerance) & in_front
            frames.add(t)
    return penalties, allowed, sorted(frames)
