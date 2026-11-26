"""Audit the source-visible facing of a rigid part with a canonical front."""
import numpy as np

FACINGS = {'front', 'side', 'rear'}


def validate_facing_tracks(tracks, n, shown):
    seen = set()
    for track in tracks:
        names = track['action_ids']
        samples = track['samples']
        frames = [s['frame'] for s in samples]
        if (not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str) or names[0] in seen
                or not track.get('evidence') or len(frames) < 3 or frames != sorted(set(frames))
                or any(type(t) is not int or not 0 <= t < n or not shown[t] for t in frames)
                or track['frames'] != [frames[0], frames[-1]]
                or any(s['facing'] not in FACINGS or not s.get('evidence') for s in samples)):
            raise ValueError('Facing track needs distinct visible source frames and a physical front')
        seen.add(names[0])


def review_facing_track(track, poses, cameras, axis, visible):
    """Use actual fitted rotations and perspective view directions."""
    coordinate = 'xyz'.index(axis[-1])
    sign = -1. if axis[0] == '-' else 1.
    rows = []
    for sample in track['samples']:
        t = sample['frame']
        view = cameras[t, :3, 3] - poses[t, :3, 3]
        length = float(np.linalg.norm(view))
        facing = float(sign * poses[t, :3, coordinate] @ view / length) if length > 1e-9 else None
        expected = sample['facing']
        agrees = (facing is not None and {'front': facing > .20, 'rear': facing < -.20,
                                          'side': abs(facing) <= .46}[expected])
        rows.append(dict(frame=t, source_facing=expected, facing_cosine=facing,
                         matches=bool(agrees and visible[t])))
    changes = []
    order = {'rear': -1, 'side': 0, 'front': 1}
    for previous, current in zip(rows, rows[1:]):
        change = order[current['source_facing']] - order[previous['source_facing']]
        if not change:
            continue
        left, right = previous['facing_cosine'], current['facing_cosine']
        delta = right - left if left is not None and right is not None else None
        changes.append(dict(frames=[previous['frame'], current['frame']], facing_change=delta,
                            matches=bool(delta is not None and np.sign(change) * delta >= .10)))
    return rows, changes
