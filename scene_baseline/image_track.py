"""Source-visible image position and extent constraints for nominated actions."""

import numpy as np


def observed_box(mask):
    y, x = np.nonzero(mask)
    if len(x) < 8:
        return None
    return np.array([[x.min(), y.min()], [x.max() + 1, y.max() + 1]])


def validate_tracks(tracks, n, shown):
    identifiers = set()
    for track in tracks:
        actions = track['action_ids']
        samples = track['samples']
        frames = [item['frame'] for item in samples]
        if (not isinstance(actions, list) or len(actions) != 1 or not isinstance(actions[0], str)
                or actions[0] in identifiers or not track.get('evidence')
                or not isinstance(track['measures'], list) or not track['measures']
                or any(k not in ('position', 'extent') for k in track['measures'])
                or len(frames) < 3 or frames != sorted(set(frames))
                or any(type(t) is not int or not 0 <= t < n or not shown[t] for t in frames)
                or track['frames'] != [frames[0], frames[-1]]):
            raise ValueError('Image track must bind visible evidence spanning one action')
        identifiers.add(actions[0])
        for sample in samples:
            uv = np.asarray(sample['box'], float)
            if (uv.shape != (4,) or not np.all((uv >= 0) & (uv <= 1)) or not np.all(uv[2:] > uv[:2])):
                raise ValueError('Invalid visible image-track box')


def review_track(track, masks, image_wh):
    """Compare per-frame occupancy and changes on successive source samples."""
    measures = track['measures']
    results, changes = [], []
    previous = None
    for row in track['samples']:
        frame = row['frame']
        source = np.asarray(row['box']).reshape(2, 2) * image_wh
        generated = observed_box(masks[frame])
        result = dict(frame=frame, source_box=row['box'], matches=False)
        results.append(result)
        if generated is None:
            previous = None
            continue
        source_extent, fitted_extent = source[1] - source[0], generated[1] - generated[0]
        source_center, fitted_center = source.mean(0), generated.mean(0)
        position_error = abs(source_center - fitted_center)
        extent_error = abs(source_extent - fitted_extent)
        tolerance = np.maximum(2., .20 * source_extent)
        result.update(rendered_box=(generated / image_wh).ravel().tolist(),
                      position_error_px=position_error.tolist(), extent_error_px=extent_error.tolist())
        result['matches'] = bool(('position' not in measures or np.all(position_error <= tolerance))
                                 and ('extent' not in measures or np.all(extent_error <= tolerance)))
        current = dict(position=(source_center, fitted_center), extent=(source_extent, fitted_extent))
        if previous is not None:
            first, old, prior_extent = previous
            differences = {}
            for name in measures:
                actual, predicted = np.asarray(current[name]) - np.asarray(old[name])
                error = abs(actual - predicted)
                difference_tolerance = np.maximum.reduce(
                    [np.full(2, 2.), .28 * abs(actual), .12 * np.minimum(source_extent, prior_extent)])
                differences[name] = dict(source_delta_px=actual.tolist(), rendered_delta_px=predicted.tolist(),
                                         matches=bool(np.all(error <= difference_tolerance)))
            changes.append(dict(frames=[first, frame], measures=differences,
                                matches=all(val['matches'] for val in differences.values())))
        previous = (frame, current, source_extent)
    return results, changes
