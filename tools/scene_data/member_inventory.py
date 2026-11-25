"""Enumerate repeated physical members independently of template slots."""
from collections import defaultdict

import cv2
import numpy as np

from scene_baseline.storage import write_json
from tools.scene_data.vlm_client import chat_json, image_part, text_part, usage

PROMPT = """Look for the described repeated static structure in the source views.
List every distinguishable physical member you can see in this group, including partial
members. Follow the same physical member across views with the same integer track ID.
Use one observation per track and frame. Reject visually similar background lines that
are not part of this structure. Do not infer hidden members or a regular spacing or count.
Coordinates are normalized to each entire image, with origin at the upper left.
Return JSON {"observations":[{"frame":0,"track":1,"axis":[[x,y],[x,y]],
"top":[x,y],"bottom":[x,y],"evidence":"how it is identifiable as part of this group"}]}.
The axis is a continuously visible centerline, upper point first. Only label top or bottom
if the physical end is actually visible. Points at a crop edge, painted band or occlusion
are not physical ends. Omit unknown marks. Omit ambiguous identity rather than switching IDs."""


def inventory_frames(tracks, occupied, limit=4, *, interaction_frames=(), focus_budget=3):
    """Pick separated views with visible structure, without showing slot locations."""
    from tools.scene_data.inspect_members import segment

    scores = {}
    for key, rows in tracks.items():
        frame = int(key)
        h, w = occupied[frame].shape
        visible = 0.
        for row in rows:
            axis = segment(row["polygon"]) * [w, h]
            samples = np.linspace(*axis, 24)
            inside = ((samples >= 0) & (samples < [w, h])).all(axis=1)
            x, y = samples[inside].astype(int).T
            visible += np.count_nonzero(~occupied[frame, y, x]) * np.linalg.norm(axis[1]-axis[0])
        if visible > 0:
            scores[frame] = visible
    selected = []
    span = max(max(scores)-min(scores), 1) if scores else 1
    while scores and len(selected) < limit:
        frame = max(scores, key=lambda t: scores[t] * (
            1 + 2 * min((abs(t-s) for s in selected), default=0) / span))
        selected.append(frame)
        del scores[frame]

    # A named interaction is a source-frame cue even where extrapolated strips
    # are absent. Keep the original overview views for identity association.
    focus = {t for t in interaction_frames if type(t) is int and 0 <= t < len(occupied)} - set(selected)
    for _ in range(focus_budget):
        if not focus:
            break
        distance = lambda t: min((abs(t-other) for other in selected), default=len(occupied))
        frame = max(focus, key=lambda t: (distance(t), -t))
        if distance(frame) < max(2, round(.04 * len(occupied))):
            break
        selected.append(frame)
        focus.remove(frame)
    return sorted(selected)


def collect(spec, tracks, image, occupied, out, *, frames=None):
    from tools.scene_data.inspect_members import normalize

    h, w = occupied.shape[1:]
    frames = inventory_frames(tracks, occupied) if frames is None else frames
    if len(frames) < 2:
        return [], {}
    parts = [text_part(dict(structure=spec["entity"], description=spec["evidence"]))]
    images = {}
    for frame in frames:
        source = image(frame)
        images[frame] = source
        scale = min(1., 1280 / max(w, h))
        panel = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            parts.extend([text_part(dict(frame=frame)), image_part(jpeg.tobytes())])
    raw, value = chat_json(PROMPT, parts)
    write_json(out / f'{spec["entity"]}_inventory_response.json', raw)
    rows = value.get("observations")
    if not isinstance(rows, list):
        return [], usage(raw)
    unique = {}
    repeated = set()
    for row in rows:
        if not isinstance(row, dict) or type(row.get("frame")) is not int or type(row.get("track")) is not int:
            continue
        frame, track = row["frame"], row["track"]
        if frame not in images or not 1 <= track <= 128:
            continue
        axis = row.get("axis")
        if not isinstance(axis, list) or len(axis) != 2 or any(
                not isinstance(p, list) or len(p) != 2 or any(
                    type(v) not in (int, float) or not 0 <= v <= 1 for v in p) for p in axis):
            continue
        guide = np.asarray(axis) * [w, h]
        if guide[1, 1] - guide[0, 1] < 10:
            continue
        key = (track, frame)
        if key in unique:
            repeated.add(key)
            continue
        view = dict(frame=frame, member=f"track_{track}", axis=guide,
                    lo=np.array([0, 0]), hi=np.array([w, h]), pad=max(7., .02*w))
        result = normalize(row, view, images[frame], occupied[frame])
        if result:
            unique[key] = result
    observations = defaultdict(list)
    for (track, frame), row in unique.items():
        if (track, frame) not in repeated:
            observations[track].append(row)
    return [row for track in observations.values() if len(track) >= 2 for row in track], usage(raw)
