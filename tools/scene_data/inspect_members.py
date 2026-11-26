"""Collect source-only evidence for underconstrained repeated structure members."""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scene_baseline.contracts import load_bundle
from scene_baseline.storage import new_run, read_json, reference, verify, write_json
from tools.scene_data.vlm_client import VLMRequestError, chat_json, image_part, text_part, usage

PROMPT = """Inspect static repeated objects using only the source crops. Each crop has an ID and a
dashed guide line with crosses across the member's approximate location. The guide can be shifted;
find the actual member nearest to it and keep its identity in views with the same member label.
Return JSON {"observations":[{"view":1, "axis":[[x,y],[x,y]], "bottom":[x,y],
"top":[x,y], "landmark":{"name":"short_semantic_name","point":[x,y]}, "evidence":"brief visual reason"}]}.
Use image-edge normalized coordinates relative to the entire displayed crop, top-left (0,0).
Report axis as two centerline points at the ends of one continuously visible segment, upper first.
Report bottom (actual contact/base) and top (actual physical end) independently, only when visible.
A crop edge, occlusion boundary, or the end of a painted band does not establish an actual end.
If an interior feature recurs at the same physical height across these members (e.g. a joint,
paint boundary or fitting), mark its centerline point. Use the same semantic name for corresponding
features and describe it. Prefer a distinctive internal feature over the background boundary.
Give only one landmark per view. Omit unknown fields and views where
the member identity is ambiguous, fully occluded or the guide points at no real member.
Do not estimate invisible points. Do not mark the colored guide as source evidence."""


def segment(polygon):
    quad = np.asarray(polygon, float)
    return np.array([quad[:2].mean(0), quad[2:].mean(0)])


def choose_views(frames, occupied, wh, c2w, referenced=(), budget=6):
    """Give the budget to weakly anchored members, favoring consequential views."""
    by_member = defaultdict(list)
    for frame, rows in frames.items():
        t = int(frame)
        axes = {row["id"]: segment(row["polygon"]) * wh for row in rows}
        for row in rows:
            name = row["id"]
            axis = axes[name]
            if np.linalg.norm(axis[1]-axis[0]) < 12:
                continue
            neighbors = sorted(abs(axis.mean(0)[0] - other.mean(0)[0])
                               for key, other in axes.items() if key != name)
            spacing = neighbors[0] if neighbors else wh[0]*.1
            # A source guide may be clipped or shifted. Leave room beyond its ends
            # and up to half the distance to the adjacent identities sideways.
            pad = max(7., min(spacing*.48, wh[0]*.12))
            samples = np.linspace(*axis, 24)
            x, y = np.clip(samples.astype(int), 0, wh-1).T
            free = float((~occupied[t, y, x]).mean())
            if free < .25:
                continue
            rank = free * np.linalg.norm(axis[1]-axis[0]) / wh[1]
            by_member[name].append(dict(frame=t, axis=axis, pad=pad, rank=rank,
                                        anchored=bool(row.get("observed_ends"))))
    named = set(referenced)
    ranked = sorted(by_member, key=lambda key: (
        sum(v["anchored"] for v in by_member[key]) >= 2, key not in named,
        sum(v["anchored"] for v in by_member[key]), -max(v["rank"] for v in by_member[key]), key))
    picked = {}
    for name in ranked:
        entries = by_member[name]
        if len(entries) < 2 or sum(entry["anchored"] for entry in entries) >= 2:
            continue
        earliest, latest = min(e["frame"] for e in entries), max(e["frame"] for e in entries)
        positions = c2w[:, :3, 3]
        camera_span = np.linalg.norm(np.ptp(positions, axis=0))
        chosen = []
        while entries and len(chosen) < 3:
            def utility(entry):
                if not chosen:
                    return entry["rank"]
                t = entry["frame"]
                spread = min(abs(t-row["frame"]) for row in chosen) / max(1, latest-earliest)
                baseline = min(np.linalg.norm(positions[t]-positions[row["frame"]]) for row in chosen)
                return entry["rank"] * (1 + spread + baseline / max(camera_span, 1e-8))
            entry = max(entries, key=utility)
            entries = [row for row in entries if row is not entry]
            chosen.append(entry)
        picked[name] = sorted(chosen, key=lambda row: row["frame"])
        if len(picked) == budget:
            break
    return picked


def crop_view(image, view):
    axis, pad = view["axis"], view["pad"]
    h, w = image.shape[:2]
    extent = [pad, max(14., .15*np.ptp(axis[:, 1]))]
    lo = np.maximum(np.floor(axis.min(0)-extent).astype(int), 0)
    hi = np.minimum(np.ceil(axis.max(0)+extent).astype(int), [w, h])
    crop = image[lo[1]:hi[1], lo[0]:hi[0]].copy()
    if min(crop.shape[:2]) < 3:
        return None
    # Put marks at the very top and bottom of a labeled gutter, leaving the
    # exact source crop available for coordinate validation.
    zoom = min(3., 720 / max(crop.shape[:2]))
    display = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    a, b = np.rint((axis-lo)*[display.shape[1]/crop.shape[1], display.shape[0]/crop.shape[0]]).astype(int)
    for center in (a, b):
        cv2.drawMarker(display, tuple(center), (255, 255, 0), cv2.MARKER_CROSS, 8, 1)
    for low in (.28, .48, .68):
        p, q = (np.rint(a+v*(b-a)).astype(int) for v in (low, low+.025))
        cv2.line(display, tuple(p), tuple(q), (255, 255, 0), 1)
    ok, jpeg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return (lo, hi, jpeg.tobytes()) if ok else None


def normalize(row, view, image, occupied):
    """Verify localization/visibility and snap a returned axis to source contrast."""
    if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
        return None
    lo, hi = view["lo"], view["hi"]
    h, w = image.shape[:2]
    wh = np.array([w, h])
    def xy(value):
        if (not isinstance(value, list) or len(value) != 2
                or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in value)):
            return None
        point = lo + np.asarray(value) * (hi-lo)
        x, y = np.clip(point.astype(int), 0, wh-1)
        return point if not occupied[y, x] else None
    raw = row.get("axis")
    if not isinstance(raw, list) or len(raw) != 2:
        return None
    a, b = map(xy, raw)
    if a is None or b is None or b[1]-a[1] < 10:
        return None
    direction = (b-a)/np.linalg.norm(b-a)
    guide = view["axis"]
    guide_direction = (guide[1]-guide[0])/np.linalg.norm(guide[1]-guide[0])
    if abs(direction @ guide_direction) < .9:
        return None
    normal = np.array([-direction[1], direction[0]])
    if np.any(abs((np.array([a,b])-guide[0]) @ np.array([-guide_direction[1], guide_direction[0]])) > view["pad"]):
        return None
    # Compare both sides of the proposed thin component. Correct small lateral
    # coordinate errors only when a source ridge is present in the visible pixels.
    samples = np.linspace(a, b, 22)[2:-2]
    search = min(8, max(2, round(view["pad"]*.7)))
    widths = np.arange(2, min(13, search+5))
    offsets = np.arange(-search, search+1)
    bands = offsets[:, None, None] + widths[None, :, None] * np.array([-1, 0, 1])
    probe = samples[None, None, None, :, :] + bands[..., None, None] * normal
    ix, iy = np.clip(np.rint(probe-.5).astype(int), 0, wh-1).transpose(4,0,1,2,3)
    intensity = image[iy, ix].astype(float)
    support = (~occupied[iy, ix]).all(axis=2)
    left, middle, right = intensity.transpose(2,0,1,3,4)
    contrast = np.minimum(np.linalg.norm(middle-left, axis=-1), np.linalg.norm(middle-right, axis=-1))
    score = (contrast*support).sum(-1) / np.maximum(1, support.sum(-1))
    score[support.mean(-1)<.6] = 0
    score -= abs(offsets[:, None])*.7 + widths[None, :]*.4
    i, _ = np.unravel_index(score.argmax(), score.shape)
    if score.max() < 9.:
        return None
    shift = offsets[i]*normal
    axis = np.clip(np.array([a,b])+shift, 0, wh)/wh
    result = dict(frame=view["frame"], member=view["member"], evidence=row["evidence"][:300],
                  axis=axis.tolist())
    for field in ("top", "bottom", "landmark"):
        value = row.get(field)
        name = value.get("name") if field == "landmark" and isinstance(value, dict) else None
        point = xy(value.get("point") if name else value)
        if point is None or any(point < 2) or any(point > wh-2):
            continue
        if abs((point-a) @ normal) > max(4., view["pad"]*.65):
            continue
        point -= ((point-a) @ normal) * normal
        point += shift
        x, y = np.clip(point.astype(int), 0, wh-1)
        if occupied[y, x] or any(point <= 0) or any(point >= wh):
            continue
        if field == "landmark":
            if isinstance(name, str) and 0 < len(name) <= 70:
                words = [word for word in re.findall(r"[a-z0-9]+", name.lower()) if word not in {"to", "the"}]
                if words:
                    result[field] = dict(name="_".join(words), point=(point/wh).tolist())
        else:
            along = (point-a) @ direction
            tolerance = max(7, .12*np.linalg.norm(b-a))
            if ((field == "top" and along <= tolerance)
                    or (field == "bottom" and along >= np.linalg.norm(b-a)-tolerance)):
                result[field] = (point/wh).tolist()
    return result


def foreground(selection, shape):
    occupied = np.zeros(shape, bool)
    for value in selection["selections"].values():
        if isinstance(value, dict):
            with np.load(verify(value["data"]), allow_pickle=False) as archive:
                occupied |= np.any(archive["masks"], axis=0)
    return occupied


def inspect(run, compiled, out, *, previous=None, focus=None):
    out = new_run(out)
    report = dict(status="no_repeated_structure", usage={}, targets={}, accepted={})
    structure_path = previous or compiled/"structure_hypotheses.json"
    spatial_path = compiled/"spatial_hypotheses.json"
    if not structure_path.is_file() or not spatial_path.is_file():
        write_json(out/"report.json", report)
        return
    structure, spatial = read_json(structure_path), read_json(spatial_path)
    _, arrays = load_bundle(run/"geometry/manifest.json")
    if (structure["geometry"] != reference(run/"geometry/manifest.json")
            or structure["source_video"] != reference(run/"rgb.mp4")):
        raise ValueError("Member inspection must use the compiled source")
    tracks = spatial.get("repeated_member_tracks", {})
    if not tracks:
        write_json(out/"report.json", report)
        return
    n, h, w = arrays["depth"].shape
    selection = read_json(compiled/"candidate_selection.json")
    occupied = foreground(selection, (n,h,w))
    from tools.scene_data.compile_hypotheses import selected_masks
    for eid, value in selection["selections"].items():
        if isinstance(value, str):
            mask = selected_masks(run, eid, [value], (n, h, w))
            if mask is not None:
                occupied |= mask
    rgb = np.load(run/"rgb.npy", mmap_mode="r")
    def image(t):
        source = rgb[int(arrays["frame_indices"][t])]
        if source.dtype != np.uint8:
            source = np.rint(np.clip(source, 0, 1)*255).astype(np.uint8)
        return cv2.warpPerspective(source[..., ::-1], arrays["original_to_model"][t], (w,h))
    referenced = defaultdict(set)
    interaction_frames = defaultdict(set)
    interactions = compiled/"interaction_hypotheses.json"
    if interactions.is_file():
        for group in read_json(interactions)["groups"]:
            for phase in group["phases"]:
                for relation in phase["relations"]:
                    for side in ("subject", "object"):
                        eid = relation[side]
                        if relation.get(side+"_part"):
                            referenced[eid].add(relation[side+"_part"])
                            if relation.get("basis") == "observed":
                                interaction_frames[eid].update(relation.get("evidence_frames", ()))
    from tools.scene_data.member_inventory import collect, inventory_frames

    focus_frames = defaultdict(set)
    if focus:
        for row in read_json(focus).get("structure_gaps", ()):
            if row["entity"] in tracks:
                focus_frames[row["entity"]].update(t for t in row["frames"] if type(t) is int and 0 <= t < n)
    report["status"] = "no_missing_members"
    for spec in structure["shapes"]:
        eid = spec["entity"]
        if eid not in tracks:
            continue
        choices = choose_views(tracks[eid], occupied, np.array([w,h]), arrays["c2w"], referenced[eid])
        report["targets"][eid] = {name: [v["frame"] for v in views] for name, views in choices.items()}
        overview = inventory_frames(tracks[eid], occupied)
        focused = inventory_frames(tracks[eid], occupied, interaction_frames=interaction_frames[eid])
        report.setdefault("additional_inventory_views", {})[eid] = sorted(set(focused) - set(overview))
        if previous and focused == overview:
            continue
        repair = sorted(focus_frames[eid])
        picks = np.linspace(0, len(repair)-1, min(3, len(repair))).round().astype(int)
        frames = sorted(set(repair[i] for i in picks) | set(focused if previous else overview))
        report.setdefault("inventory_views", {})[eid] = frames
        try:
            inventory, inventory_usage = collect(spec, tracks[eid], image, occupied, out, frames=frames)
        except (VLMRequestError, ValueError) as exc:
            inventory, inventory_usage = [], {}
            report.setdefault("failed_requests", []).append(
                dict(entity=eid, request="member_inventory", reason=type(exc).__name__))
        for key, value in inventory_usage.items():
            report["usage"][key] = report["usage"].get(key, 0) + value
        if inventory:
            spec["member_inventory"] = inventory
            report.setdefault("inventory", {})[eid] = inventory
        if previous:
            continue
        evidence, seen = [], {}
        names = list(choices)
        for start in range(0, len(names), 2):
            parts, views = [text_part({"structure": eid, "request": "Confirm only the pictured members."})], {}
            for member in names[start:start+2]:
                for view in choices[member]:
                    frame = view["frame"]
                    if frame not in seen:
                        seen[frame] = image(frame)
                    cropped = crop_view(seen[frame], view)
                    if cropped is None:
                        continue
                    key = len(views)+1
                    lo, hi, jpeg = cropped
                    path = out/f"{eid}_{start}_{key}.jpg"
                    path.write_bytes(jpeg)
                    views[key] = dict(view, lo=lo, hi=hi, member=member)
                    parts.extend([text_part(dict(view=key, member=member, frame=frame)),
                                  image_part(jpeg)])
            if not views:
                continue
            try:
                raw, response = chat_json(PROMPT, parts)
            except (VLMRequestError, ValueError) as exc:
                report.setdefault("failed_requests", []).append(dict(entity=eid, batch=start, reason=type(exc).__name__))
                continue
            write_json(out/f"{eid}_{start}_response.json", raw)
            for key, value in usage(raw).items():
                report["usage"][key] = report["usage"].get(key, 0)+value
            rows = response.get("observations")
            if not isinstance(rows, list):
                continue
            returned = set()
            for row in rows:
                if not isinstance(row, dict) or type(row.get("view")) is not int:
                    continue
                key = row["view"]
                if key not in views or key in returned:
                    continue
                view = views[key]
                frame = view["frame"]
                result = normalize(row, view, seen[frame], occupied[frame])
                if result:
                    evidence.append(result)
                    returned.add(key)
        if evidence:
            from scene_baseline.member_geometry import validate_members

            retained = []
            for frame, rows in tracks[eid].items():
                for row in rows:
                    witness = row.get("observed_ends")
                    if witness:
                        retained.append(dict(frame=int(frame), member=row["id"], axis=[witness["top"], witness["bottom"]],
                                             **witness))
            if retained:
                spec["retained_member_evidence"] = retained

            spec["member_evidence"] = evidence
            validate_members(spec, n)
            validate_members(spec, n, "retained_member_evidence")
            report["accepted"][eid] = [{k: v for k,v in row.items() if k != "evidence"} for row in evidence]
    if report["accepted"] or report.get("inventory"):
        report["status"] = "supplemented"
        write_json(out/"structure_hypotheses.json", structure)
    elif any(report["targets"].values()):
        report["status"] = "no_verified_witnesses"
    report["inputs"] = dict(structure=reference(structure_path), spatial=reference(spatial_path))
    write_json(out/"report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source-run", "compiled", "out"):
        parser.add_argument("--"+option, required=True, type=Path)
    parser.add_argument("--previous", type=Path, help="Test additional interaction views on a prior structure")
    parser.add_argument("--focus", type=Path, help="Source-frame projection gaps from the preceding round")
    args = parser.parse_args()
    inspect(args.source_run, args.compiled, args.out, previous=args.previous, focus=args.focus)


if __name__ == "__main__":
    main()
