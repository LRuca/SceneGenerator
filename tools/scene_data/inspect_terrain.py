"""Collect source views of the non-planar parts of an observed support surface."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_baseline.contracts import load_bundle
from scene_baseline.storage import new_run, read_json, reference, write_json
from scene_baseline.structure_refinement import fit_plane, ground_model, lift, polygon_mask
from tools.scene_data.vlm_client import VLMRequestError, chat_json, image_part, text_part, usage

PROMPT = """Inspect these original frames of one scene and the described physical support surface.
Return JSON {"regions":[{"frame":0,"patch":"same_physical_patch_in_other_views",
"polygon":[[x,y],...],"evidence":"visible slope and the feature linking it to the support"}],
"boundaries":[{"id":"same_physical_boundary_in_other_views","frame":0,"points":[[x,y],...],
"support_side":"left"|"right","evidence":"visible physical features distinguishing both sides"}]}.
Look for raised banks, ramps, slopes and depressions physically contiguous with the
described surface. Include sloped shoulders even if nobody crosses them. Select
the visible surface between consistent features such as a crest and toe. Outline
the actual pixels of the surface, without sky, walls, moving subjects or shadows
on other surfaces. Trace distinct patches separately. Do not include only the
level floor or a narrow actor trail. Match the same physical patch across at
least two provided views wherever possible. Omit uncertain, invisible or unrelated
regions. In boundaries trace real transitions that separate the named support
surface from an adjoining surface or structure, such as a curb foot, shoulder
edge, ramp toe or ledge. Follow curved segments with 4–12 ordered points. Use a
consistent ID for the same physical segment in different views. Left and right
are determined looking along the points from first to last. Keep only visible
segments, break them around occlusion, and omit lines due to shadows, image
borders, actor outlines or paint within a continuous support. Coordinates are
normalized to the exact image displayed. Use the supplied frame IDs."""


SUPPORT_PROMPT = """Outline the named physical support surface in these original video frames.
Return JSON {"regions":[{"frame":0,"patch":"same_physical_patch_in_other_views",
"polygon":[[x,y],...],"evidence":"visible surface and feature shared across views"}]}.
Include broad visible areas needed to reconstruct the surface along the motion,
even when the actor is elsewhere in the frame. Include slopes contiguous with
the surface. Use separate polygons in the same frame for disconnected visible
parts. Reuse a patch name for the same physical patch in another frame. Exclude
moving actors, objects on the surface, and walls. Use source-frame IDs and
coordinates normalized to the exact displayed image. Omit any region for which
the named surface is not visible. Contact points, when provided, are approximate
image locations for identifying the surface in their own frames."""


def scene_depth_scale(arrays):
    depth = arrays["depth"]
    return float(np.median(depth[np.isfinite(depth) & (depth > 0)]))


def cloud(arrays, excluded, region, limit=1000):
    t = region["frame"]
    h, w = excluded.shape[1:]
    valid = polygon_mask(region["polygon"], h, w) & ~excluded[t]
    depth = arrays["depth"][t]
    y, x = np.nonzero(valid & np.isfinite(depth) & (depth > 0))
    if len(x) < 30:
        return np.empty((0, 3))
    index = np.linspace(0, len(x)-1, min(len(x), limit)).astype(int)
    x, y = x[index], y[index]
    return lift(np.c_[x, y], depth[y, x], arrays, t)


def support_evidence(spec, arrays, excluded):
    clouds = [cloud(arrays, excluded, region, 600) for region in spec["regions"]]
    clouds = [points for points in clouds if len(points)]
    if len(clouds) < 4:
        return None
    pool = np.concatenate(clouds)
    camera_up = -np.median(arrays["c2w"][:, :3, 1], axis=0)
    norm = np.linalg.norm(camera_up)
    if norm <= 1e-6:
        return None
    center, up, _ = fit_plane(pool, normal_hint=camera_up/norm)
    scale = scene_depth_scale(arrays)
    selected = ground_model(clouds, [], up, scale)
    return center, up, scale, selected


def validated_regions(rows, frames, arrays, excluded, support=None, *, scale=None):
    h, w = excluded.shape[1:]
    if support is not None:
        center, up, scale, _ = support
    elif scale is None:
        scale = scene_depth_scale(arrays)
    grouped = defaultdict(dict)
    for row in rows[:48]:
        if (not isinstance(row, dict) or type(row.get("frame")) is not int
                or row["frame"] not in frames or not isinstance(row.get("patch"), str)
                or not row["patch"].strip() or not isinstance(row.get("evidence"), str)
                or not row["evidence"].strip()):
            continue
        try:
            poly = np.asarray(row["polygon"], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if (poly.ndim != 2 or poly.shape[1] != 2 or not 3 <= len(poly) <= 96
                or not np.isfinite(poly).all() or np.any((poly < 0) | (poly > 1))
                or abs(cv2.contourArea(poly.astype(np.float32))) < .0007):
            continue
        t = row["frame"]
        region = dict(frame=t, polygon=poly.tolist(), patch=row["patch"][:80], evidence=row["evidence"][:600])
        points = cloud(arrays, excluded, region)
        if not len(points):
            continue
        if support is not None:
            heights = (points-center)@up
            if max(np.ptp(np.quantile(heights, [.1, .9])), abs(np.median(heights))) < .012*scale:
                continue
        group = grouped[region["patch"]]
        area = abs(cv2.contourArea(poly.astype(np.float32)))
        if t not in group or area > group[t][2]:
            group[t] = (region, points, area)
    valid = []
    for group in grouped.values():
        views = list(group.values())
        trees = [cKDTree(pts) for _, pts, _ in views]
        for index, (region, points, _) in enumerate(views):
            if any(np.mean(tree.query(points)[0] <= .045*scale) >= .20
                   and np.mean(trees[index].query(other)[0] <= .045*scale) >= .20
                   for j, (tree, (_, other, _)) in enumerate(zip(trees, views)) if j != index):
                valid.append(region)
    return sorted(valid, key=lambda row: (row["frame"],row["patch"]))


def source_arrays(run, compiled):
    from tools.scene_data.compile_hypotheses import selected_masks
    from tools.scene_data.inspect_members import foreground

    _, arrays = load_bundle(run/"geometry/manifest.json")
    selection = read_json(compiled/"candidate_selection.json")
    shape = arrays["depth"].shape
    excluded = foreground(selection, shape)
    for entity, selected in selection["selections"].items():
        if isinstance(selected, str):
            mask = selected_masks(run, entity, [selected], shape)
            if mask is not None:
                excluded |= mask
    return arrays, excluded


def source_views(arrays, frames):
    _, h, w = arrays["depth"].shape
    factor = min(1., 960/max(h,w))
    parts = []
    for frame in frames:
        rgb = np.asarray(arrays["rgb"][frame])
        if rgb.dtype != np.uint8:
            rgb = np.rint(rgb.clip(0,1)*255).astype(np.uint8)
        resized = cv2.resize(rgb[...,::-1],None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY,90])
        if ok:
            parts.extend([text_part(dict(frame=frame)), image_part(encoded.tobytes())])
    return parts


def missing_supports(plan, layout):
    existing = set(layout) | {entity["id"] for entity in plan["entities"]}
    return [surface for surface in plan.get("supports", ()) if surface["id"] not in existing]


def contact_points(annotations):
    contacts = defaultdict(dict)
    for row in annotations["observations"]:
        surface = row.get("related_surface")
        if row["kind"] == "contact" and isinstance(surface, str) and row.get("geometry_point") is not None:
            contacts[surface].setdefault(row["geometry_frame"], row["geometry_point"])
    return contacts


def missing_contact_views(layout, contacts, n):
    """Find measured contact intervals remote from all sampled support views."""
    gaps = {}
    radius = max(2, round(.10*n))
    for surface in layout:
        name = surface["id"]
        if surface.get("role") != "ground" or name not in contacts:
            continue
        observed = {row["frame"] for row in surface["regions"]}
        uncovered = [t for t in sorted(contacts[name]) if all(abs(t-frame) > radius for frame in observed)]
        if len(uncovered) >= 2:
            gaps[name] = uncovered
    return gaps


def support_request_frames(n, witnessed, gap=None):
    if gap:
        wanted = np.array(gap)[np.linspace(0, len(gap)-1, min(len(gap), 4)).round().astype(int)]
        neighbor = max(1, round(.045*n))
        frames = set(wanted)
        for t in wanted:
            helper = t + neighbor if t + neighbor < n else max(0, t - neighbor)
            frames.add(helper)
        return sorted(map(int, frames))
    base = set(np.linspace(0, n-1, min(n, 7)).round().astype(int).tolist())
    extra = sorted(set(witnessed)-base)
    if len(extra) > 2:
        extra = [extra[0], extra[-1]]
    return sorted(base | set(extra))


def support_refill(run, compiled, out, plan, annotations, *, extend=False):
    folder = new_run(out)
    doc = read_json(annotations)
    plan = read_json(plan)
    targets = missing_supports(plan, read_json(compiled/"report.json")["layout"])
    arrays, excluded = source_arrays(run, compiled)
    n, h, w = excluded.shape
    scale = scene_depth_scale(arrays)
    source = reference(run/"rgb.mp4")
    contacts = contact_points(doc)
    gaps = {}
    if extend:
        layout = read_json(compiled/"structure_hypotheses.json")["layout"]
        gaps = missing_contact_views(layout, contacts, n)
        targets = [surface for surface in plan.get("supports", ()) if surface["id"] in gaps]
    accepted, surfaces = [], {}
    costs = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for surface in targets:
        name = surface["id"]
        witnessed = contacts[name]
        frames = support_request_frames(n, witnessed, gaps.get(name))
        hints = {t: ((np.asarray(witnessed[t]) + .5) / [w, h]).tolist() for t in frames if t in witnessed}
        parts = [text_part(dict(surface=surface, frames=frames, approximate_contact_points=hints,
                                missing_contact_frames=gaps.get(name, []))),
                 *source_views(arrays, frames)]
        try:
            raw, response = chat_json(SUPPORT_PROMPT, parts)
        except (VLMRequestError, ValueError) as exc:
            surfaces[name] = dict(status="source_request_failed", error=type(exc).__name__)
            continue
        write_json(folder/f"{name}_response.json", raw)
        for key, value in usage(raw).items():
            costs[key] += value
        rows = response.get("regions")
        regions = validated_regions(rows if isinstance(rows, list) else [], set(frames), arrays, excluded, scale=scale)
        surfaces[name] = dict(status="supplemented" if regions else "no_verified_regions",
                              offered_frames=frames, missing_contact_frames=gaps.get(name, []), accepted=regions)
        for region in regions:
            t = region["frame"]
            accepted.append(dict(entity_id=name, part_id=name, kind="support", visibility="visible",
                                 geometry_frame=t, geometry_polygon=(np.asarray(region["polygon"])*[w,h]-.5).tolist(),
                                 evidence=region["evidence"], source_ref=source))
    if accepted:
        doc["observations"] += accepted
        write_json(folder/"annotations.json",doc)
    write_json(folder/"report.json",dict(status="supplemented" if accepted else "unchanged",
                                        source=source, surfaces=surfaces, usage=costs))


def inspect(run, compiled, out, structure):
    from scene_baseline.support_boundary import observations as boundary_observations

    folder = new_run(out)
    spec = read_json(structure)
    geometry = run/"geometry/manifest.json"
    if spec["geometry"] != reference(geometry) or spec["source_video"] != reference(run/"rgb.mp4"):
        raise ValueError("Terrain inspection requires the active source observations")
    arrays, excluded = source_arrays(run, compiled)
    n = len(excluded)
    report = dict(status="unchanged", source=reference(run/"rgb.mp4"), surfaces={})
    for surface in spec["layout"]:
        if surface.get("surface_model") not in ("terrain", "auto_ground"):
            continue
        needs_regions = not surface.get("detail_regions")
        needs_boundaries = not surface.get("support_boundaries")
        if not needs_regions and not needs_boundaries:
            continue
        support = support_evidence(surface, arrays, excluded)
        name = surface["id"]
        if not support:
            report["surfaces"][name] = dict(status="insufficient_source_support")
            continue
        frames = sorted(set(np.linspace(0,n-1,min(n,9)).round().astype(int).tolist()))
        parts = [text_part(dict(surface=name, evidence=surface["evidence"], frames=frames,
                                requested=[kind for kind, needed in (("regions", needs_regions),
                                           ("boundaries", needs_boundaries)) if needed])),
                 *source_views(arrays, frames)]
        try:
            raw, response = chat_json(PROMPT,parts)
        except (VLMRequestError, ValueError) as exc:
            report["surfaces"][name] = dict(status="source_request_failed",error=type(exc).__name__)
            continue
        write_json(folder/f"{name}_response.json",raw)
        rows = response.get("regions")
        regions = validated_regions(rows, set(frames), arrays, excluded, support) if needs_regions and isinstance(rows, list) else []
        boundaries = boundary_observations(response.get("boundaries"), frames) if needs_boundaries else []
        report["surfaces"][name] = dict(status="supplemented" if regions or boundaries else "no_source_candidates",
                                        frames=frames, accepted=regions, boundary_observations=boundaries,
                                        usage=usage(raw), source_model=support[-1])
        if regions:
            surface["detail_regions"] = regions
        if boundaries:
            surface["support_boundaries"] = boundaries
        if regions or boundaries:
            report["status"] = "supplemented"
    if report["status"] == "supplemented":
        write_json(folder/"structure_hypotheses.json",spec)
    write_json(folder/"report.json",report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-run","compiled","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--structure",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--annotations",type=Path)
    parser.add_argument("--extend-support", action="store_true")
    args = parser.parse_args()
    if args.plan and args.annotations:
        support_refill(args.source_run, args.compiled, args.out, args.plan, args.annotations, extend=args.extend_support)
    elif args.plan or args.annotations:
        parser.error("Support refill needs both --plan and --annotations")
    else:
        inspect(args.source_run,args.compiled,args.out,args.structure or args.compiled/"structure_hypotheses.json")


if __name__ == "__main__":
    main()
