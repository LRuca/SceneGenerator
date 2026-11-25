"""Collect source views of the non-planar parts of an observed support surface."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from scene_baseline.contracts import load_bundle
from scene_baseline.storage import new_run, read_json, reference, verify, write_json
from scene_baseline.structure_refinement import fit_plane, ground_model, lift, polygon_mask
from tools.scene_data.vlm_client import VLMRequestError, chat_json, image_part, text_part, usage

PROMPT = """Inspect these original frames of one scene and the described physical support surface.
Return JSON {"regions":[{"frame":0,"patch":"same_physical_patch_in_other_views",
"polygon":[[x,y],...],"evidence":"visible slope and the feature linking it to the support"}]}.
Look for raised banks, ramps, slopes and depressions physically contiguous with the
described surface. Include sloped shoulders even if nobody crosses them. Select
the visible surface between consistent features such as a crest and toe. Outline
the actual pixels of the surface, without sky, walls, moving subjects or shadows
on other surfaces. Trace distinct patches separately. Do not include only the
level floor or a narrow actor trail. Match the same physical patch across at
least two provided views wherever possible. Omit uncertain, invisible or unrelated
regions. Coordinates are normalized to the exact image displayed. Use the supplied frame IDs."""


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
    scale = float(np.median(arrays["depth"][np.isfinite(arrays["depth"]) & (arrays["depth"]>0)]))
    selected = ground_model(clouds, [], up, scale)
    return center, up, scale, selected


def validated_regions(rows, frames, arrays, excluded, support):
    h, w = excluded.shape[1:]
    center, up, scale, _ = support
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
        if (poly.ndim != 2 or poly.shape[1] != 2 or not 3 <= len(poly) <= 24
                or not np.isfinite(poly).all() or np.any((poly < 0) | (poly > 1))
                or abs(cv2.contourArea(poly.astype(np.float32))) < .0007):
            continue
        t = row["frame"]
        region = dict(frame=t, polygon=poly.tolist(), patch=row["patch"][:80], evidence=row["evidence"][:600])
        points = cloud(arrays, excluded, region)
        if not len(points):
            continue
        heights = (points-center)@up
        if max(np.ptp(np.quantile(heights, [.1,.9])), abs(np.median(heights))) < .012*scale:
            continue
        grouped[region["patch"]].setdefault(t, (region, points))
    valid = []
    for group in grouped.values():
        views = list(group.values())
        trees = [cKDTree(pts) for _, pts in views]
        for index, (region, points) in enumerate(views):
            if any(np.mean(tree.query(points)[0] <= .045*scale) >= .20
                   and np.mean(trees[index].query(other)[0] <= .045*scale) >= .20
                   for j, (tree, (_, other)) in enumerate(zip(trees, views)) if j != index):
                valid.append(region)
    return sorted(valid, key=lambda row: (row["frame"],row["patch"]))


def inspect(run, compiled, out, structure):
    from tools.scene_data.compile_hypotheses import selected_masks
    from tools.scene_data.inspect_members import foreground

    folder = new_run(out)
    spec = read_json(structure)
    geometry = run/"geometry/manifest.json"
    if spec["geometry"] != reference(geometry) or spec["source_video"] != reference(run/"rgb.mp4"):
        raise ValueError("Terrain inspection requires the active source observations")
    _, arrays = load_bundle(geometry)
    n, h, w = arrays["depth"].shape
    selection = read_json(compiled/"candidate_selection.json")
    excluded = foreground(selection, (n,h,w))
    for entity, selected in selection["selections"].items():
        if isinstance(selected, str):
            mask = selected_masks(run, entity, [selected], (n,h,w))
            if mask is not None:
                excluded |= mask
    report = dict(status="unchanged", source=reference(run/"rgb.mp4"), surfaces={})
    for surface in spec["layout"]:
        if surface.get("surface_model") not in ("terrain","auto_ground") or surface.get("detail_regions"):
            continue
        support = support_evidence(surface,arrays,excluded)
        name = surface["id"]
        if not support or (support[-1]["model"] == "plane" and surface["surface_model"] != "terrain"):
            report["surfaces"][name] = dict(status="insufficient_or_planar_source_support")
            continue
        frames = sorted(set(np.linspace(0,n-1,min(n,9)).round().astype(int).tolist()))
        parts = [text_part(dict(surface=name,evidence=surface["evidence"],frames=frames))]
        for frame in frames:
            rgb = np.asarray(arrays["rgb"][frame])
            if rgb.dtype != np.uint8:
                rgb = np.rint(rgb.clip(0,1)*255).astype(np.uint8)
            factor = min(1.,960/max(h,w))
            resized = cv2.resize(rgb[...,::-1],None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY,90])
            if ok:
                parts.extend([text_part(dict(frame=frame)), image_part(encoded.tobytes())])
        try:
            raw, response = chat_json(PROMPT,parts)
        except (VLMRequestError, ValueError) as exc:
            report["surfaces"][name] = dict(status="source_request_failed",error=type(exc).__name__)
            continue
        write_json(folder/f"{name}_response.json",raw)
        rows = response.get("regions")
        regions = validated_regions(rows if isinstance(rows,list) else [],set(frames),arrays,excluded,support)
        report["surfaces"][name] = dict(status="supplemented" if regions else "no_verified_patches",
                                        frames=frames, accepted=regions, usage=usage(raw), source_model=support[-1])
        if regions:
            surface["detail_regions"] = regions
            report["status"] = "supplemented"
    if report["status"] == "supplemented":
        write_json(folder/"structure_hypotheses.json",spec)
    write_json(folder/"report.json",report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source-run","compiled","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--structure",type=Path)
    args = parser.parse_args()
    inspect(args.source_run,args.compiled,args.out,args.structure or args.compiled/"structure_hypotheses.json")


if __name__ == "__main__":
    main()
