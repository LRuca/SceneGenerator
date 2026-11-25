"""Annotate source-visible parts, contacts and support regions after SAM3."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scene_baseline.contracts import load_bundle, validate_masks
from scene_baseline.storage import inside, new_run, read_json, reference, verify, write_json
from tools.scene_data.proxy_templates import VOCABULARY
from tools.scene_data.vlm_client import BASE_URL, MODEL, VLMRequestError, chat_json, image_part, parse_json, text_part

PROMPT = """Annotate the supplied source frames for a simplified 3D scene. The source
description and SAM queries are context. Use visible image evidence. Confirm the SAM
candidate ID separately for each entity. The outlines in overview images enclose SAM candidates; the labeled crops show the unmodified pixels.

Return one JSON object with keys selections and observations.
selections: [{"entity_id":"...","candidate_id":"..." or ["...", ...] or null,
              "image_ids":["..."],"reason":"..."}].
SAM may split one physical entity into several candidate tracks over time, possibly
listed under another entity's query. Then give every candidate ID that follows this
same entity as a list, with crops of each in image_ids. A candidate belongs to at
most one entity.
observations: [{"entity_id":"...","part_id":"...","image_id":"...",
                "kind":"landmark"|"contact"|"support"|"extent"|"facing"|"region"|"corner",
                "visibility":"visible"|"partial"|"unknown",
                "box_xyxy":[x0,y0,x1,y1] or null, "point":[x,y] or null,
                "polygon":[[x,y],...] or null,"related_surface":"..." or null,
                "facing_deg": number (facing only)}].

For each selected entity choose a small set of clearly recognizable physical
parts or landmarks needed to orient, size or place its proxy. Reuse the exact
same part_id only for the same physical point across views. Name sides in the
object's own coordinates when identifiable. Never use an image-side name
across changing viewpoints. Choose landmarks distributed over the object, for
example wheel hub centers and persistent body corners for a vehicle. Avoid
texture-free extrema that slide with viewpoint. Mark landmarks in that
candidate's crop, with a tight SEARCH box and optionally a tentative point
inside it. Use the matching full-frame overview for support polygons and the
crop or overview for visible points of physical contact. For contact, name the
actual contacting part and the related surface. For support, use the related
entity as entity_id and a consistent surface name as part_id. Draw polygons
inside the visible supporting surface and trace meaningful boundaries if clear.
Draw support polygons on every full-frame overview, including those without
crops. Where the surface continues past the image border, take the polygon to
that border.
Use null coordinates for unknown. Contacts and support polygons require visible
evidence. Omit irrelevant parts. Annotate multiple useful frames. All
coordinates are fractions of the exact image's width and height in [0,1],
starting at its top left. Use the supplied image IDs. Return JSON only.
"""


def pick_frames(rgb, masks, indices, count):
    """Choose clear views in temporal bins without handwritten frame IDs."""
    scored = []
    for frame in np.flatnonzero(masks.any(axis=(1, 2))):
        mask = masks[frame]
        ys, xs = np.where(mask)
        native = rgb[indices[frame]].astype(np.float32)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        small = cv2.resize(native, (mask.shape[1], mask.shape[0]))
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sharpness = cv2.Laplacian(gray, cv2.CV_32F)[mask].var() * 255**2
        border = (mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
        score = np.log1p(len(xs)) + 0.35 * np.log1p(sharpness) - 3 * border / np.sqrt(len(xs))
        scored.append((int(frame), (x0, y0, x1, y1), float(score)))
    if not scored:
        return []
    # Evenly spaced centres that include both ends of the visible track, so the
    # first and last moments are annotated instead of extrapolated.
    first, last = scored[0][0], scored[-1][0]
    centres = np.linspace(first, last, count) if count > 1 else np.array([(first + last) / 2])
    radius = (last - first) / max(2 * (count - 1), 1)
    bins = {}
    for frame, box, score in scored:
        slot = int(np.abs(centres - frame).argmin())
        if abs(centres[slot] - frame) > radius + .5:
            continue
        if slot not in bins or score > bins[slot][2]:
            bins[slot] = frame, box, score
    return [bins[slot][:2] for slot in sorted(bins)]


def mask_crop(box, transform, width, height):
    x0, y0, x1, y1 = box
    corners = np.array([[x0 - .5, y0 - .5, 1], [x1 - .5, y1 - .5, 1]])
    native = corners @ np.linalg.inv(transform).T
    left, top = native[0, :2] + .5
    right, bottom = native[1, :2] + .5
    padx, pady = .25 * (right - left), .30 * (bottom - top)
    return (max(0, int(np.floor(left - padx))), max(0, int(np.floor(top - pady))),
            min(width, int(np.ceil(right + padx))), min(height, int(np.ceil(bottom + pady))))


def build_packet(source, masks_dir, entities, max_frames, out, refill=None, overview_frames=()):
    """refill: {entity: {"candidates": [...], "frames": [...]}} limits crops to these
    confirmed tracks and frames, for a second pass into a long gap between pose keys."""
    geometry = reference(source / "geometry/manifest.json")
    manifest, bundle = load_bundle(geometry["path"])
    rgb_path = verify(manifest["source_rgb"])
    if rgb_path != inside(source / "rgb.npy"):
        raise ValueError("Geometry belongs to a different source")
    source_metadata = read_json(verify(manifest["script"]))
    rgb = np.load(rgb_path, mmap_mode="r")
    indices = bundle["frame_indices"]
    transforms = bundle["original_to_model"]
    _, height, width, _ = rgb.shape
    reports, crops, overviews, tracks = [], [], {}, {}
    paths = {path.parent.name: path for path in sorted(masks_dir.glob("*/manifest.json"))}
    if refill:
        entities = sorted(set(paths) & ({c.rsplit(":", 1)[0] for v in refill.values() for c in v["candidates"]}
                                        | set(refill)))
    for entity in entities or sorted(paths):
        if entity not in paths:
            raise ValueError(f"No SAM manifest for {entity}")
        path = paths[entity]
        report = read_json(path)
        if report["geometry_manifest"] != geometry:
            raise ValueError(f"SAM geometry mismatch for {entity}")
        with np.load(verify(report["data"]), allow_pickle=False) as archive:
            masks = archive["masks"]
            ids = archive["ids"].tolist()
        validate_masks(masks, ids, bundle)
        if ids != report["candidate_ids"]:
            raise ValueError(f"SAM candidate IDs differ in artifact for {entity}")
        reports.append(dict(entity_id=entity, query=report["query"], manifest=reference(path),
                            data=report["data"], candidate_ids=ids))
        for candidate_idx, (candidate, mask) in enumerate(zip(ids, masks), start=1):
            tracks[candidate] = (len(reports), candidate_idx, mask)
            if refill:
                continue
            for frame, box in pick_frames(rgb, mask, indices, max_frames):
                bbox = mask_crop(box, transforms[frame], width, height)
                crop_id = f"crop_{len(reports):02d}_{candidate_idx:02d}_g{frame:03d}"
                crops.append((frame, crop_id, bbox, entity, candidate))
                overviews.setdefault(frame, []).append((crop_id, bbox))
    for entity, item in sorted((refill or {}).items()):
        for frame in item["frames"]:
            for candidate in item["candidates"]:
                report_idx, candidate_idx, mask = tracks[candidate]
                if mask[frame].any():
                    ys, xs = np.nonzero(mask[frame])
                    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                    bbox = mask_crop(box, transforms[frame], width, height)
                    crop_id = f"crop_{report_idx:02d}_{candidate_idx:02d}_g{frame:03d}"
                    crops.append((frame, crop_id, bbox, entity, candidate))
                    overviews.setdefault(frame, []).append((crop_id, bbox))
                    break
    if not reports:
        raise ValueError("No SAM entity manifests")
    if not crops:
        raise ValueError("No visible SAM candidate frames to annotate")
    # Full-frame views at both ends of the clip so support surfaces are traced
    # where the ground fit would otherwise be extrapolated.
    if not refill:
        for frame in (0, len(bundle["times_s"]) - 1, *overview_frames):
            if type(frame) is int and 0 <= frame < len(indices):
                overviews.setdefault(frame, [])

    (out / "images").mkdir()
    images = {}

    def save(frame, image_id, box, entity=None, candidate=None, outlines=()):
        src_frame = int(indices[frame])
        array = np.rint(np.clip(rgb[src_frame], 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(array).crop(box)
        if outlines:
            draw = ImageDraw.Draw(image)
            for crop_id, outline in outlines:
                draw.rectangle(outline, outline=(0, 225, 255), width=1)
                draw.text((outline[0] + 2, outline[1] + 2), crop_id, fill=(0, 225, 255),
                          stroke_width=1, stroke_fill="black")
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        path = out / "images" / f"{image_id}.jpg"
        image.save(path, quality=94)
        images[image_id] = dict(source_frame=src_frame, geometry_frame=frame,
                                time_s=float(bundle["times_s"][frame]), crop_xyxy=list(box),
                                image_wh=list(image.size), entity_id=entity, candidate_id=candidate,
                                source_to_geometry=transforms[frame].tolist(), image=reference(path))

    for frame in sorted(overviews):
        save(frame, f"full_g{frame:03d}", (0, 0, width, height), outlines=overviews[frame])
        for t, image_id, box, entity, candidate in crops:
            if t == frame:
                save(frame, image_id, box, entity, candidate)
    return dict(schema="scene_data.annotation_input.v1", source=manifest["source_rgb"],
                source_metadata=manifest["script"], geometry=geometry, images=images,
                observations=reports, source_prompt=source_metadata.get("prompt", ""),
                source_wh=[width, height], geometry_wh=[bundle["depth"].shape[2], bundle["depth"].shape[1]])


REFILL = """This is a second pass. The entity candidates are already confirmed and are
listed in context.confirmed. The earlier pass left a long stretch of frames without enough
landmarks to orient the proxy. Return selections as an empty list and give the landmark
observations on every crop, at least four per crop wherever visible. Contacts are optional."""


MAX_IMAGES = 45  # endpoint rejects >50 images per request; keep headroom


def image_batches(images, limit=MAX_IMAGES):
    """Split views into requests of <= limit images. Crops of one entity stay together
    (split by frame only when one entity alone exceeds the limit); each full-frame
    overview rides with the crops of its frame, and unclaimed overviews (clip ends,
    used for supports and structures) go to the first request."""
    overview = {v["geometry_frame"]: i for i, v in images.items() if v.get("entity_id") is None}
    units = {}
    for image_id, view in images.items():
        if view.get("entity_id") is not None:
            units.setdefault(view["entity_id"], []).append(image_id)
    chunks = []
    for entity, ids in units.items():
        ids = sorted(ids, key=lambda i: images[i]["geometry_frame"])
        chunk = []
        for image_id in ids:
            frames = {images[i]["geometry_frame"] for i in chunk + [image_id]}
            if chunk and len(chunk) + 1 + sum(f in overview for f in frames) > limit:
                chunks.append(chunk)
                chunk = []
            chunk.append(image_id)
        chunks.append(chunk)

    def with_overviews(ids):
        return set(ids) | {overview[images[i]["geometry_frame"]] for i in ids
                           if images[i]["geometry_frame"] in overview}

    batches = []
    for chunk in sorted(chunks, key=len, reverse=True):
        need = with_overviews(chunk)
        for batch in batches:
            if len(batch | need) <= limit:
                batch |= need
                break
        else:
            batches.append(set(need))
    claimed = set().union(*batches) if batches else set()
    rest = [i for i in overview.values() if i not in claimed]
    if rest:
        available = limit-len(batches[0]) if batches else 0
        if available:
            batches[0].update(rest[:available])
        remainder = rest[available:]
        batches[:0] = [set(remainder[i:i+limit]) for i in range(0,len(remainder),limit)]
    order = list(images)
    return [sorted(b, key=order.index) for b in batches]


def merge_results(results):
    """Union of per-request answers: selections merged per entity (candidate IDs
    unioned), observations de-duplicated on (entity, part, kind, image)."""
    def strings(value):
        if isinstance(value, str):
            return [value]
        return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []

    selections, observations, seen = {}, [], set()
    for result in results:
        for row in result["selections"]:
            if not isinstance(row, dict) or not isinstance(row.get("entity_id"), str):
                continue
            entity = row["entity_id"]
            kept = selections.setdefault(entity, dict(row))
            old = strings(kept.get("candidate_ids")) or strings(kept.get("candidate_id"))
            new = strings(row.get("candidate_ids")) or strings(row.get("candidate_id"))
            merged = list(dict.fromkeys(old + new))
            kept["candidate_id"] = merged if len(merged) > 1 else merged[0] if merged else None
            kept["candidate_ids"] = merged
            kept["image_ids"] = list(dict.fromkeys(strings(kept.get("image_ids")) + strings(row.get("image_ids"))))
        for row in result["observations"]:
            if not isinstance(row, dict):
                continue
            key = tuple(str(row.get(k)) for k in ("entity_id", "part_id", "kind", "image_id"))
            if key not in seen:
                seen.add(key)
                observations.append(row)
    merged = dict(results[0]) if results else {}
    merged.update(selections=list(selections.values()), observations=observations)
    return merged


def request_annotations(packet, model, base_url, timeout, plan=None, feedback=None, confirmed=None):
    """Returns (parsed merged result, raw responses). Large packets are sent in
    several requests (endpoint image limit) and merged."""
    batches = image_batches(packet["images"])
    parsed, raws = [], []
    pending = deque((index, batch, 0) for index, batch in enumerate(batches))
    while pending:
        index, batch, splits = pending.popleft()
        entities = {packet["images"][i].get("entity_id") for i in batch} - {None}
        if not entities:  # overview-only request: keep all entities for supports/structures context
            entities = {item["entity_id"] for item in packet["observations"]}
        candidates = [{k: item[k] for k in ("entity_id", "query", "candidate_ids")}
                      for item in packet["observations"] if item["entity_id"] in entities]
        context = dict(source_prompt=packet["source_prompt"], candidates=candidates)
        if len(batches) > 1:
            context["request"] = (f"part {index + 1} of {len(batches)}; annotate only the entities "
                                  "listed here, using only the images in this request")
        system = PROMPT
        if plan:
            context["entities"] = [{k: e[k] for k in ("id", "label", "category")}
                                   for e in plan["entities"] if e["id"] in entities]
            context["support_surfaces"] = [{k: e[k] for k in ("id", "label")} for e in plan["supports"]]
            if plan.get("structures"):
                context["structures"] = [{k: e[k] for k in ("id", "label", "kind", "repeat") if k in e}
                                         for e in plan["structures"]]
            if plan.get("passages"):
                context["walls_with_openings"] = sorted({p["wall"] for p in plan["passages"]})
            system = PROMPT + "\n" + VOCABULARY
        if feedback:
            context["correction_from_review"] = feedback
        if confirmed:
            context["confirmed"] = {e: v for e, v in confirmed.items() if e in entities}
            system = system + "\n" + REFILL
        parts = [text_part(context)]
        for image_id in batch:
            view = packet["images"][image_id]
            fields = ("source_frame", "geometry_frame", "time_s", "image_wh", "entity_id", "candidate_id")
            parts.append(text_part(dict(image_id=image_id, **{k: view[k] for k in fields})))
            parts.append(image_part(verify(view["image"])))
        try:
            raw, result = chat_json(system, parts, parse=parse_response, model=model, base_url=base_url, timeout=timeout)
        except VLMRequestError as exc:
            if exc.status_code not in (400, 413) or len(batch) < 8 or splits >= 2:
                raise
            smaller = image_batches({image_id: packet["images"][image_id] for image_id in batch},
                                    limit=max(4, len(batch)//2))
            if any(len(piece) >= len(batch) for piece in smaller):
                raise
            print(f"VLM annotation request rejected with HTTP {exc.status_code}; "
                  f"splitting {len(batch)} views into {len(smaller)} smaller requests", flush=True)
            pending.extendleft((index, piece, splits+1) for piece in reversed(smaller))
            continue
        raws.append(raw)
        parsed.append(result)
    return merge_results(parsed), raws


def parse_response(raw):
    result = parse_json(raw)
    if not all(isinstance(result.get(k), list) for k in ("selections", "observations")):
        raise ValueError("Expected selection and observation arrays")
    return result


def xy(values, size):
    if (not isinstance(values, list) or len(values) != size or
            any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values)):
        raise ValueError("Invalid normalized coordinates")
    return values


def map_coordinates(points, image):
    x0, y0, x1, y1 = image["crop_xyxy"]
    native = np.asarray(points) * [x1 - x0, y1 - y0] + [x0 - .5, y0 - .5]
    transformed = np.c_[native, np.ones(len(native))] @ np.asarray(image["source_to_geometry"]).T
    return native.tolist(), (transformed[:, :2] / transformed[:, 2:]).tolist()


def normalize_structure(row, view, structures):
    """Static background: wall regions and box corners, observed on full-frame overviews."""
    entity, part, kind = row["entity_id"], row["part_id"], row["kind"]
    if view["candidate_id"] is not None:
        raise ValueError("Structure observations belong on full-frame overviews")
    if (kind == "region") != (structures[entity] in ("wall", "surface")):
        raise ValueError("Regions are for wall or surface structures and corners for object structures")
    result = dict(entity_id=entity, candidate_id=None, part_id=part, kind=kind,
                  visibility=row.get("visibility", "visible"), image_id=row["image_id"], related_surface=None,
                  source_frame=view["source_frame"], geometry_frame=view["geometry_frame"], time_s=view["time_s"])
    if kind == "region":
        polygon = row.get("polygon")
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError("Wall region requires a polygon")
        vertices = [xy(p, 2) for p in polygon]
        if abs(cv2.contourArea(np.array(vertices, dtype=np.float32))) < 1e-6:
            raise ValueError("Degenerate wall region")
        src, geom = map_coordinates(vertices, view)
        result.update(polygon=vertices, source_polygon=src, geometry_polygon=geom)
        return result
    if not (isinstance(part, str) and len(part) == 10 and part.startswith("corner_")
            and all(c in "pn" for c in part[7:])):
        raise ValueError("Structure corner needs a corner_XYZ part ID")
    point = row.get("point")
    if (not isinstance(point, list) or len(point) != 2
            or any(type(v) not in (int, float) or not -.6 <= v <= 1.6 for v in point)):
        raise ValueError("Structure corner needs a point near the image")
    src, geom = map_coordinates([point], view)
    result.update(point=point, source_point=src[0], geometry_point=geom[0])
    return result


def normalize_observation(row, images, selected, structures=None):
    entity, part, image_id = (row[key] for key in ("entity_id", "part_id", "image_id"))
    if not isinstance(part, str) or not part.strip():
        raise ValueError("Missing part ID")
    view = images[image_id]
    if structures and entity in structures and row.get("kind") in ("region", "corner"):
        return normalize_structure(row, view, structures)
    chosen = selected.get(entity)
    if not chosen:
        raise ValueError("No confirmed candidate for entity")
    candidate = chosen[0]
    if view["candidate_id"] is not None:
        if view["candidate_id"] not in chosen:
            raise ValueError("Crop does not belong to the confirmed candidate")
        candidate = view["candidate_id"]
    kind, visibility = row["kind"], row["visibility"]
    if kind not in ("landmark", "contact", "support", "extent", "facing") or visibility not in ("visible", "partial", "unknown"):
        raise ValueError("Unknown observation kind or visibility")
    surface = row.get("related_surface")
    result = dict(entity_id=entity, candidate_id=candidate, part_id=part, kind=kind,
                  visibility=visibility, image_id=image_id, related_surface=surface,
                  source_frame=view["source_frame"], geometry_frame=view["geometry_frame"],
                  time_s=view["time_s"])
    if visibility == "unknown":
        return result
    box, point, polygon = (row.get(key) for key in ("box_xyxy", "point", "polygon"))
    if kind == "landmark":
        x0, y0, x1, y1 = xy(box, 4)
        if not (x0 < x1 and y0 < y1 and view["candidate_id"] is not None):
            raise ValueError("Landmark requires a nonempty search box in a candidate crop")
        src, geom = map_coordinates([[x0, y0], [x1, y1]], view)
        result.update(box_xyxy=box, source_box_xyxy=src[0] + src[1], geometry_box_xyxy=geom[0] + geom[1])
        if point is not None:
            x, y = xy(point, 2)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                raise ValueError("Tentative landmark outside its search box")
    elif kind == "extent":
        x0, y0, x1, y1 = xy(box, 4)
        if not (x0 < x1 and y0 < y1) or view["candidate_id"] is not None:
            raise ValueError("Extent requires a nonempty box on a full-frame overview")
        src, geom = map_coordinates([[x0, y0], [x1, y1]], view)
        result.update(box_xyxy=box, source_box_xyxy=src[0] + src[1], geometry_box_xyxy=geom[0] + geom[1])
        return result
    elif kind == "facing":
        angle = row.get("facing_deg")
        if type(angle) not in (int, float) or not np.isfinite(angle) or abs(angle) > 180:
            raise ValueError("Facing needs facing_deg in [-180, 180]")
        result["facing_deg"] = float(angle)
    elif kind == "contact":
        if point is None or not (isinstance(surface, str) and surface.strip()):
            raise ValueError("Observed contact requires a point and supporting surface")
    elif kind == "support":
        if view["candidate_id"] is not None or not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError("Support requires a full-frame polygon")
        vertices = [xy(p, 2) for p in polygon]
        if abs(cv2.contourArea(np.array(vertices, dtype=np.float32))) < 1e-6:
            raise ValueError("Degenerate support polygon")
        src, geom = map_coordinates(vertices, view)
        result.update(polygon=vertices, source_polygon=src, geometry_polygon=geom)
    if point is not None and kind != "support":
        src, geom = map_coordinates([xy(point, 2)], view)
        result.update(point=point, source_point=src[0], geometry_point=geom[0])
    return result


def normalize(doc, packet, fixed=None, structures=None):
    """fixed: selections already confirmed by an earlier pass; the reply's selections are ignored."""
    reports = {row["entity_id"]: row for row in packet["observations"]}
    images = packet["images"]
    selections, rejected, rows = {}, [], []
    owners = {c: item["entity_id"] for item in packet["observations"] for c in item["candidate_ids"]}
    claimed = set()
    if fixed is not None:
        selections = {row["entity_id"]: row for row in fixed}
    for row in ([] if fixed is not None else doc["selections"]):
        try:
            entity, candidate = row["entity_id"], row["candidate_id"]
            report = reports[entity]
            refs = row["image_ids"]
            reason = row["reason"]
            if entity in selections or not isinstance(reason, str) or not reason.strip():
                raise ValueError("Duplicate selection or missing reason")
            if not isinstance(refs, list) or any(i not in images for i in refs):
                raise ValueError("Unknown evidence image")
            if candidate is not None:
                listed = candidate if isinstance(candidate, list) else [candidate]
                if not listed or len(set(listed)) != len(listed) or claimed & set(listed):
                    raise ValueError("Candidate list empty, repeated or already claimed")
                for item in listed:
                    if item not in owners or not any(images[i]["candidate_id"] == item for i in refs):
                        raise ValueError("Candidate selection lacks matching image evidence")
                if listed[0] not in report["candidate_ids"] and len(listed) == 1:
                    raise ValueError("A single candidate must come from the entity's own query")
                claimed.update(listed)
                row = dict(row, candidate_id=listed[0], candidate_ids=listed)
            selections[entity] = row
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(dict(kind="selection", record=row, reason=str(exc)))
    selected = {entity: row.get("candidate_ids") or ([row["candidate_id"]] if row["candidate_id"] else [])
                for entity, row in selections.items()}
    seen = set()
    for row in doc["observations"]:
        try:
            item = normalize_observation(row, images, selected, structures)
            key = tuple(item[k] for k in ("entity_id", "part_id", "kind", "source_frame"))
            if key in seen:
                raise ValueError("Duplicate part observation on source frame")
            seen.add(key)
            rows.append(item)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(dict(kind="observation", record=row, reason=str(exc)))
    return dict(selections=list(selections.values()), observations=rows, rejected=rejected,
                unresolved_entities=[entity for entity in reports if not selected.get(entity)])


def draw_review(packet, result, out):
    frames = {}
    for k, image in packet["images"].items():
        if k.startswith("full_"):
            frames[image["source_frame"]] = []
    for row in result["observations"]:
        frames[row["source_frame"]].append(row)

    rgb = np.load(verify(packet["source"]), mmap_mode="r")
    board_width = 960
    tiles = []
    for frame, rows in sorted(frames.items()):
        image = Image.fromarray(np.rint(np.clip(rgb[frame], 0, 1) * 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for idx, row in enumerate(rows, start=1):
            color = {"landmark": "deepskyblue", "contact": "gold", "support": "springgreen", "extent": "orchid",
                     "facing": "white", "region": "tomato", "corner": "orange"}[row["kind"]]
            if "source_polygon" in row:
                draw.polygon([tuple(p) for p in row["source_polygon"]], outline=color, width=2)
            if "source_box_xyxy" in row:
                draw.rectangle(row["source_box_xyxy"], outline=color, width=2)
            if "source_point" in row:
                x, y = row["source_point"]
                draw.line((x - 4, y, x + 4, y), fill=color, width=2)
                draw.line((x, y - 4, x, y + 4), fill=color, width=2)
            if "source_point" in row or "source_box_xyxy" in row:
                position = row["source_point"] if "source_point" in row else row["source_box_xyxy"][:2]
                x, y = position
                draw.text((x + 4, y - 10), str(idx), fill=color, stroke_width=1, stroke_fill="black")
        image.thumbnail((board_width // 2, 340))
        labels = [f"source f{frame:03d}"] + [
            f"{idx:02d} {row['part_id']} [{row['visibility']}]" for idx, row in enumerate(rows, 1)
        ]
        tile = Image.new("RGB", (board_width // 2, image.height + 17 * len(labels) + 8), (22, 26, 32))
        tile.paste(image, (0, 0))
        legend = ImageDraw.Draw(tile)
        for idx, label in enumerate(labels):
            legend.text((6, image.height + 4 + 17 * idx), label, fill="white")
        tiles.append(tile)
    pairs = [tiles[i:i + 2] for i in range(0, len(tiles), 2)]
    board = Image.new("RGB", (board_width, sum(max(t.height for t in pair) for pair in pairs)), (22, 26, 32))
    y = 0
    for pair in pairs:
        for col, tile in enumerate(pair):
            board.paste(tile, (col * (board_width // 2), y))
        y += max(t.height for t in pair)
    board.save(out / "review.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--masks-dir", type=Path)
    parser.add_argument("--entity", action="append")
    parser.add_argument("--max-frames", type=int, default=6, help="View budget per SAM candidate")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--timeout", default=180, type=float)
    parser.add_argument("--live", action="store_true", help="Send images to the specified VLM")
    parser.add_argument("--plan", type=Path, help="Scene plan with entity categories and support surfaces")
    parser.add_argument("--feedback", type=Path, help="Text file with one review correction")
    parser.add_argument("--refill", type=Path, help="Compile report whose refill lists frames to annotate again")
    parser.add_argument("--previous", type=Path, help="Annotations whose selections are kept and observations merged")
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    start = time.perf_counter()
    source = inside(args.source_run)
    masks_dir = inside(args.masks_dir or source / "sam")
    out = new_run(args.out)
    entities = list(dict.fromkeys(args.entity)) if args.entity else None
    plan = read_json(args.plan) if args.plan else None
    feedback = inside(args.feedback).read_text().strip() if args.feedback else None
    if bool(args.refill) != bool(args.previous):
        parser.error("--refill and --previous go together")
    previous = read_json(args.previous) if args.previous else None
    refill = None
    if previous:
        chosen = {row["entity_id"]: row.get("candidate_ids") or [row["candidate_id"]]
                  for row in previous["selections"] if row.get("candidate_id")}
        wanted = read_json(args.refill)["refill"]
        refill = {e: dict(candidates=chosen[e], frames=frames) for e, frames in wanted.items() if e in chosen}
        if not refill:
            parser.error("Nothing to refill")
    passages = plan.get("passages", []) if plan else []
    passage_frames = sorted({view["frame"] for opening in passages for view in opening["views"]})
    packet = build_packet(source, masks_dir, entities, args.max_frames, out, refill, passage_frames)
    write_json(out / "input.json", dict(**packet, instruction=PROMPT + ("\n" + VOCABULARY if plan else ""),
                                        requested_model=args.model, producer=reference(__file__),
                                        plan=reference(args.plan) if plan else None, feedback=feedback,
                                        refill=refill, previous=reference(args.previous) if previous else None))
    prepared = time.perf_counter()
    if not args.live:
        print(out / "input.json")
        return
    confirmed = {e: v["candidates"] for e, v in refill.items()} if refill else None
    merged, raws = request_annotations(packet, args.model, args.base_url, args.timeout, plan, feedback, confirmed)
    received = time.perf_counter()
    usage = {}
    for r in raws:
        for k, v in (r.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                usage[k] = usage.get(k, 0) + v
    raw = dict(raws[0], usage=usage or raws[0].get("usage")) if len(raws) == 1 else dict(model=raws[0].get("model"), usage=usage, batches=raws)
    write_json(out / "response.json", raw)
    structures = {e["id"]: e["kind"] for e in (plan or {}).get("structures", [])}
    result = normalize(merged, packet, previous["selections"] if previous else None, structures)
    result.update(schema="scene_data.annotations.v1", input=reference(out / "input.json"),
                  response=reference(out / "response.json"), model=raw.get("model"),
                  origin="vlm", usage=raw.get("usage"),
                  timing_s=dict(prepare=prepared - start, completion=received - prepared),
                  annotation_scope="image_observations", verification="coordinate_contract_only")
    draw_review(packet, result, out)
    if previous:
        added = len(result["observations"])
        keys = {tuple(r[k] for k in ("entity_id", "part_id", "kind", "source_frame")) for r in result["observations"]}
        kept = [r for r in previous["observations"]
                if tuple(r[k] for k in ("entity_id", "part_id", "kind", "source_frame")) not in keys]
        result.update(observations=kept + result["observations"], refill_added=added,
                      refill_frames={e: v["frames"] for e, v in refill.items()},
                      rejected=previous.get("rejected", []) + result["rejected"],
                      usage_previous=previous.get("usage"))
    write_json(out / "annotations.json", result)
    print(out / "annotations.json")


if __name__ == "__main__":
    main()
