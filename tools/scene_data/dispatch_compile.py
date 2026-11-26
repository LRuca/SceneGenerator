"""Convert validated source-tool observations to existing geometry contracts."""
from collections import defaultdict

import cv2
import numpy as np

from scene_baseline.storage import read_json, reference, verify
from scene_baseline.temporal_occupancy import spatial_visibility


def vector(value, length, low, high):
    if (isinstance(value, list) and len(value) == length
            and all(type(x) in (float, int) and low <= x <= high for x in value)):
        return np.asarray(value, float)
    return None


def rows(value, limit=32):
    return [item for item in value[:limit] if isinstance(item, dict)] if isinstance(value, list) else []


def evidence(row):
    value = row.get("evidence")
    return value.strip()[:600] if isinstance(value, str) else ""


class Dispatch:
    def __init__(self, path, geometry, frames, mapping, source_hw, model_hw, plan_path):
        self.n, self.mapping = frames, mapping
        self.source_wh = np.array(source_hw[::-1])
        self.wh = np.array(model_hw[::-1])
        self.report = {"applied": {}, "unresolved": {}}
        self.doc, self.frames = {}, set()
        self.spline_landmarks = {}
        if path:
            self.doc = read_json(path)
            packet = read_json(verify(self.doc["input"]))
            if (self.doc["schema"] != "scene_data.tool_dispatch.v1" or packet["geometry"] != geometry
                    or packet["plan"] != reference(plan_path)):
                raise ValueError("Tool dispatch must bind the active source geometry and plan")
            verify(self.doc["response"])
            for frame in self.doc["frames"]:
                if type(frame) is not int or not 0 <= frame < frames:
                    raise ValueError("Invalid tool dispatch frame")
                verify(packet["images"][str(frame)])
                self.frames.add(frame)

    def point(self, t, point):
        uv = vector(point, 2, 0, 1)
        if type(t) is not int or t not in self.frames or uv is None:
            return None
        transformed = np.asarray(self.mapping[t], float) @ np.r_[uv * self.source_wh - .5, 1.]
        if abs(transformed[2]) < 1e-8:
            return None
        result = (transformed[:2] / transformed[2] + .5) / self.wh
        return np.clip(result, 0, 1) if np.all((-1e-4 <= result) & (result <= 1.0001)) else None

    def points(self, t, raw, minimum, maximum):
        if not isinstance(raw, list) or not minimum <= len(raw) <= maximum:
            return None
        points = [self.point(t, item) for item in raw]
        return np.asarray(points) if all(p is not None for p in points) else None

    def opening_proposals(self, plan, walls, subjects):
        """Bind new views to a nominated traversal of the same wall."""
        from tools.scene_data.action_constraints import reference_for
        from tools.scene_data.plan_scene import normalize_passages

        passages = list(plan.get("passages", []))
        used = set(walls) | set(subjects) | {p["id"] for p in passages}
        actions = {a["id"]: a for a in plan.get("actions", []) if "finite_crossing" in a["predicates"]}
        confirmed = set()
        for row in rows(self.doc.get("opening_observations"), 12):
            identifier = row.get("action")
            action = actions.get(identifier) if isinstance(identifier, str) else None
            if action is None or row.get("wall") != reference_for(action, "finite_crossing"):
                continue
            wall, subject = row["wall"], action["subject"]
            if not isinstance(wall, str) or wall not in walls or subject not in subjects or identifier in confirmed:
                continue
            existing = next((i for i,p in enumerate(passages) if p["id"] == row.get("id")), None)
            available_ids = used.copy()
            if existing is not None:
                previous = passages[existing]
                previous_subject = (previous.get("traversal") or {}).get("subject")
                if previous["wall"] != wall or previous_subject not in (None,subject):
                    continue
                available_ids.remove(previous["id"])
            views = []
            for view in rows(row.get("views"), 12):
                corners = view.get("uv")
                if isinstance(corners, list) and len(corners) == 4 and all(
                        (i >= 2 and mark is None) or self.point(view.get("frame"), mark) is not None
                        for i,mark in enumerate(corners)):
                    views.append(view)
            traversal = row.get("traversal")
            if isinstance(traversal, dict):
                traversal = dict(traversal, subject=subject)
            normalized = normalize_passages([dict(row, traversal=traversal, views=views)],
                                            walls, subjects, self.frames, available_ids)
            if normalized:
                if existing is None:
                    passages.extend(normalized)
                    used.add(normalized[0]["id"])
                else:
                    passages[existing] = normalized[0]
                confirmed.add(identifier)
        return passages

    def near_mask(self, uv, mask):
        x, y = np.clip(np.round(uv * self.wh - .5).astype(int), 0, self.wh - 1).T
        if mask[y, x].mean() >= .5:
            return True
        # Skeletons and rigid landmarks may be a few pixels outside a thin SAM outline.
        h, w = mask.shape
        yy, xx = np.nonzero(mask)
        if not len(xx):
            return False
        pad = max(2, round(.08 * max(np.ptp(xx), np.ptp(yy))))
        distance = cv2.distanceTransform(~mask * np.uint8(1), cv2.DIST_L2, 5)
        return bool((distance[y, x] <= pad).mean() >= .75)

    def spline(self, row, mask, shown):
        width = vector([row.get("section_width")], 1, 1e-5, .999)
        if width is None:
            return None
        keys, tracks, landmarks = {}, {}, {}
        for part in rows(row.get("landmarks"), 12):
            name = part.get("id")
            station = vector([part.get("station")], 1, 0, 1)
            span = vector(part.get("span"), 2, 0, 1)
            if (isinstance(name, str) and name and station is not None and span is not None
                    and span[0] < span[1] and span[0] <= station[0] <= span[1]):
                landmarks[name] = dict(station=float(station[0]), span=span.tolist(), evidence=evidence(row))
        for sample in rows(row.get("samples"), 24):
            t = sample.get("frame")
            pts = self.points(t, sample.get("axis"), 4, 10)
            span = vector(sample.get("visible_span", [0., 1.]), 2, 0, 1)
            if (pts is None or not shown[t] or span is None or span[0] >= span[1]
                    or not self.near_mask(pts, mask[t]) or np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) < 1e-6)):
                continue
            keys[t] = dict(frame=t, axis=pts.tolist(), visible_span=span.tolist(), evidence=evidence(row))
            segment = self.points(t, sample.get("section_segment"), 2, 2)
            if segment is not None and span[0] <= .5 <= span[1] and self.near_mask(segment, mask[t]):
                delta = (segment[1] - segment[0]) * self.wh
                thickness = np.linalg.norm(delta)
                steps = np.diff(pts, axis=0) * self.wh
                relative = (segment.mean(0) - pts[:-1]) * self.wh
                mix = ((relative * steps).sum(1) / (steps**2).sum(1).clip(1e-8)).clip(0., 1.)
                distances = np.linalg.norm(relative - mix[:, None]*steps, axis=1)
                nearest = distances.argmin()
                along = steps[nearest]
                if (2 < thickness < .35*self.wh[0]
                        and abs(delta @ along) <= .5*thickness*np.linalg.norm(along)
                        and distances[nearest] <= thickness*.5):
                    keys[t]["section_width"] = float(thickness/self.wh[0])
                    keys[t]["section_segment"] = segment.tolist()
            seen = sample.get("tracks")
            if isinstance(seen, dict):
                track_points = {}
                for name in sorted(landmarks, key=lambda name: landmarks[name]["station"]):
                    station = landmarks[name]["station"]
                    if station in track_points or not span[0] <= station <= span[1]:
                        continue
                    uv = self.point(t, seen.get(name))
                    if uv is not None and self.near_mask(uv[None], mask[t]):
                        track_points[station] = (name, uv.tolist())
                if track_points:
                    names, pixels = zip(*track_points.values())
                    tracks[t] = dict(frame=t, landmarks=list(names), points=list(pixels), evidence=evidence(row))
        added = {t for t in row.get("refill_frames", ()) if type(t) is int and t in self.frames and shown[t]}
        for sample in rows(row.get("samples"), 24):
            t = sample.get("frame")
            if (type(t) is not int or t not in added or t in tracks
                    or not isinstance(sample.get("tracks"), dict)):
                continue
            marks = []
            for name, descriptor in sorted(landmarks.items(), key=lambda item: item[1]["station"]):
                uv = self.point(t, sample["tracks"].get(name))
                if uv is not None and self.near_mask(uv[None], mask[t]):
                    marks.append((name, uv.tolist()))
            if marks:
                names, pixels = zip(*marks)
                tracks[t] = dict(frame=t, landmarks=list(names), points=list(pixels),
                                 evidence="Visible source stations from targeted spline refill.")
        if len(keys) < 3:
            return None
        ordered = [keys[t] for t in sorted(keys)]
        review = ordered[len(ordered) // 2]
        complete = [key for key in ordered if key["visible_span"] == [0., 1.]]
        # A complete trace must remain on the fitting side; do not substitute
        # a holdout at an endpoint if an interior partial trace is available.
        if complete == [review]:
            review = min((key for key in ordered if key != review),
                         key=lambda key: (key in (ordered[0], ordered[-1]), abs(key["frame"] - review["frame"])))
        measured = [key for key in ordered if "section_width" in key]
        if len(measured) >= 3:
            # Reserve an independent section observation even when the usual
            # axis holdout does not include a measurable cross-section.
            options = [key for key in measured if complete != [key]]
            review = min(options, key=lambda key: abs(key["frame"] - review["frame"]))
        plane = "ground" if row.get("plane") == "ground" else "view"
        coherent = [key for key in ordered if key != review and np.diff(key["visible_span"])[0] >= .55
                    and key["frame"] in tracks and len(tracks[key["frame"]]["landmarks"]) >= 2]
        section_ratio = vector(row.get("section_ratio"), 2, .25, 4.)
        section_evidence = row.get("section_evidence")
        section = (dict(section_ratio=section_ratio.tolist(), section_evidence=section_evidence[:500])
                   if section_ratio is not None and isinstance(section_evidence, str) and section_evidence.strip() else {})
        return dict(model="spline", plane=plane, section_width=float(width[0]), keys=[k for k in ordered if k != review],
                    review_keys=[review], landmarks=landmarks,
                    track_keys=[tracks[t] for t in sorted(tracks) if t != review["frame"]],
                    length_mode="fixed" if complete or len(coherent) >= 3 else "variable",
                    length_source="partial_axis_tracks" if not complete and len(coherent) >= 3 else None,
                    evidence=evidence(row), **section,
                    select_plane=True, off_plane_evidence=str(row.get("off_plane_evidence") or "")[:600],
                    expected_change="The body follows its observed curved centerline.")

    def assembly(self, row, mask, shown):
        ratio = vector(row.get("proportions"), 3, .001, 10)
        if ratio is None:
            return None
        parts, seen = [], set()
        for part in rows(row.get("parts"), 18):
            name = part.get("id")
            center = vector(part.get("center"), 3, -.5, .5)
            size = vector(part.get("size"), 3, .001, 1)
            if (not isinstance(name, str) or not name or name in seen or center is None or size is None
                    or np.any(np.abs(center) + size / 2 > .500001)):
                continue
            seen.add(name)
            parts.append(dict(id=name, center=center.tolist(), size=size.tolist()))
        if len(parts) < 2 or len(parts) != len(rows(row.get("parts"), 18)):
            return None
        landmarks = {}
        for part in rows(row.get("landmarks"), 24):
            name = part.get("id")
            local = vector(part.get("local"), 3, -.5, .5)
            if isinstance(name, str) and name and local is not None:
                landmarks[name] = local.tolist()
        keys = {}
        for sample in rows(row.get("samples"), 16):
            t, raw = sample.get("frame"), sample.get("points")
            if type(t) is not int or t not in self.frames or not shown[t] or not isinstance(raw, dict):
                continue
            points, used = [], set()
            for name, local in landmarks.items():
                uv = self.point(t, raw.get(name))
                if uv is None or tuple(local) in used:
                    continue
                used.add(tuple(local))
                points.append(dict(local=local, uv=uv.tolist()))
            if len(points) < 3 or not self.near_mask(np.array([p["uv"] for p in points]), mask[t]):
                continue
            local = np.asarray([p["local"] for p in points])
            if np.linalg.matrix_rank(local - local.mean(0)) < 2:
                continue
            keys[t] = dict(frame=t, points=points, sparse=len(points) == 3, evidence=evidence(row))
        if len(keys) < 2:
            return None
        return dict(parts=parts, size_ratio=(ratio / ratio.max()).tolist(), size_evidence=evidence(row),
                    object_sfm=True, keys=[keys[t] for t in sorted(keys)])

    def apply_representations(self, spatial, masks):
        entities = {e["id"]: e for e in spatial}
        bent = set()
        for row in self.doc.get("representations", []):
            eid, rep = row.get("entity"), row.get("representation")
            if (not isinstance(eid, str) or eid not in entities or eid not in masks or rep not in ("spline", "assembly")
                    or not evidence(row) or eid in self.report["applied"]):
                continue
            item = entities[eid]
            if item["kind"] != "box":
                continue
            shown = spatial_visibility(item, self.n)
            if rep == "spline":
                spec = self.spline(row, masks[eid], shown)
                if spec:
                    item.pop("rigid_pose", None)
                    item["axis_bend"] = spec
                    self.spline_landmarks[eid] = set(spec["landmarks"])
                    bent.add(eid)
            else:
                spec = self.assembly(row, masks[eid], shown)
                if spec:
                    item.pop("axis_bend", None)
                    item["rigid_pose"] = spec
            if spec:
                self.report["applied"][eid] = rep
                self.report["unresolved"].pop(eid, None)
            else:
                self.report["unresolved"][eid] = "Representation has insufficient valid, visible source marks"
        return bent

    def axis_rows(self, masks, valid_parts, allowances=None):
        output = []
        for row in self.doc.get("axes", []):
            eid, t = row.get("entity"), row.get("frame")
            names = [row.get("from_part"), row.get("to_part")]
            if (not isinstance(eid, str) or eid not in masks or not all(isinstance(p, str) for p in names)
                    or len(set(names)) != 2 or not set(names) <= set(valid_parts.get(eid, ())) or not evidence(row)):
                continue
            points = self.points(t, row.get("points"), 2, 2)
            if points is None:
                continue
            mask = masks[eid][t]
            yy, xx = np.nonzero(mask)
            if not len(xx):
                continue
            extents = np.array([xx.max() - xx.min() + 1, yy.max() - yy.min() + 1])
            bounds = np.array([[xx.min(), yy.min()], [xx.max(), yy.max()]])
            pads = (allowances or {}).get(eid, {})
            def supported(name, uv):
                point = uv * self.wh - .5
                allowance = pads.get(name.removesuffix("_near").removesuffix("_far"), .1)
                return bool(np.all(bounds[0] - allowance * extents <= point)
                            and np.all(point <= bounds[1] + allowance * extents))
            if not all(supported(name, uv) for name, uv in zip(names, points)):
                continue
            if np.linalg.norm((points[0] - points[1]) * self.wh) < 4:
                continue
            extra = {}
            if isinstance(row.get("extra_landmarks"), dict):
                for name in valid_parts[eid]:
                    if name in names:
                        continue
                    uv = self.point(t, row["extra_landmarks"].get(name))
                    if uv is not None and supported(name, uv):
                        extra[name] = uv.tolist()
            output.append(dict(entity_id=eid, geometry_frame=t, points=points.tolist(), parts=names,
                               extra_landmarks=extra, evidence=evidence(row)))
        self.report["axes"] = output
        return output

    def wall_rows(self, specs):
        output = []
        for row in self.doc.get("wall_regions", []):
            eid, t = row.get("entity"), row.get("frame")
            if not isinstance(eid, str) or eid not in specs or not evidence(row):
                continue
            points = self.points(t, row.get("polygon"), 3, 18)
            if points is None or abs(cv2.contourArea(points.astype(np.float32))) < 1e-4:
                continue
            output.append(dict(entity_id=eid, part_id=eid, kind="region", geometry_frame=t,
                               geometry_polygon=(points * self.wh - .5).tolist(), tool_region=True))
        self.report["structure_frames"] = sorted({row["geometry_frame"] for row in output})
        return output

    def bind_member_ends(self, strips):
        """Tie a source-visible physical end pair to one unambiguous source strip."""
        for row in self.doc.get("member_ends", ()):
            eid, t = row.get("entity"), row.get("frame")
            if not isinstance(eid, str) or eid not in strips or type(t) is not int or not evidence(row):
                continue
            marks = self.points(t, [row.get("top"), row.get("bottom")], 2, 2)
            if marks is None or not ((marks > .01) & (marks < .99)).all() or marks[1, 1]-marks[0, 1] < .05:
                continue
            candidates = []
            for member in strips[eid].get(t, []):
                polygon = np.asarray(member["polygon"], np.float32)
                midpoint = marks.mean(0)
                if cv2.pointPolygonTest(polygon, tuple(midpoint), False) < 0:
                    continue
                endpoints = np.array([polygon[2:].mean(0), polygon[:2].mean(0)])
                vertical = endpoints[1] - endpoints[0]
                if np.linalg.norm(vertical) < .025:
                    continue
                normal = np.array([-vertical[1], vertical[0]]) / np.linalg.norm(vertical)
                if np.max(abs((marks - endpoints) @ normal)) < .025:
                    candidates.append(member)
            if len(candidates) == 1:
                candidates[0]["observed_ends"] = dict(top=marks[0].tolist(), bottom=marks[1].tolist(),
                                                        evidence=evidence(row))

    def image_tracks(self, actions, spatial, masks, visibility):
        """Resolve positive visible projection samples from the selected source mask."""
        from tools.scene_data.action_constraints import reference_for
        from scene_baseline.image_track import observed_box

        by_action = {a["id"]: a for a in actions if "projection" in a["predicates"]}
        by_entity = {row["id"]: row for row in spatial}
        accepted = set()
        for row in rows(self.doc.get("image_tracks"), 12):
            identifier = row.get("action")
            action = by_action.get(identifier) if isinstance(identifier, str) else None
            frames = row.get("frames")
            measures = row.get("measures")
            if (action is None or identifier in accepted or reference_for(action, "projection") is not None
                    or row.get("entity") != action["subject"] or not evidence(row)
                    or not isinstance(frames, list) or not all(type(t) is int and t in self.frames for t in frames)
                    or not isinstance(measures, list) or not measures
                    or not all(m in ("position", "extent") for m in measures)):
                continue
            eid = action["subject"]
            if eid not in by_entity or eid not in masks:
                continue
            first, last = action["frames"][0], action["frames"][-1]
            visible = visibility[eid]
            samples = []
            for t in sorted(set(frames)):
                if first <= t <= last and visible[t]["state"] == "visible":
                    box = observed_box(masks[eid][t])
                    if box is not None:
                        samples.append(dict(frame=t, box=(box / self.wh).ravel().tolist()))
            slack = max(2, round(.25 * (last - first)))
            if len(samples) < 3 or samples[0]["frame"] > first + slack or samples[-1]["frame"] < last - slack:
                continue
            by_entity[eid].setdefault("image_tracks", []).append(dict(action_ids=[identifier],
                frames=[samples[0]["frame"], samples[-1]["frame"]], measures=sorted(set(measures)),
                evidence=evidence(row), samples=samples))
            accepted.add(identifier)
        self.report["image_track_actions"] = sorted(accepted)

    def facing_tracks(self, actions, spatial, visibility, directional):
        """Bind visible front/rear evidence to a source-derived rigid pose specification."""
        from scene_baseline.rigid_facing import FACINGS
        from tools.scene_data.action_constraints import reference_for

        by_action = {a["id"]: a for a in actions if "projection" in a["predicates"]}
        entities = {item["id"]: item for item in spatial}
        accepted = set()
        for row in rows(self.doc.get("facing_tracks"), 12):
            identifier, eid = row.get("action"), row.get("entity")
            action = by_action.get(identifier) if isinstance(identifier, str) else None
            if (action is None or identifier in accepted or row.get("entity") != action["subject"]
                    or eid not in directional or reference_for(action, "projection") is not None
                    or not evidence(row)):
                continue
            item = entities.get(eid, {})
            if item.get("rigid_pose", {}).get("front_axis") is None:
                continue
            first, last = action["frames"][0], action["frames"][-1]
            samples = {}
            for mark in rows(row.get("samples"), 16):
                t, facing = mark.get("frame"), mark.get("facing")
                if (type(t) is not int or t not in self.frames or not first <= t <= last
                        or not isinstance(facing, str) or facing not in FACINGS or not evidence(mark)
                        or visibility[eid][t]["state"] != "visible"):
                    continue
                samples[t] = dict(frame=t, facing=facing, evidence=evidence(mark))
            frames = sorted(samples)
            slack = max(2, round(.25 * (last - first)))
            if len(frames) < 3 or frames[0] > first + slack or frames[-1] < last - slack:
                continue
            item.setdefault("facing_tracks", []).append(dict(action_ids=[identifier], evidence=evidence(row),
                          frames=[frames[0], frames[-1]], samples=[samples[t] for t in frames]))
            accepted.add(identifier)
        self.report["facing_track_actions"] = sorted(accepted)

    def support_phases(self, humans, surfaces, masks):
        phases = []
        for row in self.doc.get("supports", []):
            entity, support, t = (row.get(k) for k in ("entity", "surface", "frame"))
            if (not isinstance(entity, str) or entity not in humans or not isinstance(support, str)
                    or support not in surfaces or not evidence(row)):
                continue
            uv = self.point(t, row.get("point"))
            if uv is None or not self.near_mask(uv[None], masks[entity][t]):
                continue
            local = np.argwhere(masks[entity][t])
            if not len(local) or uv[1] * self.wh[1] < np.percentile(local[:, 0], 75):
                continue
            phases.append(dict(frames=[t, t], evidence=evidence(row), relations=[
                dict(kind="supported_by", subject=entity, subject_part="foot_support", object=support,
                     object_part="surface", subject_anchor=[0, -.5, 0], basis="observed",
                     contact_scope="evidence_frames", evidence_frames=[t],
                     source_contacts=[dict(frame=t, uv=uv.tolist())], evidence=evidence(row))]))
        return phases

    def observed_support_region(self, uv, frame, outlines, shape):
        """Validate named static support against a same-frame or stable bracketed outline."""
        from scene_baseline.structure_refinement import polygon_mask

        if frame in outlines:
            return self.near_mask(uv[None], polygon_mask(outlines[frame], *shape))
        before = max((t for t in outlines if t < frame), default=None)
        after = min((t for t in outlines if t > frame), default=None)
        if before is None or after is None:
            return False
        left, right = (polygon_mask(outlines[t], *shape) for t in (before, after))
        x, y = np.clip(np.round(uv*self.wh-.5).astype(int), 0, self.wh-1)
        radius = max(3, round(.035*min(shape)))
        window = np.s_[max(0, y-radius):y+radius+1, max(0,x-radius):x+radius+1]
        overlap = left[window] & right[window]
        union = left[window] | right[window]
        return bool(overlap.sum() >= radius and overlap.sum() >= .6*union.sum() and
                    self.near_mask(uv[None], left & right))

    def part_support_phases(self, actions, subjects, targets, masks, regions):
        """Compile source-visible bottom-to-top contact between modeled parts."""
        from tools.scene_data.action_constraints import covers

        by_id = {action["id"]: action for action in actions}
        support = {}
        for row in rows(self.doc.get("part_supports"), 48):
            entity, part, target, target_part = (row.get(k) for k in ("entity", "part", "surface", "surface_part"))
            identifier, t = row.get("action"), row.get("frame")
            if not all(isinstance(value, str) for value in (entity, part, target, target_part, identifier)):
                continue
            if (entity == target or part not in subjects.get(entity, ()) or target_part not in targets.get(target, ())
                    or identifier not in by_id or not evidence(row)):
                continue
            uv = self.point(t, row.get("point"))
            if uv is None or not covers(by_id[identifier], entity, target, [t], "contact"):
                continue
            if not self.near_mask(uv[None], masks[entity][t]):
                continue
            if target in masks:
                supported = self.near_mask(uv[None], masks[target][t])
            else:
                supported = self.observed_support_region(uv, t, regions.get(target, {}), masks[entity].shape[1:])
            if not supported:
                continue
            support.setdefault((entity, part, target, target_part), {})[t] = (uv.tolist(), evidence(row))
        phases = []
        for (entity, part, target, target_part), found in support.items():
            frames = sorted(found)
            explanation = " ".join(dict.fromkeys(found[t][1] for t in frames))[:600]
            relation = dict(kind="supported_by", subject=entity, object=target,
                            subject_part=part, object_part=target_part, subject_anchor=[0, -.5, 0],
                            basis="observed", contact_scope="evidence_frames", evidence_frames=frames,
                            source_contacts=[dict(frame=t, uv=found[t][0]) for t in frames],
                            evidence=explanation)
            phases.append(dict(frames=[frames[0], frames[-1]], evidence=explanation, relations=[relation]))
        return phases

    def occlusion_phases(self, masks, solid, parts, phases, strips=None):
        from .compile_hypotheses import polygon_mask
        valid = set(masks) | set(solid)
        observed = {}
        w, h = self.wh.tolist()
        for row in self.doc.get("occlusions", []):
            front, back, t = (row.get(k) for k in ("front", "back", "frame"))
            if (not isinstance(front, str) or not isinstance(back, str) or front not in valid or back not in valid
                    or front == back or front not in masks and back not in masks or not evidence(row)):
                continue
            points = self.points(t, row.get("polygon"), 3, 16)
            if points is None or abs(cv2.contourArea(points.astype(np.float32))) < 1e-5:
                continue
            region = polygon_mask(points, h, w)
            neighborhood = cv2.dilate(region.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
            if back in masks and not (masks[back][t] & neighborhood).any():
                if row.get("back_fully_hidden") is not True or masks[back][t].sum() >= 12:
                    continue
                visible = np.flatnonzero(masks[back].sum(axis=(1, 2)) >= 12)
                before, after = visible[visible < t], visible[visible > t]
                if not len(before) or not len(after):
                    continue
                lo, hi = before[-1], after[0]
                centers = [np.argwhere(masks[back][k]).mean(0) for k in (lo, hi)]
                y, x = np.rint(centers[0] + (centers[1]-centers[0]) * (t-lo)/(hi-lo)).astype(int)
                if not neighborhood[y, x]:
                    continue
            if front in masks and not (masks[front][t] & neighborhood).any():
                continue
            if front in masks and not (masks[front][t] & region).any():
                continue
            endpoints = {}
            for k, eid in (("subject_part", front), ("object_part", back)):
                value = row.get("front_part" if k == "subject_part" else "back_part")
                if isinstance(value, str) and value in parts.get(eid, ()):
                    endpoints[k] = value
                elif eid in (strips or {}):
                    matches = []
                    for member in strips[eid].get(t, []):
                        m = polygon_mask(member["polygon"], h, w)
                        score = (region & m).sum() / max(region.sum(), 1)
                        matches.append((score, member["id"]))
                    matches.sort(reverse=True)
                    if matches and matches[0][0] > .5 and (len(matches) == 1 or matches[0][0] - matches[1][0] > .15):
                        endpoints[k] = matches[0][1]
            for endpoint, eid, fk in (("subject", front, "front_landmark"), ("object", back, "back_landmark")):
                value = row.get(fk)
                if isinstance(value, str) and value in self.spline_landmarks.get(eid, ()):
                    endpoints[endpoint + "_part"] = "occupancy"
                    endpoints[endpoint + "_landmark"] = value
            key = t, front, back, endpoints.get("subject_part"), endpoints.get("object_part")
            observed[key] = dict(kind="occludes", basis="observed", subject=front, object=back,
                                 evidence_frames=[t], source_regions=[dict(frame=t, polygon=points.tolist())],
                                 evidence=evidence(row), enforce_local_order=True, **endpoints)
        if not observed:
            return []
        # Keep the explicitly observed source patches separate from the heuristic
        # phases. Remove only the conflicting unlocalized estimate on that frame.
        for phase in phases:
            for rel in phase["relations"]:
                if rel["kind"] != "occludes" or rel.get("subject_part") or rel.get("object_part"):
                    continue
                skip = {t for t, f, b, _, _ in observed if {f, b} == {rel["subject"], rel["object"]}}
                rel["evidence_frames"] = [t for t in rel["evidence_frames"] if t not in skip]
                if "source_regions" in rel:
                    rel["source_regions"] = [r for r in rel["source_regions"] if r["frame"] not in skip]
            phase["relations"] = [r for r in phase["relations"] if r["evidence_frames"]]
        self.report["occlusions"] = len(observed)
        return [dict(frames=[t, t], evidence=r["evidence"], relations=[r]) for (t, *_), r in observed.items()]
