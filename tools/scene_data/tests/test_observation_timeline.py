import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_baseline.storage import read_json, reference, write_json
from scene_baseline.visibility_transition import bridge_source_timeline
from tools.scene_data.compile_hypotheses import mark_human_occlusions
from tools.scene_data.fit_checkpoints import Checkpoints
from tools.scene_data.observation_timeline import frame_observations, relation_timeline, review_focus
from tools.scene_data.observed_passages import observed_passages


class ObservationTimelineTest(unittest.TestCase):
    def test_measured_handoff_does_not_extend_either_occluder_in_time(self):
        def phase(subject, frames):
            return dict(frames=[0, 5], relations=[
                dict(kind="occludes", basis="observed", subject=subject, object="actor",
                     evidence_frames=frames, evidence="source edge")])
        phases, relations = relation_timeline([phase("wall", [1, 2]), phase("person", [2, 3])], 6)
        self.assertEqual([row["frames"] for row in phases], [[1, 2], [2, 3]])
        masks = np.ones((6, 4, 4), bool)
        masks[2:4] = False
        rows = frame_observations("actor", masks, masks.any((1, 2)), [], relations)
        self.assertEqual(rows[2]["state"], "fully_occluded")
        self.assertEqual({row["subject"] for row in rows[2]["occluders"]}, {"wall", "person"})
        self.assertEqual(rows[4]["state"], "visible")
        subjects, obstacles, focus, video = review_focus({"actor": rows}, {}, [], [])
        self.assertEqual((subjects, obstacles, video), ({"actor"}, {"wall", "person"}, True))
        self.assertIn(2, focus)

    def test_focus_keeps_both_edges_and_middle_of_a_bracketed_missing_span(self):
        frames = [dict(frame=t, state="unknown" if 4 <= t <= 7 else "visible",
                       visible_pixels=0 if 4 <= t <= 7 else 10, occluders=[],
                       absence_hypothesis="unresolved_path" if 4 <= t <= 7 else None)
                  for t in range(12)]
        subjects, _, focus, detailed = review_focus({"actor": frames}, {}, [], [])
        self.assertEqual(subjects, {"actor"})
        self.assertEqual(focus[:3], [3, 6, 8])
        self.assertTrue(detailed)

    def test_cutoff_is_excluded_from_human_landmark_evidence(self):
        key = dict(frame=0, landmarks=dict(head=[.4, .2], ankle=[.4, .54]), inferred=["ankle"])
        item = dict(keyframes=[key])
        mark_human_occlusions(item, [dict(possible_crop_sides=[], occluders=[
            dict(polygon=[[.3, .55], [.5, .55], [.5, .8], [.3, .8]])])], 100, 100)
        self.assertEqual(key["unobserved"], ["ankle"])

    def test_gap_requires_source_coverage_by_the_modeled_blockers(self):
        poses = np.repeat(np.eye(4)[None], 6, axis=0)
        poses[-1, 0, 3] = 5
        actor = dict(id="actor", motion="rigid", entity_to_world=poses.tolist(),
                     renderable=[True, False, False, False, False, True])
        other = [dict(id=eid) for eid in ["wall", "person"]]
        scene = dict(entities=[actor, *other])
        observations = [dict(visible_pixels=int(t in (0, 5)), occluders=[])
                        for t in range(6)]
        observations[1]["occluders"] = [dict(subject="wall")]
        observations[4]["occluders"] = [dict(subject="person")]
        a = dict(times_s=np.arange(6), c2w=poses)
        with patch("scene_baseline.visibility_transition.scene_parts",
                   side_effect=lambda scene, t: [dict(entity_id=e["id"]) for e in scene["entities"]]), patch(
                       "scene_baseline.visibility_transition.render_parts", side_effect=lambda parts, *args: (
                           np.array([[2 if parts[0]["entity_id"] == "actor" else 1]]), np.array([[0]]))):
            rows = bridge_source_timeline(scene, actor, dict(frames=[1, 4], basis="unresolved_path"),
                                          observations, a, poses, 1, 1)
        self.assertEqual([row["occluders"] for row in rows], [["wall"], ["wall"], ["person"], ["person"]])
        self.assertEqual(actor["renderable"], [True]*6)
        np.testing.assert_allclose(np.asarray(actor["entity_to_world"])[:, 0, 3], np.arange(6))

    def test_member_crossing_requires_order_and_track_on_both_sides(self):
        def member(x, eid):
            return dict(id=eid, polygon=[[x-.01, .8], [x+.01, .8], [x+.01, .2], [x-.01, .2]])
        strips = {"row": {t: [member(.3, "first"), member(.6, "second")] for t in range(5)}}
        track = [dict(frame=t, landmarks=["head"], points=[[x, .5]]) for t, x in ((0, .2), (4, .5))]
        actor = dict(id="actor", axis_bend=dict(model="spline", track_keys=track))
        local = {("actor", 1): [dict(subject="row", subject_part="first", object_landmark="head")]}
        self.assertEqual(observed_passages([actor], strips, {}), [])
        phases = observed_passages([actor], strips, local)
        self.assertEqual(len(phases), 1)
        event = phases[0]["passage_events"][0]
        self.assertEqual((event["object_part"], event["axis"], event["side"]), ("first", "x", "far"))
        self.assertEqual(event["crossings"], [dict(part="occupancy", landmark="head", frames=[0, 4],
                                                  witness_frame=1, witness_strength=2)])

    def test_source_text_artifacts_are_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            evidence = {"note": "人物经过障碍物 — 地面接触"}
            write_json(path, evidence)
            self.assertEqual(read_json(path), evidence)
            self.assertIn("地面".encode("utf-8"), path.read_bytes())

    def test_checkpoint_reuses_only_when_content_and_code_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(name, evidence, parent):
                out = root / name
                write_json(out / "code_snapshot/snapshot.json", dict(files={"fit.py": "hash"}))
                checks = Checkpoints(out, parent)
                destination = out / "stage"
                reused = checks.run("fit", evidence, destination, lambda: write_json(
                    destination / "scene.json", {"frames": 1}), required=["scene.json"])
                checks.save()
                return reused, {"evidence": {"fit_checkpoints": reference(checks.path)}}
            reused, parent = run("first", {"observations": 1}, {})
            self.assertFalse(reused)
            reused, _ = run("second", {"observations": 1}, parent)
            self.assertTrue(reused)
            reused, _ = run("third", {"observations": 2}, parent)
            self.assertFalse(reused)
