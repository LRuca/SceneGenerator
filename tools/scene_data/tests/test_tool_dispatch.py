"""Regression checks for autonomous dispatch through existing model contracts."""
import unittest

import numpy as np

from scene_baseline.arc_box import validate_hypothesis
from scene_baseline.rigid_pose import validate_pose
from tools.scene_data.check_dispatched_events import projected_axis_length
from tools.scene_data.dispatch_compile import Dispatch
from tools.scene_data.tool_dispatch import frame_budget, normalize_failure


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.dispatch = Dispatch(None, {}, 8, np.repeat(np.eye(3)[None], 8, axis=0),
                                 (80, 100), (80, 100), None)
        self.dispatch.frames = {0, 2, 4, 6}
        self.mask = np.zeros((8, 80, 100), bool)
        self.mask[:, 17:62, 9:91] = True

    def test_image_track_compiles_to_verified_motion_only_when_replayed(self):
        from scene_baseline.image_track import review_track, validate_tracks
        from tools.scene_data.action_constraints import build_ledger, refill_needed, verify_actions

        action = dict(id="approach", subject="actor", reference=None, frames=[0,6],
                      predicates=["projection"], required=True)
        other = dict(action, id="cross_in_front", reference="wall", predicate_references={"projection": "wall"})
        offered = dict(action="approach", entity="actor", frames=[0,2,4,6],
                       measures=["position", "extent"], evidence="The silhouette moves right and grows.")
        self.dispatch.doc["image_tracks"] = [dict(offered, action="cross_in_front"), offered]
        mask = np.zeros_like(self.mask)
        for t in range(8):
            mask[t,22-t:48+t,20+3*t:46+5*t] = True
        spatial = [dict(id="actor")]
        visibility = {"actor":[dict(state="visible") for _ in range(8)]}
        visibility["actor"][4]["state"] = "partially_visible"
        self.dispatch.image_tracks([action, other], spatial, {"actor":mask}, visibility)
        self.assertEqual(len(spatial[0]["image_tracks"]), 1)
        track, = spatial[0]["image_tracks"]
        validate_tracks([track], len(mask), np.ones(8, dtype=bool))
        self.assertEqual([sample["frame"] for sample in track["samples"]], [0,2,6])
        ledger = build_ledger([action, other], [], spatial, {}, {})
        self.assertEqual(ledger[0]["coverage"]["projection"]["status"], "compiled")
        self.assertFalse(refill_needed(ledger))
        dims = np.array([100,80])
        sequence = {t:mask[t] for t in (0,2,6)}
        samples, changes = review_track(track, sequence, dims)
        event = dict(kind="image_track", event=track, frames=samples, changes=changes)
        verdict = verify_actions(ledger, [event], {})
        self.assertEqual(verdict[0]["status"], "verified")
        self.assertEqual(verdict[1]["status"], "incomplete")
        samples, changes = review_track(track, dict.fromkeys(sequence, mask[0]), dims)
        verdict = verify_actions(ledger, [dict(event, frames=samples, changes=changes)], {})
        self.assertEqual(verdict[0]["status"], "failed")

    def test_facing_track_detects_a_body_that_does_not_turn(self):
        from scipy.spatial.transform import Rotation
        from scene_baseline.rigid_facing import review_facing_track, validate_facing_tracks
        from tools.scene_data.action_constraints import build_ledger, verify_actions

        action = dict(id="turn", subject="actor", reference=None, frames=[2,6],
                      predicates=["projection"], required=True)
        entity = dict(id="actor", rigid_pose=dict(front_axis="+z"))
        samples = [dict(frame=t, facing=f, evidence="Recognizable end or side in the source.")
                   for t,f in zip((2,4,6), ("front","side","rear"))]
        self.dispatch.doc["facing_tracks"] = [dict(action="turn", entity="actor", samples=samples,
                                                  evidence="The front turns into a profile and then a rear view.")]
        visibility = {"actor":[dict(state="visible") for _ in range(8)]}
        self.dispatch.facing_tracks([action], [entity], visibility, {"actor"})
        track, = entity["facing_tracks"]
        validate_facing_tracks([track], 8, np.ones(8,bool))
        cameras = np.repeat(np.eye(4)[None],8,axis=0)
        body = cameras.copy()
        body[:,2,3] = 4.
        body[[2,4,6],:3,:3] = Rotation.from_euler("y", [np.pi,np.pi/2,0.]).as_matrix()
        shown = dict.fromkeys((2,4,6), True)
        ledger = build_ledger([action], [], [entity], {}, {})
        frames, changes = review_facing_track(track, body, cameras, "+z", shown)
        audit = dict(kind="facing_track", event=track, frames=frames, changes=changes)
        self.assertEqual(verify_actions(ledger, [audit], {})[0]["status"], "verified")
        frames, changes = review_facing_track(track, np.repeat(body[2:3],8,axis=0), cameras, "+z", shown)
        self.assertEqual(verify_actions(ledger, [dict(audit, frames=frames, changes=changes)], {})[0]["status"], "failed")

    def test_action_dispatch_can_supply_an_opening_missing_from_plan(self):
        from tools.scene_data.compile_hypotheses import opening_phases

        action = dict(id="walk_through", subject="actor", reference="wall", predicates=["finite_crossing"])
        plan = dict(actions=[action], passages=[])
        corners = [[.35,.2],[.55,.2],[.55,.72],[.35,.72]]
        proposal = dict(action="walk_through", id="aperture", wall="wall", evidence="visible jambs",
                        views=[dict(frame=0,uv=corners[:2]+[None,None]),
                               dict(frame=4,uv=corners[:2]+[None,corners[3]]),
                               dict(frame=7,uv=corners)],
                        traversal=dict(keys=[dict(frame=t,distance=d) for t,d in ((0,-1),(2,0),(4,1))],
                                       evidence="approach then behind the wall"))
        self.dispatch.doc["opening_observations"] = [dict(proposal, id="wrong", wall="other"), proposal]
        openings = self.dispatch.opening_proposals(plan, {"wall","other"}, {"actor"})
        self.assertEqual([(o["id"], [v["frame"] for v in o["views"]]) for o in openings], [("aperture", [0,4])])
        wall = dict(id="wall", role="wall", mode="perspective", regions=[
            dict(frame=t, polygon=[[.1,.1],[.9,.1],[.9,.8],[.1,.8]]) for t in (0,4)])
        ids, phases = opening_phases(dict(plan, passages=openings), [wall], {"actor":self.mask},
                                     self.dispatch.mapping, (80,100), (80,100))
        self.assertEqual(ids, {"aperture"})
        self.assertNotIn("mode", wall)
        self.assertEqual(phases[0]["relations"][0]["reference_structure"], "wall")
        stale = dict(openings[0], views=[dict(frame=t,uv=corners) for t in (0,4)])
        self.assertEqual(self.dispatch.opening_proposals(dict(plan, passages=[stale]),
                                                       {"wall","other"}, {"actor"}), openings)

    def test_action_refill_only_updates_the_requested_predicate(self):
        from tools.scene_data.action_constraints import build_ledger
        from tools.scene_data.tool_dispatch import scope_action_refill

        base = dict(subject="actor", reference=None, frames=[0, 6], required=True)
        approach = dict(base, id="approach", predicates=["projection"])
        turn = dict(base, id="turn", predicates=["projection"])
        support = dict(base, id="land", reference="road", predicates=["contact"])
        depth = dict(base, id="pass_in_front", reference="road", frames=[2, 6], predicates=["depth_order"],
                     predicate_references={"depth_order": "railing"})
        track = dict(action_ids=["approach"], frames=[0, 6], samples=[dict(frame=t) for t in (0, 3, 6)], measures=["position"])
        ledger = build_ledger([approach, turn, support, depth], [], [dict(id="actor", image_tracks=[track])], {}, {})
        patch = dict(front="railing", back="actor", frame=4)
        candidates = dict(
            occlusions=[dict(patch, frame=0), dict(patch, front="road"), patch],
            axes=[dict(entity="actor", frame=4)],
            image_tracks=[dict(action="approach"), dict(action=[])],
            facing_tracks=[dict(action="turn"), dict(action="approach")],
            part_supports=[dict(action="land"), dict(action="turn")],
            finite_observations=[dict(action="land")],
        )
        self.assertEqual(scope_action_refill(candidates, ledger), dict(
            occlusions=[patch], axes=[], image_tracks=[], facing_tracks=[dict(action="turn")],
            part_supports=[dict(action="land")], finite_observations=[]))

    def test_action_refill_binds_a_visible_contact_to_two_existing_parts(self):
        from tools.scene_data.action_constraints import build_ledger, refill_needed

        action = dict(id="put_down", subject="parcel", reference="bench", frames=[2, 6],
                      predicates=["contact"], required=True)
        actors = {"parcel": ["base"]}
        surfaces = {"bench": ["platform"], "other": ["platform"]}
        outline = [[.2, .4], [.7, .4], [.7, .9], [.2, .9]]
        hit = dict(action="put_down", entity="parcel", part="base", surface="bench",
                   surface_part="platform", frame=4, point=[.4, .5], evidence="Visible base touches the top.")
        self.dispatch.doc["part_supports"] = [
            dict(hit, frame=0), dict(hit, surface="other"), dict(hit, part="unmodeled"), hit]
        ledger = build_ledger([action], [], [], {}, {})
        self.assertTrue(refill_needed(ledger))
        phases = self.dispatch.part_support_phases(
            [action], actors, surfaces, {"parcel": self.mask}, {"bench": {4: outline}, "other": {4: outline}})
        phase, = phases
        relation, = phase["relations"]
        self.assertEqual(relation["source_contacts"], [{"frame": 4, "uv": [.4, .5]}])
        self.assertEqual(relation["object_part"], "platform")
        ledger = build_ledger([action], phases, [], {}, {})
        self.assertEqual(ledger[0]["coverage"]["contact"]["status"], "compiled")
        self.assertFalse(refill_needed(ledger))

        stable = self.dispatch.part_support_phases([action], actors, surfaces, {"parcel": self.mask},
                                                   {"bench": {2: outline, 6: outline}})
        self.assertEqual(len(stable), 1)
        shifted = (np.asarray(outline)+[.3, 0]).tolist()
        conflicting = self.dispatch.part_support_phases([action], actors, surfaces, {"parcel": self.mask},
                                                        {"bench": {2: outline, 6: shifted}})
        self.assertEqual(conflicting, [])
        narrow = [[.34, .4], [.47, .4], [.47, .7], [.34, .7]]
        local_agreement = self.dispatch.part_support_phases(
            [action], actors, surfaces, {"parcel": self.mask}, {"bench": {2: outline, 6: narrow}})
        self.assertEqual(len(local_agreement), 1)

    def test_spline_uses_box_carrier_and_keeps_a_holdout(self):
        self.dispatch.doc["representations"] = [
            dict(entity="body", representation="spline", evidence="The visible centerline bends.",
                 section_width=.2, landmarks=[dict(id="front", station=.2, span=[0, .4])],
                 samples=[dict(frame=t, axis=[[.15, .4], [.3, .5], [.5, .52], [.75, .4]],
                               tracks={"front": [.3, .5]})
                          for t in (0, 2, 4, 6, 7)])]
        elements = [dict(id="body", kind="box", rigid_pose={})]
        self.assertEqual(self.dispatch.apply_representations(elements, {"body": self.mask}), {"body"})
        self.assertNotIn("rigid_pose", elements[0])
        spec = elements[0]["axis_bend"]
        validate_hypothesis(spec, np.ones(8, bool))
        self.assertEqual({k["frame"] for k in spec["keys"]} | {k["frame"] for k in spec["review_keys"]}, {0, 2, 4, 6})
        self.assertTrue(all(key["landmarks"] == ["front"] for key in spec["track_keys"]))
        self.assertNotIn(spec["review_keys"][0]["frame"], [key["frame"] for key in spec["track_keys"]])

    def test_spline_partial_traces_need_no_invented_full_length(self):
        partial = [.2, .8]
        row = dict(evidence="The center bends behind a blocker.", section_width=.12,
                   samples=[dict(frame=t, axis=[[.24, .4], [.3, .5], [.5, .52], [.66, .4]],
                                 visible_span=partial) for t in (0, 2, 4)])
        choice = self.dispatch.spline(row, self.mask, np.ones(8, bool))
        self.assertEqual(choice["length_mode"], "variable")
        row["samples"][1]["visible_span"] = [0., 1.]
        choice = self.dispatch.spline(row, self.mask, np.ones(8, bool))
        self.assertEqual(choice["length_mode"], "fixed")
        self.assertIn(2, [key["frame"] for key in choice["keys"]])

    def test_assembly_reuses_existing_rigid_contract(self):
        axes = [[-.4, -.1, 0.], [-.4, .1, 0.], [.4, .1, 0.], [.4, -.1, 0.]]
        image = [[.15, .65], [.15, .35], [.85, .35], [.85, .65]]
        row = dict(entity="prop", representation="assembly", evidence="Two separated rails.",
                   proportions=[1, .3, .2],
                   parts=[dict(id=f"rail{i}", center=[0, 0, z], size=[1, .25, .2])
                          for i, z in enumerate((-.3, .3))],
                   landmarks=[dict(id=str(i), local=p) for i, p in enumerate(axes)],
                   samples=[dict(frame=t, points={str(i): p for i, p in enumerate(image)}) for t in (0, 4)])
        pose = self.dispatch.assembly(row, self.mask, np.ones(8, bool))
        validate_pose(pose, np.ones(8, bool))
        self.assertEqual(len(pose["parts"]), 2)
        row["parts"][0]["size"] = [2, 1, 1]
        self.assertIsNone(self.dispatch.assembly(row, self.mask, np.ones(8, bool)))

    def test_local_ownership_uses_source_patch_and_infers_repeated_member(self):
        patch = [[.46, .34], [.50, .34], [.50, .68], [.46, .68]]
        self.dispatch.doc["occlusions"] = [
            dict(frame=4, front="row", back="actor", polygon=patch, evidence="A member crosses the moving body."),
            dict(frame=5, front="row", back="actor", polygon=patch, evidence="Frame outside offered views."),
            dict(frame=4, front="unknown", back="actor", polygon=patch, evidence="Unknown identity."),
        ]
        phases = self.dispatch.occlusion_phases({"actor": self.mask}, {"row"}, {"row": ["post"]}, [],
                                                {"row": {4: [dict(id="post", polygon=patch)]}})
        self.assertEqual(len(phases), 1)
        rel = phases[0]["relations"][0]
        self.assertEqual(rel["subject_part"], "post")
        self.assertTrue(rel["enforce_local_order"])

    def test_failure_dispatch_keeps_supported_frames_and_reports_reversed_axis(self):
        failure = normalize_failure(dict(stage="landmarks", entity="actor", frames=[6, -1, 6, 10, True],
                                         evidence="The axis points in the opposite direction."), 8)
        self.assertEqual(failure["frames"], [6])
        frames = frame_budget(49, [17], [9, 15, 18])
        self.assertTrue({16, 17, 18} <= set(frames))
        self.assertLess(projected_axis_length([[8, 9], [1, 1]], [[1, 1], [8, 9]])["along"], 0)


    def test_review_prose_frames_keep_valid_stage_without_an_unbound_identity(self):
        failure = normalize_failure(dict(stage="representation", entity="noncanonical description",
                                         frames="f2, f6–7, f90", evidence="The visible axis bends."), 8, {"actor"})
        self.assertEqual(failure["frames"], [2, 6])
        self.assertIsNone(failure["entity"])


    def test_axis_preserves_observed_parts_just_outside_incomplete_mask(self):
        mask = self.mask.copy()
        mask[:, :, :30] = False
        self.dispatch.doc["axes"] = [dict(entity="actor", frame=0, from_part="left", to_part="right",
                                          points=[[.16, .5], [.81, .5]], evidence="Both ends are visible.")]
        self.assertEqual(self.dispatch.axis_rows({"actor": mask}, {"actor": ["left", "right"]}), [])
        accepted = self.dispatch.axis_rows({"actor": mask}, {"actor": ["left", "right"]}, {"actor": {"left": .5}})
        self.assertEqual(len(accepted), 1)


    def test_degenerate_camera_estimate_keeps_other_valid_inliers(self):
        from unittest.mock import patch

        import cv2

        from scene_baseline.camera_calibration import background_inliers

        points = np.zeros((16, 2))
        expected = np.arange(16) % 2 == 0
        with patch.object(cv2, "findHomography", return_value=(np.eye(3), expected[:, None])), \
                patch.object(cv2, "findFundamentalMat", side_effect=cv2.error("degenerate")):
            np.testing.assert_array_equal(background_inliers(points, points), expected)


    def test_identity_recovery_verifies_both_positive_and_negative_points(self):
        from tools.scene_data.observation_evidence import seed_membership

        candidates = np.zeros((3, 12, 12), bool)
        candidates[0, 4, 4] = True
        candidates[1, 4, 4] = candidates[1, 8, 8] = True
        np.testing.assert_array_equal(seed_membership(candidates, [[.36, .36], [.72, .72]], [1, 0]),
                                      [True, False, False])
