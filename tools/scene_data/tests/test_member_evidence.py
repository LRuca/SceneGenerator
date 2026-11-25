import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scene_baseline.member_geometry import consistent_axes, match_inventory, refine, validate_members
from tools.scene_data.inspect_members import choose_views, normalize
from tools.scene_data.refit_repeated_parts import changed_bindings, corroborated_member_marks


def row_scene():
    frames, h, w = 6, 180, 320
    cameras = np.repeat(np.eye(4)[None], frames, axis=0)
    cameras[:, 0, 3] = np.linspace(-.24,.24,frames)
    intrinsics = np.repeat(np.array([[205,0,160], [0,205,90], [0,0,1.]])[None], frames, axis=0)
    arrays = dict(depth=np.ones((frames,h,w)), c2w=cameras, K=intrinsics)
    root = np.eye(4)
    root[:3, :3] = np.diag([1,-1,-1])
    root[:3, 3] = [.14,-.12,4.2]
    true = root.copy()
    true[:3, :3] = root[:3, :3] @ Rotation.from_euler("y", .55).as_matrix()
    true[:3, 3] = [.04,.03,4.2]
    parts, evidence = [], []
    for i, (x, offset) in enumerate(zip([-1.,-.35,.35,1.], [0.,.12,-.10,0.])):
        member = f"post_{i}"
        matrix = np.diag([.05, 1.35, .05, 1.])
        matrix[0, 3] = x
        parts.append(dict(id=member, kind="box", canonical_to_entity=matrix.tolist()))
        local = np.array([[x+offset,.45,0,1], [x+offset,-.55,0,1], [x+offset,.16,0,1]])
        for t in range(frames):
            points = local @ (np.linalg.inv(cameras[t]) @ true)[:3].T @ intrinsics[t].T
            top, bottom, features = ((points[:,:2]/points[:,2:]+.5)/[w,h]).tolist()
            # Only one end can be seen in some views. Partial spans are inequalities.
            middle = ((np.asarray(top)+np.asarray(bottom))/2).tolist()
            witness = dict(member=member, frame=t, evidence="visible source axis and recurring fitting",
                           axis=[top,bottom], landmark=dict(name="fitting",point=features))
            if t%2:
                witness.update(bottom=bottom, axis=[middle,bottom])
            else:
                witness.update(top=top, axis=[top,middle])
            evidence.append(witness)
    return dict(parts=parts, entity_to_world=[root.tolist()]), arrays, evidence


class MemberEvidenceTests(unittest.TestCase):
    def test_inventory_samples_named_interactions_outside_the_strip_window(self):
        from tools.scene_data.member_inventory import inventory_frames

        occupied = np.zeros((24, 90, 120), dtype=bool)
        polygon = [[.2, .2], [.25, .2], [.25, .8], [.2, .8]]
        tracks = {str(t): [dict(id="member", polygon=polygon)] for t in range(8)}
        overview = inventory_frames(tracks, occupied)
        focused = inventory_frames(tracks, occupied, interaction_frames=[13, 16, 18, 21, 32])
        self.assertTrue(set(overview) <= set(focused))
        self.assertIn(21, focused)
        self.assertTrue(any(t in focused for t in (13, 16, 18)))
        self.assertNotIn(32, focused)
        self.assertLessEqual(len(focused), len(overview)+3)

    def test_interaction_inventory_candidate_preserves_verified_actions(self):
        from tools.scene_data.run_auto import compare_member_actions

        def ledger(crop, crossing, depth):
            return dict(actions=[dict(id=name, required=True, status=value) for name, value in
                                 zip(("crop", "crossing", "depth"), (crop, crossing, depth))])

        before = ledger("verified", "failed", "failed")
        after = ledger("failed", "verified", "verified")
        result = compare_member_actions(before, after)
        self.assertFalse(result["adopted"])
        self.assertEqual(result["lost"], ["crop"])
        self.assertTrue(compare_member_actions(before, ledger("verified", "verified", "failed"))["adopted"])
        self.assertFalse(compare_member_actions(before, before)["adopted"])

    def test_recovers_perspective_and_nonuniform_spacing_with_partial_ends(self):
        entity, arrays, evidence = row_scene()
        validate_members(dict(entity, member_evidence=evidence), len(arrays["depth"]))
        fitted, report = refine(entity, arrays, evidence)
        self.assertTrue(report["applied"], report)
        self.assertEqual(report["shared_landmarks"], ["fitting"])
        self.assertEqual(report["held_out_frames"], [1, 4])
        self.assertLess(max(report["after_px"].values()), 1.2)
        centers = [p["canonical_to_entity"][0][3] for p in fitted["parts"]]
        self.assertGreater(np.ptp(np.diff(centers)), .15)
        self.assertGreater(abs(fitted["entity_to_world"][0][2][0]), .4)

    def test_leave_conflicting_held_out_members_unchanged(self):
        entity, arrays, evidence = row_scene()
        for row in evidence:
            if row["frame"] in [1,4]:
                for point in [*row["axis"], row["landmark"]["point"], row.get("bottom",row.get("top"))]:
                    point[0] += .20
        _, report = refine(entity, arrays, evidence)
        self.assertFalse(report["applied"])
        self.assertIn(report["reason"], ("held_out_error_did_not_improve", "held_out_member_regressed"))

    def test_backtracks_when_full_update_regresses_a_held_out_member(self):
        entity, arrays, evidence = row_scene()
        for row in evidence:
            if row["frame"] in (1, 4) and row["member"] == "post_2":
                for point in (*row["axis"], row["landmark"]["point"], row.get("bottom", row.get("top"))):
                    point[0] += .07
        _, report = refine(entity, arrays, evidence)
        self.assertTrue(report["applied"], report)
        self.assertLess(report["geometry_step_fraction"], 1.)
        self.assertEqual(report["rejected_steps"][0]["reason"], "held_out_member_regressed")
        for name, before in report["before_px"].items():
            self.assertLessEqual(report["after_px"][name], before + max(1.5, .20*before))

    def test_shared_fit_preserves_previously_observed_ends(self):
        entity, arrays, evidence = row_scene()
        root = np.asarray(entity["entity_to_world"][0])
        part = np.asarray(entity["parts"][-1]["canonical_to_entity"])
        h,w = arrays["depth"].shape[1:]
        retained = []
        for t in (0,2,5):
            transform = arrays["K"][t] @ (np.linalg.inv(arrays["c2w"][t]) @ root @ part)[:3]
            projected = np.array([[0,.5,0,1], [0,-.5,0,1]]) @ transform.T
            ends = ((projected[:,:2]/projected[:,2:]+.5)/[w,h]).tolist()
            retained.append(dict(frame=t, member="post_3", axis=ends, top=ends[0], bottom=ends[1],
                                 evidence="physical ends from earlier view"))
        _, report = refine(entity, arrays, evidence[:-6], retained)
        self.assertIn("post_3", report["retained_before_px"])
        self.assertLessEqual(report["retained_after_px"]["post_3"], 1.5)
        self.assertEqual(len(report["before_px"]), 3)

    def test_binding_gate_preserves_prior_assignments(self):
        previous = {"track_1": "part_1", "track_2": "part_2", "track_3": "part_3"}
        reassigned = {"track_1": "part_1", "track_2": "part_4", "track_4": "part_2"}
        self.assertEqual(changed_bindings(previous, reassigned), {"track_2": "part_2"})
        self.assertEqual(changed_bindings(previous, dict(previous, track_4="part_4")), {})

    def test_camera_compensated_axes_reject_slot_switch(self):
        entity, arrays, rows = row_scene()
        rows = [row for row in rows if row["member"] == "post_1"]
        rows[-1]["axis"] = [[x+.11, y] for x, y in rows[-1]["axis"]]
        kept = consistent_axes(entity, arrays, rows)
        self.assertEqual([row["frame"] for row in kept], list(range(5)))

    def test_camera_compensated_axes_reject_equally_supported_identities(self):
        entity, arrays, rows = row_scene()
        rows = [row for row in rows if row["member"] == "post_1"]
        for row in rows[3:]:
            row["axis"] = [[x+.12, y] for x, y in row["axis"]]
        self.assertEqual(consistent_axes(entity, arrays, rows), [])

    def test_camera_compensated_axes_reject_duplicate_identity(self):
        entity, arrays, rows = row_scene()
        near = [row for row in rows if row["member"] == "post_1"]
        duplicate = [dict(row, member="post_0") for row in near]
        kept = consistent_axes(entity, arrays, [*duplicate, *near])
        self.assertEqual({row["member"] for row in kept}, {"post_1"})

    def test_inventory_matches_across_cameras_without_using_track_names(self):
        entity, arrays, rows = row_scene()
        root = np.asarray(entity["entity_to_world"][0])
        h, w = arrays["depth"].shape[1:]
        tracks = []
        for i in (1, 2):
            part = np.asarray(entity["parts"][i]["canonical_to_entity"])
            for frame in (0, 2, 5):
                camera = arrays["K"][frame] @ (np.linalg.inv(arrays["c2w"][frame]) @ root @ part)[:3]
                points = np.array([[0, .5, 0, 1], [0, -.5, 0, 1]]) @ camera.T
                axis = (points[:, :2] / points[:, 2:] + .5) / [w, h]
                tracks.append(dict(member=f"independent_{i}", frame=frame, axis=axis.tolist()))
        accepted, report = match_inventory(entity, arrays, tracks)
        self.assertEqual(len(accepted), 6)
        self.assertEqual({row["member"] for row in accepted}, {"post_1", "post_2"})
        self.assertEqual(report["independent_1"]["member"], "post_1")

        switched = tracks[:2] + [dict(tracks[-1], member="independent_1")] + tracks[3:]
        accepted, report = match_inventory(entity, arrays, switched)
        self.assertEqual({row["member"] for row in accepted}, {"post_2"})
        self.assertEqual(report["independent_1"]["status"], "assignment_ambiguous")

        duplicate = [dict(row, member="duplicate") for row in tracks[:3]]
        accepted, report = match_inventory(entity, arrays, tracks + duplicate)
        self.assertEqual({row["member"] for row in accepted}, {"post_2"})
        self.assertEqual(report["duplicate"]["status"], "competing_visible_tracks")

    def test_complete_view_order_recovers_a_misaligned_template(self):
        entity, arrays, rows = row_scene()
        tracks = [dict(row, member=row["member"].replace("post", "visible")) for row in rows]
        entity["entity_to_world"][0][0][3] += .7
        accepted, report = match_inventory(entity, arrays, tracks)
        self.assertEqual(len(accepted), len(rows))
        self.assertEqual(report["visible_0"]["member"], "post_0")
        self.assertEqual(report["visible_3"]["status"], "matched_by_complete_view_order")

        for row in tracks:
            if row["frame"] == 5 and row["member"] in ("visible_0", "visible_1"):
                row["member"] = "visible_1" if row["member"] == "visible_0" else "visible_0"
        _, report = match_inventory(entity, arrays, tracks)
        self.assertTrue(all(item["status"] != "matched_by_complete_view_order" for item in report.values()))

    def test_aligned_partial_views_can_confirm_two_complete_inventories(self):
        entity, arrays, rows = row_scene()
        entity["entity_to_world"][0][0][3] += .7
        tracks = [dict(row, member=row["member"].replace("post", "visible")) for row in rows
                  if row["frame"] in (0, 2, 4, 5)
                  and (row["frame"], row["member"]) not in {(0, "post_1"), (2, "post_2")}]
        accepted, report = match_inventory(entity, arrays, tracks)
        self.assertEqual(len(accepted), len(tracks))
        self.assertEqual(report["visible_0"]["status"], "matched_by_complete_view_order")
        inconsistent = [dict(r, member={"visible_0": "visible_3", "visible_3": "visible_0"}.get(r["member"], r["member"]))
                        if r["frame"] == 0 else r for r in tracks]
        _, report = match_inventory(entity, arrays, inconsistent)
        self.assertTrue(all(row["status"] != "matched_by_complete_view_order" for row in report.values()))

    def test_inventory_keeps_only_local_marks_on_the_same_shaft(self):
        inventory = [dict(member="first", frame=t, axis=[[.2, .1], [.22, .8]]) for t in (1, 2)]
        good = dict(member="first", frame=1, axis=[[.201, .15], [.221, .75]],
                    landmark=dict(name="seam", point=[.21, .5]), bottom=[.34, .81])
        competing = dict(good, frame=2, axis=[[.28, .15], [.3, .75]])
        merged = corroborated_member_marks(inventory, [good, competing], (180, 320))
        self.assertEqual(merged[0]["landmark"], good["landmark"])
        self.assertNotIn("bottom", merged[0])
        self.assertEqual(merged[1], inventory[1])

    def test_view_choice_favors_unanchored_member(self):
        frames = {}
        for t in range(5):
            frames[t] = [
                dict(id="first", polygon=[[.1,.05],[.12,.05],[.12,.92],[.1,.92]]),
                dict(id="second", polygon=[[.39,.2],[.41,.2],[.41,.8],[.39,.8]], observed_ends=True),
            ]
        occupied = np.zeros((5,100,200), bool)
        occupied[0,:,12:28] = True
        picked = choose_views(frames, occupied, np.array([200,100]),
                             np.repeat(np.eye(4)[None],5,axis=0), budget=1)
        self.assertEqual(list(picked), ["first"])
        self.assertNotIn(0, [v["frame"] for v in picked["first"]])

    def test_visible_axis_only_when_end_is_cropped(self):
        image = np.zeros((120,240,3), np.uint8)
        image[:104,47:53] = 220
        view = dict(frame=4, member="a", axis=np.array([[48,0],[48,105]]),
                    lo=np.array([30,0]), hi=np.array([72,120]), pad=18.)
        row = dict(axis=[[.45,.03],[.45,.85]], top=[.45,0], bottom=[.45,.87], evidence="bright narrow strip")
        result = normalize(row, view, image, np.zeros((120,240),bool))
        self.assertIsNotNone(result)
        self.assertNotIn("top", result)
        self.assertIn("bottom", result)
        self.assertAlmostEqual(result["axis"][0][0], .2083, delta=.013)


if __name__ == "__main__":
    unittest.main()
