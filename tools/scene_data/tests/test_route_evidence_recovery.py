import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_baseline.corridor_retiming import enforce_crossing_windows, ordered_progress
from tools.scene_data.observed_passages import observed_passages
from tools.scene_data.route_acceptance import assessment, compare_candidates
from tools.scene_data.route_evidence import identify_member, verified_routes, verify_axis


def quad(x, w=.012):
    return [[x-w,.05],[x+w,.05],[x+w,.94],[x-w,.94]]


class RouteEvidenceRecovery(unittest.TestCase):
    def test_verified_thin_member_inside_wide_occlusion_region(self):
        thin = dict(id="thin", polygon=quad(.23, .006))
        region = [[.18, .4], [.29, .4], [.29, .6], [.18, .6]]
        self.assertIsNone(identify_member(region, [thin], 200, 400))
        self.assertEqual(identify_member(region, [thin], 200, 400, {"thin"}), "thin")
        rival = dict(id="rival", polygon=quad(.27, .006))
        self.assertIsNone(identify_member(region, [thin, rival], 200, 400, {"thin", "rival"}))
        short = dict(id="short", polygon=[[.22, .42], [.24, .42], [.24, .46], [.22, .46]])
        self.assertIsNone(identify_member(region, [short], 200, 400, {"short"}))

    def test_complete_inventory_recovers_unbound_source_identity(self):
        tracks = {"row": {"3": [dict(id="old", polygon=quad(.3))]}}
        bindings = {"row": {"old": "post"}}
        relation = dict(kind="occludes", subject="actor", object="row", object_part="unbound",
                        enforce_local_order=True, source_regions=[dict(frame=3, polygon=quad(.2))])
        passage = dict(object="row", object_part="unbound", source_candidate=True)
        document = dict(groups=[dict(phases=[dict(relations=[relation], passage_events=[passage])])])
        mark = dict(member="post", frame=3, axis=[[.2, .05], [.2, .94]])
        spec = dict(verified_inventory=[mark], member_evidence=[], parts=[{"id": "unbound"}])
        corrected, _, _, _, _ = verified_routes(document, tracks, bindings, {"row": spec})
        self.assertEqual(corrected["groups"][0]["phases"][0]["relations"][0]["object_part"], "unbound")

        spec["inventory_complete"] = True
        corrected, frames, mapping, evidence, aliases = verified_routes(document, tracks, bindings, {"row": spec})
        self.assertEqual(mapping["row"], {"verified:post": "post"})
        self.assertEqual(aliases["row"], mapping["row"])
        self.assertEqual(frames["row"]["3"][0]["id"], "verified:post")
        self.assertEqual(evidence["row"]["member_evidence"][0]["member"], "verified:post")
        phase = corrected["groups"][0]["phases"][0]
        self.assertNotIn("object_part", phase["relations"][0])
        self.assertEqual(phase["relations"][0]["source_regions"], relation["source_regions"])
        self.assertEqual(phase["passage_events"], [])
        self.assertEqual(relation["object_part"], "unbound")

    def test_required_action_depth_order_takes_priority_over_diagnostic_iou(self):
        rel = dict(kind="occludes", event=dict(kind="occludes", basis="observed", subject="actor",
                   object="row", evidence_frames=[0], action_ids=["action"]),
                   frames=[dict(frame=0, source_region_overlap=6, source_region_subject_in_front=0)])
        fixed = dict(rel, frames=[dict(frame=0, source_region_overlap=6, source_region_subject_in_front=6)])
        spatial = dict(action_ledger=[dict(id="action", required=True, subject="actor",
            reference="row", frames=[0], predicates=["depth_order"],
            coverage={"depth_order": {"constraints": ["relation"]}})])
        candidates = {"higher_iou": Path("one/scene.json"), "correct_order": Path("two/scene.json")}
        measured = [dict(events=[event], source_occupancy_iou={"actor": score})
                    for event,score in ((rel,.7), (fixed,.6))]
        with patch("scene_baseline.event_review.review"), patch(
                "tools.scene_data.route_acceptance.read_json", side_effect=measured):
            chosen, scores = compare_candidates(candidates, [], spatial)
        self.assertEqual(chosen, "correct_order")
        self.assertEqual(scores["higher_iou"]["required_actions"], {"action": "failed"})

    def test_best_failed_route_retains_a_verified_required_action(self):
        ledger = [dict(id=name, required=True, subject="actor", reference="row", frames=[0],
                       predicates=["depth_order"], coverage={"depth_order": {"constraints": ["relation"]}})
                  for name in ("first", "second")]
        candidates = {"higher_iou": Path("one/scene.json"), "verified_action": Path("two/scene.json")}
        def evidence(front_pixels):
            return [dict(kind="occludes", event=dict(kind="occludes", basis="observed", subject="actor",
                         object="row", evidence_frames=[0], action_ids=[a["id"]]),
                         frames=[dict(frame=0, source_region_overlap=6, source_region_subject_in_front=count)])
                    for a, count in zip(ledger, front_pixels)]

        measured = [dict(events=evidence([0, 0]), source_occupancy_iou={"actor": .7}),
                    dict(events=evidence([6, 0]), source_occupancy_iou={"actor": .4})]
        with patch("scene_baseline.event_review.review"), patch(
                "tools.scene_data.route_acceptance.read_json", side_effect=measured):
            chosen, scores = compare_candidates(candidates, [], dict(action_ledger=ledger))
        self.assertEqual(chosen, "verified_action")
        self.assertEqual(scores[chosen]["required_actions"], {"first": "verified", "second": "failed"})

    def test_failed_routes_prefer_visual_diagnostic_without_overruling_events(self):
        candidates = {"shared": Path("shared/scene.json"), "local": Path("local/scene.json")}
        failure = dict(kind="continuous_crop", entity="actor", event=dict(side="left"),
                       frames=[dict(frame=4, matches=False)])
        shared = dict(events=[failure], source_occupancy_iou={"actor": .4})
        local = dict(events=[failure], source_occupancy_iou={"actor": .6})
        with patch("scene_baseline.event_review.review"), patch(
                "tools.scene_data.route_acceptance.read_json", side_effect=[shared, local]):
            chosen, scores = compare_candidates(candidates, [], {})
        self.assertEqual(chosen, "local")
        self.assertEqual(scores[chosen]["status"], "event_failed")
        shared["events"] = []
        with patch("scene_baseline.event_review.review"), patch(
                "tools.scene_data.route_acceptance.read_json", side_effect=[shared, local]):
            chosen, _ = compare_candidates(candidates, [], {})
        self.assertEqual(chosen, "shared")

    def test_color_ridge_requires_visible_pixels_and_consistent_patch(self):
        rgb = np.zeros((100,200,3), np.float32)
        rgb[:,37:44] = .9
        rgb[:,24:29] = 1.
        occupied = np.zeros(rgb.shape[:2], bool)
        occupied[40:65,35:46] = True
        hint = [np.array([[37,43],[44,43],[44,62],[37,62]])]
        axis, _, support = verify_axis(rgb,occupied,np.array([[36.,0.],[36.,99.]]),16,5.,hint)
        self.assertAlmostEqual(axis[0,0],40.,delta=3.)
        self.assertGreater(support,15)
        occupied[:,35:46] = True
        self.assertIsNone(verify_axis(rgb,occupied,np.array([[36.,0.],[36.,99.]]),16,5.,hint))

    def test_nearby_unambiguous_patch(self):
        strips = [dict(id="first",polygon=quad(.2)),dict(id="second",polygon=quad(.4))]
        region = [[.188,.4],[.212,.4],[.212,.6],[.188,.6]]
        self.assertEqual(identify_member(region,strips,100,200),"first")
        self.assertIsNone(identify_member(region,[strips[0],dict(strips[0],id="rival")],100,200))

    def test_late_named_contact_constrains_side_without_claiming_crossing(self):
        points = [dict(frame=0, landmarks=["front"], points=[[.49,.50]]),
                  dict(frame=4, landmarks=["front"], points=[[.27,.50]]),
                  dict(frame=6, landmarks=["front"], points=[[.208,.50]])]
        actor = dict(id="actor",axis_bend=dict(model="spline",track_keys=points))
        strips = {"row":{t:[dict(id="p0",polygon=quad(.2)),dict(id="p1",polygon=quad(.6))]
                         for t in (0,4,6)}}
        rel = {("row",6):[dict(subject="actor",object_part="p0",subject_landmark="front",
                               polygon=[[.185,.4],[.220,.4],[.220,.6],[.185,.6]])]}
        self.assertEqual(observed_passages([actor],strips,rel),[])
        proof = {("row","p0",6)}
        output = observed_passages([actor],strips,rel,allow_side_only=proof)
        event = output[0]["passage_events"][0]
        crossing = event["crossings"][0]
        self.assertEqual((event["object_part"],event["side"],event["axis"]),("p0","near","-x"))
        self.assertTrue(crossing["side_only"])
        report = dict(kind="passage",event=event,crossings=[dict(location=crossing,hits=[],side_at_witness=True)])
        self.assertEqual(assessment([report])["required_failures"],[])
        occlusion = dict(kind="occludes",event=dict(subject="actor",object="row",subject_part="occupancy",
                         object_part="p0",subject_landmark="front",enforce_local_order=True),
                         frames=[dict(frame=6,source_region_overlap=12,source_region_subject_in_front=0)])
        self.assertEqual(assessment([report,occlusion])["required_failures"][0]["reason"],
                         "source_occlusion_not_reproduced")
        report["crossings"][0]["side_at_witness"] = False
        self.assertEqual(assessment([report])["required_failures"][0]["reason"],"wrong_or_unknown_side_at_witness")

    def test_strong_timing_uses_same_progress_grid_as_rendered_sweep(self):
        grid = np.linspace(0,1,101)
        initial = np.array([0.,.1,.7,.8,.9,1.])
        costs = (grid-initial[:,None])**2
        windows = [(2,3,grid-.5,{}),(3,4,grid-.6,{})]
        enforce_crossing_windows(costs,windows,[(5, grid-.85,{})])
        out = ordered_progress(costs,grid,initial,np.arange(6),1.,regularize_speed=True)
        self.assertLessEqual(out[2],.5)
        self.assertTrue(.5<out[3]<=.6)
        self.assertGreater(out[4],.6)
        self.assertGreater(out[5],.85)
        self.assertTrue((np.diff(out)>=0).all())


if __name__ == "__main__":
    unittest.main()
