import unittest
from unittest.mock import patch

import numpy as np
import torch

from scene_baseline.event_review import review
from scene_baseline.finite_barrier import annotate_span, fit_barrier, sampled_penetration, span_terms
from scene_baseline.passage_events import crossing_report
from tools.scene_data.action_constraints import build_ledger, normalize_actions, rebuild_ledger, resolve_finite, verify_actions


def named_action(predicates):
    return dict(id="motion",subject="actor",reference="barrier",description="clears the edge",
                frames=[1,4],predicates=predicates,required=True,evidence="source side view")


class ActionConstraintTests(unittest.TestCase):
    def test_projection_binds_witnessed_disappearance_and_reappearance(self):
        action = dict(id="action", subject="actor", reference="screen", frames=[1,5],
                      predicates=["projection"], predicate_references={"projection": "screen"}, required=True)
        exit_event = dict(cause="occluder", occluder="screen", samples=[{"frame": 1},{"frame": 2}])
        entry_event = dict(cause="occluder", occluder="screen", samples=[{"frame": 4},{"frame": 5}])
        entity = dict(id="actor", unseen_intervals=[dict(disappearance=exit_event,reappearance=entry_event)])
        ledger = build_ledger([action], [], [entity], {}, {})
        self.assertEqual(exit_event["action_ids"], ["action"])
        self.assertEqual(ledger[0]["coverage"]["projection"]["constraints"], ["disappearance","reappearance"])
        pre = dict(kind="disappearance", entity="actor", event=exit_event,
                   frames=[dict(frame=1,matches=True),dict(frame=2,matches=True)])
        post = dict(kind="reappearance", entity="actor", event=entry_event,
                    frames=[dict(frame=4,matches=True),dict(frame=5,matches=False)])
        self.assertEqual(verify_actions(ledger,[pre,post],{})[0]["status"], "failed")
        post["frames"][1]["matches"] = True
        self.assertEqual(verify_actions(ledger,[pre,post],{})[0]["status"], "verified")

    def test_transition_audit_detects_premature_visibility_and_overexposure(self):
        import numpy as np
        from scene_baseline.event_review import visible_box_match

        observed = [.2,.3,.27,.6]
        mask = np.zeros((80,100),bool)
        self.assertTrue(visible_box_match(mask,None))
        self.assertFalse(visible_box_match(mask,observed))
        mask[24:48,20:27] = True
        self.assertTrue(visible_box_match(mask,observed))
        self.assertFalse(visible_box_match(mask,None))
        mask[10:24,20:27] = True
        self.assertFalse(visible_box_match(mask,observed))

    def test_actions_are_open_and_uncompiled_conditions_are_reported(self):
        action = named_action(["finite_crossing","contact"])
        action["description"] = "Balances then swings over a gap"
        normalized = normalize_actions([action], {"actor"}, {"barrier"}, [1,4])
        self.assertEqual(normalized[0]["description"],action["description"])
        ledger = build_ledger(normalized,[],[],{}, {})
        self.assertEqual(ledger[0]["coverage"]["finite_crossing"]["status"],"evidence_insufficient")
        self.assertEqual(verify_actions(ledger,[],{})[0]["status"],"incomplete")

    def test_rebuilt_ledger_uses_updated_relations_and_keeps_pending_geometry(self):
        action = named_action(["finite_crossing", "contact", "depth_order"])
        finite = {"motion": {"views": [{"frame": 2}]}}
        missing = {"motion": {"depth_order": "no_visible_overlap"}}
        old = dict(kind="supported_by", basis="observed", subject="actor", object="barrier", evidence_frames=[1])
        ledger = build_ledger([action], [dict(frames=[1, 4], relations=[old])], [], finite, missing)
        spatial = dict(action_ledger=ledger, entities=[], finite_observations=finite)
        new = dict(old, evidence_frames=[4])
        new.pop("action_ids")
        rebuild_ledger(spatial, [dict(phases=[dict(frames=[1, 4], relations=[new])])])
        coverage = spatial["action_ledger"][0]["coverage"]
        self.assertEqual(coverage["contact"]["source"][0]["frames"], [4])
        self.assertEqual(coverage["finite_crossing"]["status"], "awaiting_geometry")
        self.assertEqual(coverage["depth_order"]["reason"], "no_visible_overlap")
        self.assertEqual(new["action_ids"], ["motion"])

    def test_rebinding_drops_stale_depth_order_tags_and_limits_witness_frames(self):
        action = dict(named_action(["depth_order"]), frames=[3, 5])
        relation = dict(kind="occludes", basis="observed", subject="barrier", object="actor",
                        evidence_frames=[2, 4, 6])
        phase = dict(frames=[1, 6], relations=[relation])
        ledger = build_ledger([action], [phase], [], {}, {})
        self.assertEqual(ledger[0]["coverage"]["depth_order"]["source"][0]["frames"], [4])
        report = dict(kind="occludes", event=relation, frames=[dict(frame=t, source_region_overlap=8,
                      source_region_subject_in_front=8 if t == 4 else 0) for t in [2, 4, 6]])
        checked = verify_actions(ledger, [report], {})[0]["coverage"]["depth_order"]
        self.assertEqual((checked["status"], checked["checks"]), ("verified", 1))
        blocked = dict(report, frames=[dict(f, source_region_subject_visible=0) for f in report["frames"]])
        self.assertEqual(verify_actions(ledger, [blocked], {})[0]["status"], "failed")

        wrong = dict(relation, object="different_actor")
        stale_report = dict(report, event=wrong)
        self.assertEqual(verify_actions(ledger, [stale_report], {})[0]["status"], "incomplete")
        spatial = dict(action_ledger=ledger, entities=[])
        rebuild_ledger(spatial, [dict(phases=[dict(phase, relations=[wrong])])])
        self.assertNotIn("action_ids", wrong)
        self.assertEqual(spatial["action_ledger"][0]["coverage"]["depth_order"]["status"], "evidence_insufficient")

    def test_order_does_not_use_earlier_station_from_an_overlapping_phase(self):
        action = dict(named_action(["order"]), frames=[3, 6])
        locations = [dict(landmark=name, frames=window, witness_frame=t)
                     for name, window, t in [("earlier", [1,4], 2), ("front", [3,5], 4), ("rear", [4,6], 5)]]
        gate = dict(subject="actor", object="barrier", object_part="edge", axis="x", crossings=locations)
        phase = dict(frames=[1, 6], relations=[], passage_events=[gate])
        ledger = build_ledger([action], [phase], [], {}, {})
        samples = [dict(location=loc, hits=[dict(frame=t, side_matches=True)] if t is not None else [])
                   for loc, t in zip(locations, (None, 4., 5.))]
        audit = dict(kind="passage", event=gate, crossings=samples, gate_position=1.)
        checked = verify_actions(ledger, [audit], {})[0]["coverage"]["order"]
        self.assertEqual((checked["status"], checked["checks"]), ("verified", 1))
        samples[2]["hits"] = [dict(frame=2.9, side_matches=True)]
        self.assertEqual(verify_actions(ledger, [audit], {})[0]["status"], "failed")

    def test_an_unregistered_predicate_does_not_drop_the_action(self):
        action = named_action(["novel_relation"])
        normalized = normalize_actions([action],{"actor"},{"barrier"},[1,4])
        ledger = build_ledger(normalized,[],[],{}, {})
        self.assertEqual(ledger[0]["coverage"]["novel_relation"]["status"],"unsupported")

    def test_higher_clearance_avoids_continuous_barrier_penetration(self):
        front = np.array([[-.9,0,-.1],[-.9,0,.1],[-.9,.2,0]])
        end = front + [1.8,0,0]
        faces = [[0,1,2]]
        self.assertGreater(sampled_penetration([front,end],faces),0.)
        self.assertEqual(sampled_penetration([front+[0,1.,0],end+[0,1.,0]],faces),0.)

    def test_swept_cylinder_penetration_vetoes_a_side_crossing_in_its_action_window(self):
        front = np.array([[-.9, 0., -.1], [-.9, 0., .1], [-.9, .2, 0.]])
        end = front + [1.8, 0., 0.]
        faces = [[0, 1, 2]]
        self.assertEqual(sampled_penetration([front], faces, 'cylinder'), 0.)
        self.assertEqual(sampled_penetration([end], faces, 'cylinder'), 0.)
        depth = sampled_penetration([front, end], faces, 'cylinder')
        self.assertGreater(depth, .025)

        action = dict(named_action(["finite_crossing"]), frames=[2, 4])
        location = dict(part="sweep", landmark="body", frames=[2, 3])
        gate = dict(subject="actor", object="barrier", object_part="post", axis="x", crossings=[location])
        phase = dict(frames=[1, 6], relations=[], passage_events=[gate])
        ledger = build_ledger([action], [phase], [], {}, {})
        audit = dict(kind="passage", event=gate,
                     crossings=[dict(location=location, hits=[dict(frame=2.5, side_matches=True)])],
                     solid_sweep=[dict(part="sweep", frames=[2, 3], penetration=depth)])
        self.assertEqual(verify_actions(ledger, [audit], {})[0]["status"], "failed")
        audit["solid_sweep"][0]["frames"] = [4, 5]
        self.assertEqual(verify_actions(ledger, [audit], {})[0]["status"], "verified")

    def test_action_stays_linked_to_crop_and_wall_opening(self):
        crop_action = dict(named_action(["projection"]), id="leaves")
        crop = dict(side="left",frames=[2,4])
        relation = dict(kind="traverses",basis="inferred",subject="actor",object="gap_id",
                        reference_structure="barrier")
        actions = [crop_action,named_action(["finite_crossing"])]
        phase = dict(frames=[1,4],relations=[relation])
        built = build_ledger(actions,[phase],[dict(id="actor",continuous_crop_spans=[crop])],{}, {})
        self.assertEqual(crop["action_ids"],["leaves"])
        self.assertEqual(relation["action_ids"],["motion"])
        self.assertTrue(all(a["coverage"][a["predicates"][0]]["status"]=="compiled" for a in built))

    def test_compiled_projection_is_rebound_to_final_crop(self):
        old = build_ledger([named_action(["projection"])], [], [], {}, {})
        crop = dict(kind="continuous_crop", entity="actor", event=dict(side="left", frames=[2,4]),
                    frames=[dict(frame=2,matches=True),dict(frame=3,matches=False)])
        fixed = verify_actions(old, [crop], {})[0]["coverage"]["projection"]
        self.assertEqual((fixed["status"], fixed["checks"]), ("failed",2))
        explicit = [dict(old[0], predicate_references={"projection":"barrier"})]
        self.assertEqual(verify_actions(explicit,[crop],{})[0]["status"], "incomplete")

    def test_contact_uses_the_action_support_reference(self):
        action = dict(named_action(["finite_crossing","contact"]),predicate_references={"contact":"floor"})
        contact = dict(kind="supported_by",basis="observed",subject="actor",object="floor",evidence_frames=[3])
        phase = dict(frames=[2,4],relations=[contact])
        ledger = build_ledger([action],[phase],[],{}, {})
        self.assertEqual(ledger[0]["coverage"]["contact"]["status"],"compiled")
        self.assertEqual(ledger[0]["coverage"]["finite_crossing"]["status"],"evidence_insufficient")

    def test_contact_uses_only_witnesses_in_the_action_window(self):
        action = dict(named_action(["contact"]), reference="floor", frames=[3, 5])
        before = dict(kind="supported_by", basis="observed", subject="actor", object="floor",
                      evidence_frames=[1, 2, 6])
        during = dict(before, evidence_frames=[2, 4, 6])
        phase = dict(frames=[1, 6], relations=[before, during])
        ledger = build_ledger([action], [phase], [], {}, {})
        self.assertNotIn("action_ids", before)
        self.assertEqual(during["action_ids"], ["motion"])
        self.assertEqual(ledger[0]["coverage"]["contact"]["source"][0]["frames"], [4])
        samples = [dict(frame=t, matches=(t == 4)) for t in during["evidence_frames"]]
        event = dict(kind="supported_by", event=during, frames=samples)
        verified = verify_actions(ledger, [event], {})[0]["coverage"]["contact"]
        self.assertEqual((verified["status"], verified["checks"]), ("verified", 1))

    def test_finite_crossing_rejects_outside_rail_span_and_collision(self):
        action = named_action(["finite_crossing","clearance"])
        observation = {"motion":dict(views=[dict(frame=1),dict(frame=4)])}
        ledger = build_ledger([action],[],[],observation,{})
        def status(shift,height):
            distance = torch.tensor([-1., 1.])
            raw = crossing_report(distance,torch.tensor([height,height]),1,1)
            hits = annotate_span(raw,1,[shift,shift])
            hits[0]["clearance_radii"] = height-1.
            event = dict(action_ids=["motion"], action_predicates=action["predicates"])
            check = dict(kind="passage",event=event,crossings=[dict(location={},hits=hits)])
            return verify_actions(ledger,[check],{"motion":{"status":"compiled"}})[0]["coverage"]
        self.assertEqual(status(.2,1.3)["finite_crossing"]["status"],"verified")
        self.assertEqual(status(.2,1.3)["clearance"]["status"],"verified")
        self.assertEqual(status(1.4,1.3)["finite_crossing"]["status"],"failed")
        self.assertEqual(status(.2,.4)["clearance"]["status"],"failed")
        self.assertEqual(float(span_terms(torch.tensor([-1.,1.]),torch.tensor([.1,.3]))),0.)
        self.assertGreater(float(span_terms(torch.tensor([-1.,1.]),torch.tensor([1.4,1.6]))),0.)

    def test_no_3d_plane_crossing_despite_2d_overlap(self):
        action = named_action(["finite_crossing"])
        ledger = build_ledger([action],[],[],{"motion":{"views":[{"frame":2}]}},{})
        # Both projections could be in the same image region, but signed
        # distance is on the approach side for both source samples.
        hits = crossing_report(torch.tensor([-1.,-.3]),torch.tensor([2.,2.]),1,1)
        self.assertEqual(hits,[])
        check = dict(kind="passage",event=dict(action_ids=["motion"],action_predicates=action["predicates"]),
                     crossings=[dict(location={},hits=hits)])
        self.assertEqual(verify_actions(ledger,[check],{})[0]["status"],"failed")

    def test_resolved_barrier_reaches_final_scene_audit(self):
        n,h,w = 5,100,160
        poses = np.repeat(np.eye(4)[None],n,axis=0)
        poses[:,0,3] = np.linspace(-.35,.35,n)
        K = np.repeat(np.array([[[110.,0,80],[0,110.,50],[0,0,1.]]]),n,axis=0)
        bundle = dict(depth=np.full((n,h,w),3.),K=K,c2w=poses,times_s=np.arange(n)/12)
        endpoints = np.array([[-.6,.1,3.],[.6,.1,3.]])
        views = []
        for t in range(n):
            px = (endpoints-poses[t,:3,3])@K[t].T
            views.append(dict(frame=t,ends=((px[:,:2]/px[:,2:]+.5)/[w,h]).tolist(),thickness=.012))
        physical = np.repeat(np.eye(4)[None],n,axis=0)
        physical[:,1,3] = .3
        physical[:,2,3] = np.linspace(2.3,3.7,n)
        controls = np.tile([[0.,0.,-.25],[0.,0.,0.],[0.,0.,.25]],(n,1,1))
        body = dict(id="actor",motion="deformable",renderable=[True]*n,
                    parts=[dict(id="occupancy",kind="box",canonical_to_entity=np.eye(4).tolist())],
                    entity_to_world=physical.tolist(),
                    deformation=dict(schema="scene_baseline.spline_box.v1",controls=controls.tolist(),
                                     section_reference=[[0.,1.,0.]]*n,section_size=[.15,.1],
                                     state_source=["source_key"]*n,
                                     landmarks={"front":dict(station=.8,span=[.7,.9]),
                                                "rear":dict(station=.2,span=[.1,.3])}))
        root = np.eye(4)
        root[:3,3] = [0,.1,3.]
        rail = dict(id="barrier",motion="static",renderable=[True]*n,initialization={},
                    entity_to_world=[root.tolist()],
                    parts=[dict(id="body",kind="box",canonical_to_entity=np.eye(4).tolist())])
        scene = dict(schema="scene_baseline.scene.v1",ground_normal=[0,1,0],entities=[body,rail])
        document = dict(groups=[dict(members=[dict(entity="actor",adjust=["root"])],phases=[])])
        action = named_action(["finite_crossing","clearance","order"])
        stations = [dict(landmark=name,samples=[dict(frame=t,point=[.5,.5]) for t in (0,4)],evidence="visible")
                    for name in ["front","rear"]]
        source = {"motion":dict(subject="actor",obstacle="barrier",evidence="source",
                                views=views,stations=stations,predicates=action["predicates"])}
        ledger = build_ledger([action],[],[],source,{})
        fitted, compiled, report = resolve_finite(scene,bundle,document,source)
        self.assertEqual(report["motion"]["status"],"compiled")
        self.assertEqual(len(fitted["entities"][0]["deformation"]["track_keys"]),4)
        with patch("scene_baseline.event_review.load_scene",return_value=(fitted,{},bundle)), \
             patch("scene_baseline.event_review.reference",return_value={}), \
             patch("scene_baseline.event_review.write_json") as save:
            review("synthetic",compiled["groups"],{},"result")
        events = save.call_args.args[1]["events"]
        self.assertTrue(all(r["hits"][0]["within_span"] for r in events[0]["crossings"]))
        self.assertEqual(verify_actions(ledger,events,report)[0]["status"],"verified")

        rigid = dict(body,motion="rigid",parts=[dict(id="occupancy",kind="box",
                     canonical_to_entity=np.diag([.12,.15,.20,1.]).tolist())])
        del rigid["deformation"]
        rigid_station = dict(part="occupancy",samples=[dict(frame=t,point=[.5,.5]) for t in (0,4)],
                             evidence="visible rigid center")
        source["motion"].update(stations=[rigid_station],predicates=["finite_crossing","clearance"])
        _, compiled, report = resolve_finite(dict(scene,entities=[rigid,rail]),bundle,document,source)
        self.assertEqual(report["motion"]["status"],"compiled")
        event = compiled["groups"][0]["phases"][0]["passage_events"][0]
        self.assertEqual(event["crossings"][0]["anchor"],[0,0,0])

    def test_fits_same_horizontal_edge_across_views(self):
        n,h,w = 4,100,160
        poses = np.repeat(np.eye(4)[None],n,axis=0)
        poses[:,0,3] = np.linspace(-.4,.4,n)
        K = np.repeat(np.array([[[110.,0,80],[0,110.,50],[0,0,1.]]]),n,axis=0)
        arrays = dict(depth=np.full((n,h,w),3.), K=K, c2w=poses)
        endpoints = np.array([[-.6, .1,3.],[.6,.1,3.]])
        views = []
        for t in range(n):
            projected = (endpoints-poses[t,:3,3])@K[t].T
            views.append(dict(frame=t,ends=((projected[:,:2]/projected[:,2:]+.5)/[w,h]).tolist()))
        solved, report = fit_barrier(views,arrays,[0.,-1.,0.],3.)
        self.assertEqual(report["status"],"resolved")
        self.assertTrue(np.allclose(solved,endpoints,atol=.03))


if __name__ == "__main__":
    unittest.main()
