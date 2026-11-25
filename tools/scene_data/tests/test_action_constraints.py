import unittest

import numpy as np
import torch

from scene_baseline.finite_barrier import annotate_span, fit_barrier, sampled_penetration, span_terms
from scene_baseline.passage_events import crossing_report
from tools.scene_data.action_constraints import build_ledger, normalize_actions, verify_actions


def named_action(predicates):
    return dict(id="motion",subject="actor",reference="barrier",description="clears the edge",
                frames=[1,4],predicates=predicates,required=True,evidence="source side view")


class ActionConstraintTests(unittest.TestCase):
    def test_actions_are_open_and_uncompiled_conditions_are_reported(self):
        action = named_action(["finite_crossing","contact"])
        action["description"] = "Balances then swings over a gap"
        normalized = normalize_actions([action], {"actor"}, {"barrier"}, [1,4])
        self.assertEqual(normalized[0]["description"],action["description"])
        ledger = build_ledger(normalized,[],[],{}, {})
        self.assertEqual(ledger[0]["coverage"]["finite_crossing"]["status"],"evidence_insufficient")
        self.assertEqual(verify_actions(ledger,[],{})[0]["status"],"incomplete")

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

    def test_action_stays_linked_to_crop_and_wall_opening(self):
        crop_action = dict(named_action(["projection"]), id="leaves",reference=None)
        crop = dict(side="left",frames=[2,4])
        relation = dict(kind="traverses",basis="inferred",subject="actor",object="gap_id",
                        reference_structure="barrier")
        actions = [crop_action,named_action(["finite_crossing"])]
        phase = dict(frames=[1,4],relations=[relation])
        built = build_ledger(actions,[phase],[dict(id="actor",continuous_crop_spans=[crop])],{}, {})
        self.assertEqual(crop["action_ids"],["leaves"])
        self.assertEqual(relation["action_ids"],["motion"])
        self.assertTrue(all(a["coverage"][a["predicates"][0]]["status"]=="compiled" for a in built))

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
