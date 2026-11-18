import unittest,copy
import numpy as np
from scene_baseline.support_relation_quality import evaluate


def scene(scale=1.,shift=(0,0,0),rotation=None):
    R=np.eye(3) if rotation is None else rotation;shift=np.asarray(shift)
    def entity(eid,size,positions,motion,rep):
        part=np.eye(4);part[:3,:3]=np.diag(np.asarray(size)*scale)
        poses=[]
        for p in positions:
            M=np.eye(4);M[:3,:3]=R;M[:3,3]=R@(np.asarray(p)*scale)+shift;poses.append(M.tolist())
        return {'id':eid,'motion':motion,'parts':[{'id':'body','kind':'box','canonical_to_entity':part.tolist()}],'entity_to_world':poses,'renderable':[True]*3,'initialization':{'representation':rep}}
    return {'ground_normal':(R@np.array([0.,1.,0.])).tolist(),'entities':[entity('moving',[1,1,1],[[-.5,.6,0],[0,.6,0],[.5,.6,0]],'rigid','box'),entity('support',[4,.2,4],[[0,0,0]],'static','horizontal_surface')],'relations':[{'subject':'moving','object':'support','relation':'supported_by'}]}


class SupportRelationTests(unittest.TestCase):
    def test_moving_contact_and_global_similarity_invariance(self):
        self.assertTrue(evaluate(scene())['passed'])
        a=.4;R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        self.assertTrue(evaluate(scene(7.,[10,-20,30],R))['passed'])

    def test_floating_and_penetration_reject(self):
        for delta in [-.2,.2]:
            s=scene()
            for p in s['entities'][0]['entity_to_world']:p[1][3]+=delta
            report=evaluate(s);self.assertFalse(report['passed'])
            self.assertEqual(report['relations'][0]['contact_gap_failed_frames'],[0,1,2])

    def test_height_alone_does_not_prove_finite_support(self):
        s=scene()
        for p in s['entities'][0]['entity_to_world']:p[0][3]+=6
        report=evaluate(s);self.assertFalse(report['passed'])
        self.assertEqual(report['relations'][0]['outside_support_frames'],[0,1,2])

    def test_spanning_surface_without_inside_corners_is_supported(self):
        s=scene();s['entities'][0]['parts'][0]['canonical_to_entity'][0][0]=10
        self.assertTrue(evaluate(s)['passed'])

    def test_unknown_adapter_is_not_a_pass(self):
        s=scene();s['entities'][0]['parts'][0]['kind']='sphere'
        self.assertEqual(evaluate(s)['relations'][0]['status'],'unresolved')
        self.assertFalse(evaluate(s)['passed'])


if __name__=='__main__':unittest.main()
