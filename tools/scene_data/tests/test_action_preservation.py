import copy,sys,unittest,json,tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from action_preservation import hinge_state,hinge_reports,root_reports,validate_gate


def hinge_entity(degrees,side=-1):
    transforms=np.tile(np.eye(4),(len(degrees),2,1,1))
    for t,theta in enumerate(np.deg2rad(degrees)):
        c,s=np.cos(theta),np.sin(theta)
        transforms[t,1,:3,:3]=np.array([[1,0,0],[0,c,-side*s],[0,side*s,c]])@np.diag([2,.1,1.5])
    return {'id':'prop','initialization':{'hinge_sequence':{'hinge_side':side,'angles_deg':list(degrees),'observed_frames':list(range(len(degrees))) }},
            'deformation':{'joint_names':['lid_hinge'],'joint_angles':np.deg2rad(degrees)[:,None].tolist(),
                           'part_ids':['bottom','lid'],'part_to_entity':transforms.tolist()}}


def mask(xs):
    q=np.zeros((len(xs),64,120),bool)
    for t,x in enumerate(xs):q[t,25:39,int(x):int(x)+14]=True
    return q


class ActionPreservationTests(unittest.TestCase):
    def test_signed_hinge_and_nonuniform_scale_for_both_sides(self):
        degrees=np.r_[np.zeros(8),np.linspace(0,110,24),np.full(17,110.)]
        for side in [-1,1]:
            r=hinge_state(hinge_entity(degrees,side));self.assertTrue(r['named_state_consistent'])
            np.testing.assert_allclose(r['angles_deg'],degrees,atol=1e-6)

    def test_render_transform_reclosure_cannot_hide_behind_initial_summary(self):
        good=np.r_[np.zeros(8),np.linspace(0,80,24),np.full(17,80.)]
        bad=np.r_[np.zeros(8),np.linspace(0,80,18),np.linspace(80,0,12),np.zeros(11)]
        entity=hinge_entity(bad);entity['initialization']=copy.deepcopy(hinge_entity(good)['initialization'])
        scene={'entities':[entity]}
        self.assertTrue(hinge_reports(scene,'open_hold',source=True)['prop']['passed'])
        r=hinge_reports(scene,'open_hold')['prop'];self.assertFalse(r['passed'])
        self.assertIn('source_recloses_after_opening',r['issues'])
        self.assertTrue(hinge_reports(scene,'open_close')['prop']['passed'])

    def test_joint_metadata_and_render_state_mismatch_rejects(self):
        degrees=np.r_[np.zeros(8),np.linspace(0,80,24),np.full(17,80.)]
        entity=hinge_entity(degrees);entity['deformation']['joint_angles']=np.zeros((49,1)).tolist()
        r=hinge_reports({'entities':[entity]},'open_hold')['prop']
        self.assertIn('joint_metadata_and_render_transforms_disagree',r['issues'])

    def test_source_hold_must_survive_proxy_optimization(self):
        recipe={'observations':[{'id':'mover','motion':'rigid_dynamic'}],
                'root_motion_checks':[{'entity':'mover','terminal_hold':True}]}
        source=mask(np.r_[np.linspace(10,65,35),np.full(14,65)])
        drift=mask(np.linspace(10,80,49))
        good=root_reports(recipe,{'mover':source},'left_to_right',{'mover':source})['mover']
        bad=root_reports(recipe,{'mover':drift},'left_to_right',{'mover':source})['mover']
        self.assertTrue(good['passed']);self.assertFalse(bad['passed'])
        self.assertIn('output_missing_terminal_root_hold',bad['issues'])

    def test_changed_raw_observation_invalidates_previously_passed_gate(self):
        from scene_baseline.storage import reference
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'initial').mkdir();(p/'fit').mkdir()
            for name in ['initial/scene.json','fit/scene.json','recipe.json']:(p/name).write_text('{}')
            (p/'raw.npz').write_bytes(b'original-mask')
            observation={'data':reference(p/'raw.npz'),'candidate':'object:0'}
            geometry={'sha256':'geometry'}
            (p/'observation.json').write_text(json.dumps({'data':observation['data'],'geometry_manifest':geometry}))
            observation['manifest']=reference(p/'observation.json')
            (p/'plan.json').write_text(json.dumps({'geometry':geometry,'entities':[{'observation':observation}]}))
            gate={'passed':True,'recipe':reference(p/'recipe.json'),'plan':reference(p/'plan.json'),
                  'scenes':{'initial':reference(p/'initial/scene.json'),'fit':reference(p/'fit/scene.json')},'observed_label':None,'source_prompt_fidelity':True}
            (p/'gate.json').write_text(json.dumps(gate));result={'action_preservation':reference(p/'gate.json'),'scene':gate['scenes']['fit'],'action_label':None,'source_prompt_fidelity':True}
            self.assertTrue(validate_gate(p,result)['passed'])
            (p/'raw.npz').write_bytes(b'changed-mask')
            with self.assertRaises(ValueError):validate_gate(p,result)


if __name__=='__main__':unittest.main()
