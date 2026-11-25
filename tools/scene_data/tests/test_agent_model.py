"""Flow integration with deployed runtime imports and mocked costly operations."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_model import model,FIT_STEPS,FIT_RESOLUTION
from test_agent_review import save,fixture,assessment
from agent_review import record,ref


class AgentModelTests(unittest.TestCase):
    def test_changed_repair_source_stops_before_any_candidate_work(self):
        with tempfile.TemporaryDirectory() as folder:
            parent=Path(folder)/'parent';fixture(parent);record(parent,assessment('revise'))
            root=Path(folder)/'repair';save(root/'recipe.json',{})
            (root/'source').mkdir();(root/'source/rgb.mp4').write_bytes(b'a different source')
            with patch('runner.plan') as planner:
                with self.assertRaises(ValueError):model(dict(id='sample'),root,root/'source',parent)
            planner.assert_not_called()

    def test_one_fit_and_review_handoff_despite_failed_numeric_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);recipe=dict(id='sample',expected_action='open_hold',source_prompt='open',downstream_prompt='follow',appearance=[])
            save(root/'recipe.json',recipe)
            source=root/'initial/scene.json'
            scene=dict(entities=[dict(id='person',motion='deformable',initialization=dict(representation='two_hinge_human'))])
            def initialize(plan,out):save(source,scene);return source
            def fit(path,out,**kwargs):
                save(Path(out)/'scene.json',scene)
                save(Path(out)/'report.json',{})
            def review(before,after,out):
                save(Path(out)/'review.json',{'issues':[{'issue':'failed_metric'}]});(Path(out)/'after.jpg').write_bytes(b'fixture')
            def components(scene,out):save(Path(out),{'summary':{'head':{'iou':0}}})
            def run(*args):
                (root/'render').mkdir();(root/'render/identity.mp4').write_bytes(b'fixture')
            def calibrate(proposal, out):
                save(out/'report.json', {'selected':'rotation'})
                save(out/'camera.json', {'schema':'test calibration artifact'})
                return {'path':str(out/'camera.json'), 'sha256':'fixture'}
            save(root/'geometry.json', {})
            with patch('scene_baseline.camera_calibration.calibrate_plan', side_effect=calibrate), \
                 patch('runner.plan',return_value={'entities':[],'hinge_evidence_model':'joint_visibility','geometry':ref(root/'geometry.json')}), \
                 patch('scene_baseline.initialize_v21.initialize',side_effect=initialize), \
                 patch('scene_baseline.scene.load_scene',return_value=(scene,None,None)), \
                 patch('scene_baseline.fit_scene_v21.fit',side_effect=fit) as fitted, \
                 patch('scene_baseline.review_scene_v16.review',side_effect=review), \
                 patch('scene_baseline.component_quality.evaluate',side_effect=components),patch('runner.run',side_effect=run):
                model(recipe,root,root/'source')
            self.assertEqual(fitted.call_count,1)
            self.assertEqual(fitted.call_args.kwargs['steps'],FIT_STEPS)
            self.assertEqual(fitted.call_args.kwargs['resolution'],FIT_RESOLUTION)
            result=json.loads((root/'result.json').read_text())
            self.assertEqual(result['status'],'agent_review_required')
            self.assertFalse((root/'acceptance.json').exists())
            plan = json.loads((root/'plan.json').read_text())
            self.assertEqual(plan['hinge_evidence_model'], 'shared_surface')
            self.assertEqual(plan['camera_calibration']['path'], str(root/'camera_calibration/camera.json'))

    def test_unconstructable_observation_is_agent_handoff_without_a_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);recipe=dict(id='sample',source_prompt='open',downstream_prompt='follow',appearance=[])
            save(root/'recipe.json',recipe)
            with patch('runner.plan',side_effect=ValueError('ambiguous identity')),patch('scene_baseline.fit_scene_v21.fit') as fitted:
                model(recipe,root,root/'source')
            fitted.assert_not_called()
            self.assertEqual(json.loads((root/'result.json').read_text())['status'],'agent_review_required')
            self.assertFalse(json.loads((root/'agent_review_packet.json').read_text())['candidate_available'])

    def test_execution_error_is_not_mislabeled_as_agent_quality_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);save(root/'recipe.json',{})
            with patch('runner.plan',side_effect=FileNotFoundError('missing actual artifact')):
                with self.assertRaises(FileNotFoundError):model(dict(id='sample'),root,root/'source')
            self.assertFalse((root/'result.json').exists())


if __name__=='__main__':unittest.main()
