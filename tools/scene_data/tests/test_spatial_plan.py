"""A body hypothesis bypasses only its unused head binding, not source identity."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runner import plan,ref


class SpatialPlanTests(unittest.TestCase):
    def test_unused_ambiguous_head_does_not_block_body_hypothesis(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'geometry').mkdir();(root/'geometry/manifest.json').write_text('{}')
            (root/'rgb.mp4').write_bytes(b'source')
            hypothesis=dict(source_video_sha256=ref(root/'rgb.mp4')['sha256'],geometry=ref(root/'geometry/manifest.json'),entities=[dict(id='person',kind='two_hinge_human')])
            path=root/'spatial.json';path.write_text(json.dumps(hypothesis))
            recipe=dict(observations=[dict(id='body'),dict(id='head'),dict(id='face')],
                derived_observations=dict(whole_head=dict(parent='head',other='face',operation='union')),
                scene_plan=dict(entities=[dict(id='person',representation='two_hinge_human',observation='body',head_observation='whole_head')]))
            with patch('runner.binding',return_value={'test':'body'}) as binding:
                result=plan(recipe,root,agent_review=True,spatial_hypotheses=path)
            binding.assert_called_once_with(root,'body',1)
            self.assertNotIn('head_observation',result['entities'][0])
            hypothesis['source_video_sha256']='another-source';path.write_text(json.dumps(hypothesis))
            with patch('runner.binding') as binding:
                with self.assertRaises(ValueError):plan(recipe,root,agent_review=True,spatial_hypotheses=path)
            binding.assert_not_called()


if __name__=='__main__':unittest.main()
