"""Actual CPU video export through the agent package branch; no diffusion/API."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import imageio.v2 as io
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_agent_review import fixture,assessment,save
from agent_review import ref,record,POLICY
from seedance_client import validate_package


class AgentPackageTests(unittest.TestCase):
    def test_real_export_uses_agent_decision_without_metric_gate_files(self):
        from scene_baseline.package_conditioning import main
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root)
            # Replace the explicit test fixture with a real temporal video.
            frames=[np.full((16,16,3),t*40,dtype=np.uint8) for t in range(5)]
            io.mimwrite(root/'render/identity.mp4',frames,fps=16,codec='libx264',quality=8)
            packet=json.loads((root/'agent_review_packet.json').read_text())
            packet['evidence']['render/identity.mp4']=ref(root/'render/identity.mp4')
            save(root/'agent_review_packet.json',packet);record(root,assessment())
            scene=ref(root/'fit/scene.json')
            save(root/'render/render_review.json',dict(scene=scene))
            save(root/'source/run.json',{'fixture':True})
            spec=dict(review_policy=POLICY,agent_decision=ref(root/'agent_decision.json'),
                      prompt=assessment()['control_prompt'],references=[dict(entity='prop',role='material_only',patch_uv=[240,240,32])])
            save(root/'spec.json',spec)
            bundle=dict(depth=np.ones((5,32,32)),rgb=np.ones((5,32,32,3))*.4,times_s=np.arange(5)/16)
            args=['package_conditioning','--scene',str(root/'fit/scene.json'),'--run',str(root/'source'),
                  '--render',str(root/'render'),'--spec',str(root/'spec.json'),'--out',str(root/'package')]
            with patch('sys.argv',args),patch('scene_baseline.package_conditioning.load_scene',return_value=({},None,bundle)):
                main()
            package=root/'package';manifest=validate_package(package,require_approval=False)
            self.assertEqual(manifest['schema'],'scene_baseline.seedance_package.v18')
            self.assertNotIn('action_preservation',manifest)
            self.assertNotIn('foreground_exclusion',manifest)
            reader=io.get_reader(package/'white_model_reference.mp4')
            try:self.assertEqual(reader.count_frames(),97)
            finally:reader.close()
            self.assertEqual((package/'prompt.txt').read_text(),spec['prompt'])
            self.assertEqual(len(manifest['references']),1)


if __name__=='__main__':unittest.main()
