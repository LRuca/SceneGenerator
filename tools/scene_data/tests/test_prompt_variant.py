import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from make_prompt_variant import create_variant,ref


class PromptVariantTests(unittest.TestCase):
    def package(self,root):
        p=root/'original';(p/'references').mkdir(parents=True)
        (p/'white_model_reference.mp4').write_bytes(b'fixed-video')
        (p/'references/01_object.png').write_bytes(b'fixed-appearance')
        (p/'prompt.txt').write_text('Original prompt.')
        (p/'manifest.json').write_text(json.dumps({'scene':{'sha256':'fixed-scene'},'reference_video':ref(p/'white_model_reference.mp4'),'references':[{'entity':'object','file':ref(p/'references/01_object.png')}],'prompt':ref(p/'prompt.txt'),'seed':40124}))
        (p/'acceptance.json').write_text(json.dumps({'status':'accepted_for_downstream_control_test','scene':{'sha256':'fixed-scene'}}))
        for name in ['seedance_task.json','submitted_request.json','submission_attempt.json','video_attachment.json']:(p/name).write_text('must-not-propagate')
        return p

    def test_independent_attempt_preserves_inputs_without_provider_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=self.package(root);out=root/'variant'
            m=create_variant(parent,out,'Generic framing instruction.')
            self.assertEqual(m['reference_video']['sha256'],ref(parent/'white_model_reference.mp4')['sha256'])
            self.assertEqual(m['references'][0]['file']['sha256'],ref(parent/'references/01_object.png')['sha256'])
            self.assertNotEqual(m['prompt']['sha256'],ref(parent/'prompt.txt')['sha256'])
            self.assertEqual(m['seed'],40124)
            self.assertEqual(sorted(x.name for x in out.iterdir()),['acceptance.json','manifest.json','prompt.txt','references','white_model_reference.mp4'])
            with self.assertRaises(FileExistsError):create_variant(parent,out,'Another instruction.')

    def test_changed_parent_is_rejected_before_creating_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=self.package(root);out=root/'variant'
            (parent/'references/01_object.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'asset hash mismatch'):create_variant(parent,out,'Instruction.')
            self.assertFalse(out.exists())

    def test_cross_scene_approval_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=self.package(root);out=root/'variant'
            (parent/'acceptance.json').write_text(json.dumps({'status':'accepted_for_downstream_control_test','scene':{'sha256':'other-scene'}}))
            with self.assertRaisesRegex(ValueError,'same scene'):create_variant(parent,out,'Instruction.')
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
