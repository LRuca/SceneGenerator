import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from make_prompt_variant import create_variant,ref
from seedance_client import validate_package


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

    def test_action_evidence_is_copied_and_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=self.package(root);out=root/'variant'
            m=json.loads((parent/'manifest.json').read_text());m['schema']='scene_baseline.seedance_package.v17'
            p=parent/'action_preservation.json';p.write_text(json.dumps({'passed':True,'scenes':{'fit':m['scene']}}))
            foreground=parent/'foreground_exclusion.json';foreground.write_text(json.dumps({'passed':True,'scene':m['scene']}))
            m['action_preservation']=ref(p);m['foreground_exclusion']=ref(foreground);(parent/'manifest.json').write_text(json.dumps(m))
            lineage=parent/'conditioning_lineage/quality.json';lineage.parent.mkdir();lineage.write_text(json.dumps({'passed':True,'scene':m['scene'],'reference_video_sha256':m['reference_video']['sha256']}))
            approval=json.loads((parent/'acceptance.json').read_text());approval['conditioning_lineage']=ref(lineage);(parent/'acceptance.json').write_text(json.dumps(approval))
            create_variant(parent,out,'Instruction.')
            self.assertEqual(validate_package(out)['action_preservation']['sha256'],ref(p)['sha256'])
            self.assertEqual(validate_package(out)['foreground_exclusion']['sha256'],ref(foreground)['sha256'])
            (out/'foreground_exclusion.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):validate_package(out)
            (out/'foreground_exclusion.json').write_bytes(foreground.read_bytes())
            (out/'action_preservation.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):validate_package(out)


if __name__=='__main__':unittest.main()
