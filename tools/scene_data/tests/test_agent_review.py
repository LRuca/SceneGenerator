"""Review handoff and actual media bindings, without model/provider calls."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_review import prepare,record,validate_decision,ref,POLICY
from seedance_client import validate_package


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def fixture(root,*,revision_parent=None):
    root.mkdir(parents=True,exist_ok=True)
    recipe=dict(id='sample',source_prompt='open and hold',downstream_prompt='follow proxy',appearance=[])
    for name,value in [('recipe.json',recipe),('result.json',{'status':'agent_review_required'}),
                       ('fit/scene.json',{'test_fixture':True}),('review/review.json',{'issues':[{'issue':'metric_failed'}]})]:save(root/name,value)
    for name in ['source/rgb.mp4','source/rgb_contact.jpg','review/after.jpg','render/identity.mp4','render/comparison.mp4']:
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'synthetic-test-fixture-not-real-video')
    packet=prepare(root,recipe,{},root/'source',revision_parent)
    return recipe,packet


def assessment(decision='accept'):
    return dict(decision=decision,reviewer='unit-test-fixture',analysis='A coarse control candidate despite advisory metric failure.',
                inspected=['comparison','render/identity.mp4'],control_prompt='A box opens and stays open.',revision='Correct the semantic part association once.')


class AgentReviewTests(unittest.TestCase):
    def test_failed_metrics_do_not_veto_an_actual_agent_decision(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);record(root,assessment())
            decision=validate_decision(root)
            self.assertEqual(decision['decision'],'accept')
            self.assertFalse(json.loads((root/'acceptance.json').read_text())['training_accepted'])

    def test_numbers_alone_cannot_be_recorded_as_visual_inspection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);review=assessment();review['inspected']=['whole_scene_diagnostics']
            with self.assertRaises(ValueError):record(root,review)

    def test_changed_scene_or_reviewed_media_invalidates_the_decision(self):
        for changed in ['fit/scene.json','render/identity.mp4']:
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);fixture(root);record(root,assessment());(root/changed).write_bytes(b'changed')
                with self.assertRaises(ValueError):validate_decision(root)

    def test_one_repair_then_no_further_revise(self):
        with tempfile.TemporaryDirectory() as folder:
            parent=Path(folder)/'first';fixture(parent);record(parent,assessment('revise'))
            second=Path(folder)/'second';_,packet=fixture(second,revision_parent=parent)
            self.assertEqual(packet['repair_attempt'],1)
            with self.assertRaises(ValueError):record(second,assessment('revise'))
            record(second,assessment('skip'))

    def test_empty_candidate_goes_to_agent_without_synthetic_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);save(root/'recipe.json',{});(root/'source').mkdir();(root/'source/rgb_contact.jpg').write_bytes(b'fixture')
            packet=prepare(root,dict(id='sample',source_prompt='test',downstream_prompt='test',appearance=[]),{'reason':'missing track'},root/'source')
            self.assertFalse(packet['candidate_available'])
            review=assessment();review['inspected']=['source_preview']
            with self.assertRaises(ValueError):record(root,review)
            review['decision']='skip';record(root,review)

    def test_packaged_agent_acceptance_ignores_old_metric_flags_but_binds_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);fixture(root);record(root,assessment());approval=json.loads((root/'acceptance.json').read_text())
            (root/'references').mkdir();(root/'prompt.txt').write_text(assessment()['control_prompt']);(root/'white_model_reference.mp4').write_bytes(b'encoded-fixture')
            packet=json.loads((root/'agent_review_packet.json').read_text())
            manifest=dict(schema='scene_baseline.seedance_package.v18',scene=packet['evidence']['scene'],review_policy=POLICY,
                agent_decision=ref(root/'agent_decision.json'),agent_review_packet=ref(root/'agent_review_packet.json'),
                prompt=ref(root/'prompt.txt'),reference_video=ref(root/'white_model_reference.mp4'),references=[])
            save(root/'manifest.json',manifest)
            lineage=dict(passed=True,scene=manifest['scene'],reference_video_sha256=manifest['reference_video']['sha256'])
            save(root/'conditioning_lineage/quality.json',lineage);approval['conditioning_lineage']=ref(root/'conditioning_lineage/quality.json');save(root/'acceptance.json',approval)
            self.assertEqual(validate_package(root)['schema'],manifest['schema'])
            (root/'prompt.txt').write_text('Different action');manifest['prompt']=ref(root/'prompt.txt');save(root/'manifest.json',manifest)
            with self.assertRaises(ValueError):validate_package(root)


if __name__=='__main__':unittest.main()
