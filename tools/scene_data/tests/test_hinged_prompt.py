import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import make_recipes
from hinged_prompt import compile_source,compile_control


class SemanticHingeTests(unittest.TestCase):
    def test_new_shots_keep_component_observability_and_complete_head_bindings(self):
        for recipe in make_recipes.build_recipes():
            observations={item['id']:item for item in recipe['observations']}
            actor=recipe['scene_plan']['entities'][0]
            lid=observations['lid']
            self.assertEqual(lid['query_frame_policy'],'parent_max_visible_area')
            self.assertEqual(lid['query_parent'],'case')
            self.assertEqual(lid['candidate_association'],'temporal_fragments_in_parent')
            self.assertEqual(observations['face']['query'],'human face')
            head=recipe['derived_observations'][actor['head_observation']]
            self.assertEqual(head,{'parent':'head','exclude':'face','operation':'union'})
            self.assertEqual(compile_source(recipe),recipe['source_prompt'])
            self.assertEqual(compile_control(recipe),recipe['downstream_prompt'])

    def test_declared_posture_drives_both_prompts_and_proxy_for_each_action(self):
        for posture,verb in [('seated','sits'),('standing','stands'),('crouching','crouches')]:
            for recipe in make_recipes.build_recipes(posture):
                with self.subTest(posture=posture,action=recipe['expected_action']):
                    actor=recipe['scene_plan']['entities'][0]
                    self.assertEqual(actor['posture'],posture)
                    self.assertIn(' '+verb+' ',recipe['source_prompt'])
                    self.assertIn('one '+posture+' adult',recipe['source_prompt'])
                    self.assertIn('one '+posture+' adult',recipe['downstream_prompt'])
                    self.assertEqual(compile_source(recipe),recipe['source_prompt'])
                    recipe['scene_plan']['entities'][0]['posture']='standing' if posture!='standing' else 'seated'
                    for compiler in [compile_source,compile_control]:
                        with self.assertRaisesRegex(ValueError,'posture'):compiler(recipe)

    def test_effective_action_needs_explicit_label_and_preserves_reversal(self):
        recipe=make_recipes.build_recipes()[1]
        gate={'passed':True,'requested_action':'open_hold','effective_action':'open_close',
              'source_prompt_fidelity':False,'observed_label':None,
              'stages':{'fit':{'entities':{'case':{'passed':True,'expected':'open_close','start_deg':0.,'end_deg':0.}}}}}
        with self.assertRaisesRegex(ValueError,'explicit audited'):compile_control(recipe,gate)
        gate['observed_label']={'path':'explicit-label.json','sha256':'example'}
        with self.assertRaisesRegex(ValueError,'explicit audited'):compile_control(recipe,gate)
        recipe['action_label_policy']='observed_dataset_candidate'
        text=compile_control(recipe,gate)
        self.assertIn('then lowers it again',text)
        self.assertNotIn('keeps it open',text)
        self.assertEqual(recipe['expected_action'],'open_hold')
        for change in [{'passed':False},{'requested_action':'close_hold'},{'source_prompt_fidelity':True}]:
            bad=copy.deepcopy(gate);bad.update(change)
            with self.assertRaises(ValueError):compile_control(recipe,bad)
        gate['stages']['fit']['entities']['case']['expected']='open_hold'
        with self.assertRaisesRegex(ValueError,'fitted action'):compile_control(recipe,gate)

    def test_appearance_numbering_follows_actual_asset_order(self):
        recipe=make_recipes.build_recipes()[1]
        recipe['appearance']=list(reversed(recipe['appearance']))
        text=compile_control(recipe)
        self.assertIn('Image 1 supplies only the material of the wooden tabletop.',text)
        self.assertIn('Image 3 supplies only the appearance of the adult woman wearing a blue cardigan.',text)
        recipe['appearance'][0]['role']='layout'
        with self.assertRaisesRegex(ValueError,'appearance'):compile_control(recipe)

    def test_unsupported_scene_topology_is_not_silently_rewritten(self):
        recipe=make_recipes.build_recipes()[0]
        recipe['scene_plan']['relations']=[]
        with self.assertRaisesRegex(ValueError,'support'):compile_source(recipe)
        recipe=make_recipes.build_recipes()[0]
        recipe['scene_plan']['entities'].append(dict(id='extra',representation='box'))
        with self.assertRaisesRegex(ValueError,'supports one'):compile_source(recipe)

    def test_import_and_build_leave_historical_recipes_unchanged(self):
        root=Path(make_recipes.__file__).parent/'recipes'
        before={p:p.read_bytes() for p in root.rglob('*.json')}
        importlib.reload(make_recipes)
        first=make_recipes.build_recipes();first[0]['scene_plan']['entities'][0]['posture']='corrupted'
        self.assertEqual(make_recipes.build_recipes()[0]['scene_plan']['entities'][0]['posture'],'seated')
        self.assertEqual(before,{p:p.read_bytes() for p in root.rglob('*.json')})

    def test_writer_requires_new_directory_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'fresh'
            make_recipes.write_recipes(out)
            before={p:p.read_bytes() for p in out.glob('*.json')}
            self.assertEqual(len(before),3)
            for data in before.values():
                self.assertEqual(json.loads(data)['semantic_context']['actor_posture'],'seated')
            with self.assertRaises(FileExistsError):make_recipes.write_recipes(out,'standing')
            self.assertEqual(before,{p:p.read_bytes() for p in out.glob('*.json')})


if __name__=='__main__':unittest.main()
