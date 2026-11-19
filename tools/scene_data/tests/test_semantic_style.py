"""Color encodes semantics without conflating motion, material or identity."""
import importlib.util
from pathlib import Path
import unittest
import math

root = Path(__file__).resolve().parents[1]
source = root/'runtime/semantic_style.py'
if not source.exists():
    source = root.parents[1]/'scene_baseline/semantic_style.py'
spec = importlib.util.spec_from_file_location('style', source)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)


class SemanticStyleTests(unittest.TestCase):
    def entity(self, eid, role, material, motion='static'):
        return dict(id=eid, motion=motion, semantic_style=dict(role=role, material=material))

    def test_motion_and_order_do_not_change_identity_color(self):
        a=self.entity('person','primary','fabric');b=self.entity('prop','key_prop','wood')
        first=style.resolve([a,b]);a['motion']='deformable'
        self.assertEqual(first,style.resolve([b,a]))

    def test_static_key_prop_is_distinct_from_support(self):
        result=style.resolve([self.entity('box','key_prop','plastic'),self.entity('table','support','wood')])
        self.assertNotEqual(result['box']['albedo'],result['table']['albedo'])
        self.assertNotEqual(result['box']['material'],result['table']['material'])

    def test_material_changes_surface_not_identity_hue(self):
        a=self.entity('box','primary','metal');b=self.entity('box','primary','wood')
        self.assertEqual(style.resolve([a])['box']['albedo'],style.resolve([b])['box']['albedo'])
        self.assertNotEqual(style.MATERIALS['metal'],style.MATERIALS['wood'])

    def test_cat_chest_hash_collision_is_separated_jointly(self):
        cat=self.entity('cat','primary','fur');chest=self.entity('chest','key_prop','plastic')
        colors=style.resolve([cat,chest])
        self.assertGreater(math.dist(style.lab(colors['cat']['albedo']),style.lab(colors['chest']['albedo'])),50)
        self.assertEqual(colors,style.resolve([chest,cat]))

    def test_explicit_agent_hues_and_neutral_support(self):
        cat=self.entity('cat','primary','fur');chest=self.entity('chest','key_prop','plastic')
        cat['semantic_style']['hue']=.61;chest['semantic_style']['hue']=.08
        floor=self.entity('floor','support','stone')
        colors=style.resolve([floor,chest,cat])
        self.assertEqual(colors['cat']['hue'],.61)
        self.assertEqual(colors['chest']['hue'],.08)
        self.assertEqual(len(set(colors['floor']['albedo'])),1)


if __name__=='__main__':unittest.main()
