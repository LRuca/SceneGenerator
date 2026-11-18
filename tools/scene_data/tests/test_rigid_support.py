import unittest,copy
import numpy as np
from scene_baseline.rigid_support import eligible,prepare_document
from scene_baseline.support_contact import contact_constraints,project_translation,SupportConstraintError
from test_support_relations import scene


class RigidSupportTests(unittest.TestCase):
    def fixture(self):
        s=scene();s['relations'][0]['contact_mode']='continuous';return s

    def test_semantic_compiler_never_edits_geometry_or_poses(self):
        original=self.fixture();prepared,selected=prepare_document(original)
        self.assertEqual(selected,['moving','support'])
        for before,after in zip(original['entities'],prepared['entities']):
            self.assertEqual(before['entity_to_world'],after['entity_to_world']);self.assertEqual(before['parts'],after['parts'])
            self.assertNotIn('fit_constraints',before)
        self.assertEqual(prepared['entities'][1]['fit_constraints']['root_translation_mode'],'support_normal')

    def test_moving_tangent_contact_has_no_normal_freedom(self):
        prepared,selected=prepare_document(self.fixture())
        with self.assertRaises(SupportConstraintError):contact_constraints(prepared,{'moving'},optimized=selected)
        contact=contact_constraints(prepared,{'moving'},optimized=selected,allow_rigid_tangent_motion=True)['moving']
        p=np.array([[-.5,3.,0.],[0.,-2.,0.],[.5,.4,0.]])
        q=project_translation(p,np.array(contact['normal']),contact['root_height'])
        np.testing.assert_allclose(q[:,[0,2]],p[:,[0,2]])
        np.testing.assert_allclose(q[:,1]-.5,.1,atol=1e-8)

    def test_continuous_contact_must_be_explicit(self):
        self.assertFalse(eligible(scene()))
        s=self.fixture();s['entities'][0]['deformation']={'schema':'unknown'}
        self.assertFalse(eligible(s))
        s=self.fixture();s['entities'][0]['entity_to_world'][1][0][0]=.5
        with self.assertRaises(ValueError):prepare_document(s)


if __name__=='__main__':unittest.main()
