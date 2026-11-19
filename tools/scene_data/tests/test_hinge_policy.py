"""Experimental geometry cannot silently replace recipes with no policy."""
import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runner import plan


def test_policy_is_explicit_and_bound_in_the_generated_plan():
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder);(root/'geometry').mkdir();(root/'geometry/manifest.json').write_text('{}')
        recipe=dict(observations=[],scene_plan=dict(entities=[],relations=[]))
        assert 'hinge_evidence_model' not in plan(recipe,root)
        recipe['hinge_evidence_model']='shared_surface'
        assert plan(recipe,root)['hinge_evidence_model']=='shared_surface'
        recipe['hinge_evidence_model']='joint_visibility'
        assert plan(recipe,root)['hinge_evidence_model']=='joint_visibility'


def test_unknown_solver_policy_rejects_instead_of_falling_back():
    recipe=dict(observations=[],scene_plan=dict(entities=[]),hinge_evidence_model='choose_whichever_passes')
    with unittest.TestCase().assertRaises(ValueError):plan(recipe,Path('/unused'))
