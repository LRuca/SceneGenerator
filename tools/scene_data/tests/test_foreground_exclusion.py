import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_foreground_exclusion import exclusion


def test_underprojected_front_cannot_excuse_ghost_background_component():
    front=np.ones((10,10),bool);back=np.zeros_like(front)
    projection=np.zeros_like(front);projection[:3,:]=True
    result=exclusion(front,back,projection,projection)
    assert result['known'] and result['fraction']==1. and result['wrongly_visible_pixels']==30


def test_correct_joint_occlusion_and_ambiguous_source_are_separate():
    front=np.ones((10,10),bool);projection=np.ones_like(front);empty=np.zeros_like(front)
    correct=exclusion(front,empty,projection,empty)
    assert correct['known'] and correct['fraction']==0.
    ambiguous=exclusion(front,front,projection,projection)
    assert not ambiguous['known'] and ambiguous['source_ambiguity_pixels']==100


def test_no_projection_overlap_is_unknown_not_occlusion_proof():
    front=np.zeros((10,10),bool);front[:4]=True;projection=np.zeros_like(front);projection[6:]=True
    result=exclusion(front,np.zeros_like(front),projection,projection)
    assert not result['known'] and result['represented_foreground_pixels']==0
