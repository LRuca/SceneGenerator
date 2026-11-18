import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from track_association import stitch_fragments

def test_only_continuous_same_parent_identity_can_stitch():
 p=np.ones((20,40,40),bool);m=np.zeros((2,20,40,40),bool)
 m[0,:9,10:25,10:25]=True;m[1,10:,11:26,10:25]=True
 merged,q=stitch_fragments(m,p);assert q['passed'] and merged.sum()==m.sum() and not merged[9].any()
 simultaneous=m.copy();simultaneous[1,8]=simultaneous[1,10]
 assert not stitch_fragments(simultaneous,p)[1]['passed']
 jumped=np.zeros_like(m);jumped[0]=m[0];jumped[1,10:,27:39,27:39]=True
 assert not stitch_fragments(jumped,p)[1]['passed']
 assert not stitch_fragments(m,np.zeros_like(p))[1]['passed']

if __name__=='__main__':
 test_only_continuous_same_parent_identity_can_stitch();print('PASS identity stitching, co-visible ambiguity, jumps and parent membership')
