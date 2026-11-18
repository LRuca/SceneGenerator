import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from observation_policy import parent_visibility_frame

def test_observability_not_spikes_or_crop():
 masks=np.zeros((30,40,40),bool);masks[:,12:22,12:22]=True
 masks[8:15,5:30,10:30]=True
 masks[22,:,:]=True
 frame,meta=parent_visibility_frame(masks)
 assert 8<=frame<15 and not meta['parent_cropped']
 try:parent_visibility_frame(np.zeros_like(masks))
 except ValueError:pass
 else:raise AssertionError('Missing parent must not create a query frame')

if __name__=='__main__':
 test_observability_not_spikes_or_crop();print('PASS observation frame selection ignores crop and transient spikes')
