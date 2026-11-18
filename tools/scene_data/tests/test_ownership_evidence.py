import numpy as np
from scene_baseline.ownership_evidence import ownership_evidence

def test_omitted_limbs_are_not_false_depth_order_evidence():
 source=np.ones((10,10),bool);represented=np.zeros_like(source);represented[:6]=True
 hands=np.zeros_like(source);hands[6:]=True
 q=ownership_evidence(source,represented,hands)
 assert q['full_mask_fraction']==.4 and q['fraction']==0 and q['unrepresented_source_pixels']==40
 # The same occluder covering represented head/body must still be rejected.
 wrong=hands.copy();wrong[:3]=True
 assert ownership_evidence(source,represented,wrong)['fraction']==.5
 assert not ownership_evidence(source,np.zeros_like(source),wrong)['known']

if __name__=='__main__':
 test_omitted_limbs_are_not_false_depth_order_evidence();print('PASS omitted-limb scope, real represented occlusion and missing evidence')
