import numpy as np
from scene_baseline.lid_dimension import shared_lid_extent

def test_pose_imbalance_does_not_shorten_rigid_lid():
 lengths=np.array([.6]*49);visibility=np.array([.1]*49)
 lengths[10:15]=1.8;visibility[10:15]=.8
 lengths[30]=8.;visibility[30]=1.4
 extent,report=shared_lid_extent(lengths,visibility)
 assert abs(extent-1.8)<1e-8
 assert 30 not in report['selected_evidence_indices']
 assert len(report['selected_evidence_indices'])>=3
 # A long well-observed hold must retain the same metric size estimate.
 other,q=shared_lid_extent([1.8]*49,[.8]*49)
 assert abs(other-extent)<1e-8

if __name__=='__main__':
 test_pose_imbalance_does_not_shorten_rigid_lid();print('PASS rigid extent under pose imbalance and transient outlier')
