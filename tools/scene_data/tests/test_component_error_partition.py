import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from component_error_partition import partition


class ComponentPartitionTests(unittest.TestCase):
    def test_actual_render_distinguishes_missing_shape_from_wrong_foreground(self):
        from scene_baseline.geometry import box_matrix,render_parts
        K=np.array([[60.,0,32],[0,60.,32],[0,0,1.]])
        camera=np.eye(4)
        subject=dict(kind='sphere',canonical_to_world=box_matrix([0,0,4],[2,2,2]))
        # Same observed pixels first explained by the subject, then stolen by a
        # nearer wide box. Shrinking the subject produces projection misses instead.
        _,alone=render_parts([subject],K,camera,64,64);target=alone==0
        cover=dict(kind='box',canonical_to_world=box_matrix([0,0,2],[2,2,.2]))
        _,joint=render_parts([subject,cover],K,camera,64,64)
        blocked=partition(target,target,joint,0,['subject','cover'])
        self.assertEqual(blocked['occlusion_miss_pixels'],int(target.sum()))
        self.assertEqual(blocked['projection_miss_pixels'],0)
        self.assertEqual(blocked['blockers'],{'cover':int(target.sum())})
        smaller=dict(kind='sphere',canonical_to_world=box_matrix([0,0,4],[1,1,1]))
        _,small=render_parts([smaller],K,camera,64,64)
        missing=partition(target,small==0,small,0,['subject'])
        self.assertGreater(missing['projection_miss_pixels'],0)
        self.assertEqual(missing['occlusion_miss_pixels'],0)
        self.assertEqual(missing['source_pixels'],missing['projection_miss_pixels']+missing['explained_pixels'])

    def test_inconsistent_render_or_coordinates_are_rejected(self):
        target=np.ones((2,2),bool);joint=np.zeros((2,2),int)
        with self.assertRaisesRegex(ValueError,'outside'):partition(target,~target,joint,0,['subject'])
        with self.assertRaisesRegex(ValueError,'coordinates'):partition(target,target,joint[:1],0,['subject'])


if __name__=='__main__':unittest.main()
