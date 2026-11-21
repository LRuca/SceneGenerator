import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scene_baseline.spatial_feedback import get_pose_review_frames, project_box_axis


class RigidPoseFeedbackTests(unittest.TestCase):
    def test_signed_front_follows_final_transform(self):
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        transform[:3, 3] = [0, 0, 5]
        entity = {'entity_to_world': [transform.tolist()]}
        camera = {'c2w': np.eye(4)[None], 'K': np.eye(3)[None]}
        pixels = project_box_axis(entity, 0, [2, 1, 1], camera, '-x')
        np.testing.assert_allclose(pixels, [[0, .2], [0, -.2]], atol=1e-8)

    def test_review_adds_a_transition_within_a_visible_span(self):
        transforms = np.tile(np.eye(4), (10, 1, 1))
        transforms[4:, :3, :3] = Rotation.from_euler('y', 60, degrees=True).as_matrix()
        transforms[8:, :3, :3] = Rotation.from_euler('y', 160, degrees=True).as_matrix()
        entity = {'entity_to_world': transforms.tolist()}
        pose = dict(keyframes=[0, 4, 8], orientation_source=[
            'source_key', 'interpolated', 'interpolated', 'interpolated',
            'source_key', 'held_key', 'unseen', 'unseen', 'source_key', 'held_key',
        ])
        self.assertEqual(get_pose_review_frames(entity, pose), [0, 2, 4, 8])


if __name__ == '__main__':
    unittest.main()
