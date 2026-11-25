"""Source-frame grounding of VLM-proposed segmentation prompts."""
import unittest

from tools.scene_data.recover_observations import normalize_seeds


class ObservationRecoveryTests(unittest.TestCase):
    def test_only_bound_positive_source_prompts_are_accepted(self):
        seed = dict(entity_id="prop", frame=3, points=[[.2, .3], [.4, .6]],
                    point_labels=[1, 0], evidence="The material covers the positive point")
        choices = normalize_seeds(dict(seeds=[
            dict(seed, entity_id="unknown"), dict(seed, frame=2),
            dict(seed, point_labels=[0, 0]), dict(seed, points=[[1.2, 0.3], [.4, .6]]),
            seed, dict(seed, frame=5), dict(seed, frame=8),
        ]), {"prop": {}}, [3, 5, 8])
        self.assertEqual(set(choices), {"prop"})
        self.assertEqual([choice["frame"] for choice in choices["prop"]], [3, 5])
        self.assertEqual(choices["prop"][0]["point_labels"], [1, 0])
