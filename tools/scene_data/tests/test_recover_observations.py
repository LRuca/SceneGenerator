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


    def test_package_preserves_second_round_review_policy(self):
        from pathlib import Path
        from unittest.mock import patch

        from tools.scene_data import run_auto

        model = Path("/automatic/model_r1")
        parent = str(model.with_name("model_r0"))
        with patch.object(run_auto, "read_json", return_value={"policy": "agent", "revision_parent": parent}):
            command = run_auto.package_command(model)
        self.assertEqual(command[-2:], ["--revision-parent", parent])


    def test_annotation_batches_preserve_list_of_candidates(self):
        from tools.scene_data.annotate import merge_results

        first = dict(entity_id="prop", candidate_id=["a", "b"], image_ids=["f0"], reason="Same prop")
        later = dict(entity_id="prop", candidate_id=["b", "c"], image_ids=["f1"], reason="Same prop")
        result = merge_results([dict(selections=[row], observations=[]) for row in (first, later)])
        selected = result["selections"][0]
        self.assertEqual(selected["candidate_id"], ["a", "b", "c"])
        self.assertEqual(selected["image_ids"], ["f0", "f1"])
