import unittest

import numpy as np

from tools.scene_data.annotate import map_coordinates, normalize


class AnnotationTests(unittest.TestCase):
    def test_crop_coordinates_map_to_source_and_geometry_pixel_centers(self):
        view = {"crop_xyxy": [12, 8, 52, 28], "image_wh": [20, 10],
                "source_to_geometry": [[2, 0, .5], [0, 3, 1], [0, 0, 1]]}
        source, geometry = map_coordinates([[.25, .75]], view)
        np.testing.assert_allclose(source, [[21.5, 22.5]])
        np.testing.assert_allclose(geometry, [[43.5, 68.5]])

    def test_wrong_candidate_crop_is_rejected_and_unknown_survives(self):
        view = {"candidate_id": "car:1", "entity_id": "car", "source_frame": 9,
                "geometry_frame": 4, "time_s": 0.75}
        packet = {"observations": [{"entity_id": "car", "candidate_ids": ["car:1", "car:2"]}],
                  "images": {"car_1": view, "car_2": dict(view, candidate_id="car:2")}}
        contact = {"entity_id": "car", "part_id": "tire", "kind": "contact",
                   "visibility": "unknown", "image_id": "car_1"}
        doc = {"selections": [{"entity_id": "car", "candidate_id": "car:1",
                               "reason": "visible SUV", "image_ids": ["car_1"]}],
               "observations": [dict(contact, image_id="car_2"), contact]}
        result = normalize(doc, packet)
        self.assertEqual(len(result["rejected"]), 1)
        self.assertEqual(result["unresolved_entities"], [])
        self.assertEqual(result["observations"][0]["visibility"], "unknown")
        self.assertNotIn("geometry_point", result["observations"][0])

    def test_split_tracks_select_a_list_and_each_candidate_once(self):
        view = {"candidate_id": "rider:1", "entity_id": "rider", "source_frame": 9,
                "geometry_frame": 4, "time_s": 0.75}
        packet = {"observations": [{"entity_id": "rider", "candidate_ids": ["rider:0", "rider:1"]},
                                   {"entity_id": "person", "candidate_ids": ["person:0", "person:1"]}],
                  "images": {"r1": view, "p1": dict(view, entity_id="person", candidate_id="person:1"),
                             "p0": dict(view, entity_id="person", candidate_id="person:0")}}
        contact = {"entity_id": "rider", "part_id": "tire", "kind": "contact",
                   "visibility": "unknown", "image_id": "p1"}
        doc = {"selections": [{"entity_id": "rider", "candidate_id": ["rider:1", "person:1"],
                               "reason": "same rider", "image_ids": ["r1", "p1"]},
                              {"entity_id": "person", "candidate_id": "person:1",
                               "reason": "claimed twice", "image_ids": ["p1"]}],
               "observations": [contact]}
        result = normalize(doc, packet)
        self.assertEqual(result["selections"][0]["candidate_ids"], ["rider:1", "person:1"])
        self.assertEqual(result["observations"][0]["candidate_id"], "person:1")
        self.assertEqual([r["kind"] for r in result["rejected"]], ["selection"])
        self.assertEqual(result["unresolved_entities"], ["person"])
