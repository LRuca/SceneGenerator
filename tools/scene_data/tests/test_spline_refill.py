import unittest

from tools.scene_data.spline_refill import merge_samples, targets


class SplineRefillTests(unittest.TestCase):
    def test_targets_source_interaction_inside_sparse_intervals(self):
        spatial = dict(repeated_member_tracks={"row": {}}, entities=[
            dict(id="moving", axis_bend=dict(model="spline", landmarks={"front": {"station": .1}},
                 track_keys=[{"frame": t} for t in (0,2,10,12)]))])
        rel = dict(kind="occludes", enforce_local_order=True, subject="row", object="moving",
                   source_regions=[{"frame": t} for t in (4,7,11)])
        groups = [dict(phases=[dict(relations=[rel])])]
        request, = targets(spatial, dict(groups=groups))
        self.assertEqual(request["entity"], "moving")
        self.assertEqual(request["frames"], [3,4,5,6,7,8])
        self.assertEqual(request["landmarks"], {"front": .1})
        self.assertEqual(targets(spatial, dict(groups=[])), [])

    def test_merges_only_requested_new_samples_and_recognized_names(self):
        spec = dict(entity="moving", representation="spline", landmarks=[{"id": "front"}],
                    samples=[dict(frame=1, axis=[[0,0],[1,1]])])
        response = dict(entity="moving", representation="spline", samples=[
            dict(frame=1, tracks={"front": [.2,.3]}),
            dict(frame=2, tracks={"front": [.4,.5], "imagined": [.5,.2]}),
            dict(frame=3, tracks={"front": [.2,.7]})])
        result, = merge_samples([spec], [response], [dict(entity="moving", frames=[1,2])])
        self.assertEqual(result["samples"][0], spec["samples"][0])
        self.assertEqual(result["samples"][1], dict(frame=2, tracks={"front": [.4,.5]}))
        self.assertEqual(result["refill_frames"], [2])

    def test_section_only_refill_preserves_axis_and_rejects_unoffered_frame(self):
        keys = [dict(frame=t, axis=[[0, 0], [1, 1]]) for t in (1, 3, 5)]
        bend = dict(model="spline", keys=keys, landmarks={}, track_keys=[{"frame": 1}, {"frame": 5}])
        spatial = dict(entities=[dict(id="moving", axis_bend=bend)])
        relation = dict(kind="occludes", enforce_local_order=True, subject="moving", object="wall",
                        source_regions=[dict(frame=3)])
        request, = targets(spatial, dict(groups=[dict(phases=[dict(relations=[relation])])]))
        self.assertEqual(request["section_frames"], [1, 3, 5])
        section = [[.3, .2], [.3, .5]]
        spec = dict(entity="moving", representation="spline", samples=keys)
        response = dict(entity="moving", representation="spline",
                        samples=[dict(frame=t, section_segment=section) for t in (3, 7)])
        result, = merge_samples([spec], [response], [request])
        self.assertEqual(result["samples"], [keys[0], dict(keys[1], section_segment=section), keys[2]])
        self.assertEqual(result["refill_frames"], [])
