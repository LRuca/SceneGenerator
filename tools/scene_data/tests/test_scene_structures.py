"""People, generic objects, static structures and observed depth order in the compiler."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_baseline.object_sfm import align, chordal_mean
from scene_baseline.storage import reference, write_json
from scipy.spatial.transform import Rotation
from tools.scene_data import annotate, compile_hypotheses as ch, plan_scene
from tools.scene_data.proxy_templates import landmark_local

N, H, W = 25, 60, 120
PROMPT = "A man walks behind a counter in a shop and passes a box."


def plan_doc():
    return dict(analysis="A man walks behind a counter.", camera_evidence="Static camera.",
                entities=[dict(id="man", label="man in red", query="man in red", query_frame=8,
                               category="person", role="primary", material="fabric", evidence="clear"),
                          dict(id="crate", label="wooden crate", query="wooden crate", query_frame=8,
                               category="generic", role="key_prop", material="wood", evidence="clear",
                               proportions=[2, 1, 1], upright=True)],
                supports=[dict(id="floor", label="floor", evidence="under the man")],
                structures=[dict(id="rear_wall", label="rear wall", kind="wall", evidence="behind the man"),
                            dict(id="counter", label="counter", kind="object", proportions=[3, 1.5, 1],
                                 evidence="hides the man's legs"),
                            dict(id="bad", label="x", kind="roof", evidence="?")],
                prompt_assessment=[dict(quote="walks behind a counter", status="supported", evidence="yes")],
                control_prompt="A man walks behind a counter.")


def synthetic(root):
    run = root / "model" / "case_n50"
    (run / "geometry").mkdir(parents=True)
    np.save(run / "rgb.npy", np.random.default_rng(0).random((N, H, W, 3)).astype(np.float32))
    (run / "rgb.mp4").write_bytes(b"synthetic")
    write_json(run / "run.json", dict(frames=N, fps=12.0, prompt=PROMPT))
    write_json(run / "geometry/manifest.json", dict(source_rgb=reference(run / "rgb.npy")))
    depth = np.full((N, H, W), 10., np.float32)   # the wall is far
    man = np.zeros((1, N, H, W), np.uint8)
    crate = np.zeros((1, N, H, W), np.uint8)
    for t in range(N):
        x = 20 + t
        man[0, t, 10:50, x:x + 10] = 1
        depth[t, 10:50, x:x + 10] = 5.
        crate[0, t, 35:50, x + 10:x + 30] = 1       # touches the man on his right, nearer
        depth[t, 35:50, x + 10:x + 30] = 3.
    for name, masks in (("man", man), ("crate", crate)):
        (run / f"sam/{name}").mkdir(parents=True)
        np.savez(run / f"sam/{name}/masks.npz", masks=masks, ids=np.array(["c0"]))
        write_json(run / f"sam/{name}/manifest.json", dict(entity=name, candidate_ids=["c0"],
                                                           data=reference(run / f"sam/{name}/masks.npz")))
    bundle = dict(depth=depth, frame_indices=np.arange(N), original_to_model=np.repeat(np.eye(3)[None], N, 0))
    return run, bundle


def rows():
    out = []
    for t in (0, 8, 16, 24):
        x = 20 + t
        out += [dict(entity_id="man", kind="landmark", part_id="head", visibility="visible", geometry_frame=t,
                     geometry_point=[x + 5, 10]),
                dict(entity_id="man", kind="landmark", part_id="knee", visibility="visible", geometry_frame=t,
                     geometry_point=[x + 5, 40]),
                dict(entity_id="man", kind="facing", part_id="body", visibility="visible", geometry_frame=t,
                     geometry_point=[x + 5, 20], facing_deg=90.)]
        corners = dict(corner_pnp=[x + 29, 49], corner_nnp=[x + 10, 49], corner_ppp=[x + 29, 35],
                       corner_npp=[x + 10, 35])
        out += [dict(entity_id="crate", kind="landmark", part_id=p, visibility="visible", geometry_frame=t,
                     geometry_point=v) for p, v in corners.items()]
    out.append(dict(entity_id="man", kind="support", part_id="floor", visibility="visible", geometry_frame=8,
                    geometry_polygon=[[0, 50], [119, 50], [119, 59], [0, 59]]))
    for t in (0, 12):
        out.append(dict(entity_id="rear_wall", kind="region", part_id="rear_wall", geometry_frame=t,
                        geometry_polygon=[[0, 0], [119, 0], [119, 30], [0, 30]]))
        out += [dict(entity_id="counter", kind="corner", part_id=p, geometry_frame=t, geometry_point=v)
                for p, v in dict(corner_npp=[90, 30], corner_ppp=[118, 30], corner_pnp=[118, 58],
                                 corner_nnp=[90, 58]).items()]
    return dict(selections=[dict(entity_id="man", candidate_id="c0"), dict(entity_id="crate", candidate_id="c0")],
                observations=out)


class StructureCompileTests(unittest.TestCase):
    def test_plan_keeps_structures_and_human_representation(self):
        plan = plan_scene.normalize(plan_doc(), PROMPT, [0, 8], N)
        self.assertEqual([s["id"] for s in plan["structures"]], ["rear_wall", "counter"])
        self.assertEqual(plan["structures"][1]["proportions"], [1., .5, .333])
        self.assertEqual(plan["entities"][1]["proportions"], [1., .5, .5])
        recipe = plan_scene.build_recipe(plan, dict(case="c", seed=0, model="m", prompt=PROMPT, frames=N, fps=12.))
        reps = {e["id"]: e["representation"] for e in recipe["scene_plan"]["entities"]}
        self.assertEqual(reps, dict(man="two_hinge_human", crate="box"))

    def test_generic_corners_are_box_landmarks(self):
        entity = dict(proportions=[1, .5, .5])
        self.assertEqual(landmark_local("generic", "corner_pnp", None, entity), [.5, -.5, .5])
        self.assertIsNone(landmark_local("generic", "front", None, entity))

    def test_compile_people_structures_and_depth_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, bundle = synthetic(root)
            write_json(root / "annotations.json", rows())
            plan = plan_scene.normalize(plan_doc(), PROMPT, [0, 8], N)
            write_json(root / "plan.json", plan)
            write_json(root / "recipe.json", plan_scene.build_recipe(
                plan, dict(case="c", seed=0, model="m", prompt=PROMPT, frames=N, fps=12.)))
            with patch.object(ch, "load_bundle", return_value=({"source_rgb": reference(run / "rgb.npy")}, bundle)):
                out, report = ch.compile_run(run, root / "annotations.json", root / "plan.json",
                                             root / "recipe.json", root / "compiled")
            self.assertEqual(set(report["written"]), {"spatial", "structure", "interaction", "candidate_selection"})
            spatial = {e["id"]: e for e in json.loads((out / "spatial_hypotheses.json").read_text())["entities"]}
            man = spatial["man"]
            self.assertEqual(man["kind"], "two_hinge_human")
            self.assertEqual([k["frame"] for k in man["keyframes"]], [0, 8, 16, 24])
            key = man["keyframes"][0]
            self.assertEqual(key["inferred"], ["waist", "ankle"])
            self.assertAlmostEqual(key["landmarks"]["ankle"][1], 49.5 / H, places=3)
            self.assertEqual(man["facing"]["keys"][0]["offset_deg"], 90.)
            crate = spatial["crate"]["rigid_pose"]
            self.assertTrue(crate["object_sfm"])
            self.assertEqual(crate["size_ratio"], [1., .5, .5])
            structure = json.loads((out / "structure_hypotheses.json").read_text())
            self.assertEqual({p["id"]: p["role"] for p in structure["layout"]}, dict(floor="ground", rear_wall="wall"))
            counter = structure["shapes"][0]
            self.assertEqual(counter["entity"], "counter")
            self.assertTrue(counter["unsegmented_background"])
            self.assertNotIn("_regions", counter)
            interaction = json.loads((out / "interaction_hypotheses.json").read_text())
            relations = [r for p in interaction["groups"][0]["phases"] for r in p["relations"]]
            occludes = {(r["subject"], r["object"]) for r in relations if r["kind"] == "occludes"}
            self.assertIn(("crate", "man"), occludes)
            # The wall never hides an entity: it is a perspective backdrop, not a solid.
            self.assertEqual({r["kind"] for r in relations if r["object"] == "rear_wall"}, set())
            wall = next(p for p in structure["layout"] if p["id"] == "rear_wall")
            self.assertEqual(wall["mode"], "perspective")
            self.assertEqual(report["depth_order"]["backdrops"], ["rear_wall"])
            members = {m["entity"]: m["adjust"] for m in interaction["groups"][0]["members"]}
            self.assertEqual(members["man"], ["root"])
            self.assertNotIn("rear_wall", members)


class AnnotateStructureTests(unittest.TestCase):
    def test_structure_and_facing_observations(self):
        view = dict(candidate_id=None, source_frame=0, geometry_frame=0, time_s=0., crop_xyxy=[0, 0, 100, 50],
                    source_to_geometry=np.eye(3).tolist())
        crop = dict(view, candidate_id="c0")
        images = dict(full=view, crop=crop)
        structures = dict(wall="wall", desk="object")
        row = dict(entity_id="desk", part_id="corner_pnp", image_id="full", kind="corner", point=[1.1, .5])
        self.assertAlmostEqual(annotate.normalize_observation(row, images, {}, structures)["geometry_point"][0], 109.5)
        with self.assertRaises(ValueError):
            annotate.normalize_observation(dict(row, kind="region"), images, {}, structures)
        with self.assertRaises(ValueError):
            annotate.normalize_observation(dict(row, image_id="crop"), images, {}, structures)
        facing = dict(entity_id="man", part_id="body", image_id="crop", kind="facing", visibility="visible",
                      point=[.5, .5], facing_deg=-45)
        self.assertEqual(annotate.normalize_observation(facing, images, dict(man=["c0"]))["facing_deg"], -45.)
        with self.assertRaises(ValueError):
            annotate.normalize_observation(dict(facing, facing_deg=270), images, dict(man=["c0"]))


class ObjectSfmTests(unittest.TestCase):
    def test_align_recovers_basis_and_scale(self):
        rng = np.random.default_rng(1)
        n = 6
        c2w = np.tile(np.eye(4), (n, 1, 1))
        c2w[:, :3, 3] = rng.normal(size=(n, 3))
        Q = Rotation.from_rotvec([.1, .4, -.2]).as_matrix()
        u, s = np.array([.2, -.1, .3]), 2.5
        poses, bases, roots = {}, [], []
        for t in range(n):
            R = Rotation.from_rotvec(rng.normal(scale=.3, size=3)).as_matrix()
            tt = rng.normal(size=3)
            poses[t] = (R, tt)
            bases.append(R @ Q)
            roots.append(R @ u + s * tt + c2w[t, :3, 3])
        frames = np.array([0, 2, 5])
        fit = align(poses, c2w, frames, np.array(bases)[frames], np.array(roots)[frames])
        self.assertAlmostEqual(fit["scale"], s, places=6)
        np.testing.assert_allclose(fit["rot"][3], bases[3], atol=1e-6)
        np.testing.assert_allclose(fit["center"][4], roots[4], atol=1e-6)
        self.assertLess(max(fit["spread_deg"]), 1e-4)
        np.testing.assert_allclose(chordal_mean(np.stack([Q, Q])), Q, atol=1e-9)


if __name__ == "__main__":
    unittest.main()


class ImageBatchTest(unittest.TestCase):
    def test_batches_respect_limit_and_keep_overviews(self):
        from tools.scene_data.annotate import image_batches, merge_results
        images = {}
        for f in range(0, 60, 2):
            images[f"full_g{f:03d}"] = dict(geometry_frame=f, entity_id=None)
        for e in ("a", "b", "c"):
            for f in range(0, 60, 2):
                images[f"crop_{e}_g{f:03d}"] = dict(geometry_frame=f, entity_id=e)
        batches = image_batches(images, limit=45)
        self.assertTrue(all(len(b) <= 45 for b in batches))
        self.assertEqual(set().union(*map(set, batches)), set(images))
        for b in batches:
            for i in b:
                if images[i]["entity_id"]:
                    self.assertIn(f"full_g{images[i]['geometry_frame']:03d}", b)
        merged = merge_results([
            dict(selections=[dict(entity_id="a", candidate_id="a:1", image_ids=["x"])], observations=[dict(entity_id="a", part_id="p", kind="landmark", image_id="x")]),
            dict(selections=[dict(entity_id="a", candidate_id="a:2", image_ids=["y"])], observations=[dict(entity_id="a", part_id="p", kind="landmark", image_id="x")])])
        self.assertEqual(merged["selections"][0]["candidate_ids"], ["a:1", "a:2"])
        self.assertEqual(len(merged["observations"]), 1)


class StructureRuleTests(unittest.TestCase):
    def test_annotation_request_can_reduce_rejected_image_batch(self):
        from unittest.mock import patch
        from tools.scene_data.annotate import image_batches, request_annotations
        from tools.scene_data.vlm_client import VLMRequestError

        images = {str(i): dict(source_frame=i, geometry_frame=i, time_s=float(i), image={},
                               image_wh=[20,20], entity_id=None, candidate_id=None) for i in range(12)}
        self.assertEqual([len(batch) for batch in image_batches(images, limit=5)], [5,5,2])
        packet = dict(images=images, observations=[], source_prompt="source")
        result = dict(selections=[], observations=[])
        calls = []

        def call(system, parts, **kwargs):
            count = len(parts[1:])//2
            calls.append(count)
            if count > 6:
                raise VLMRequestError("limit", 1, 400)
            return {}, result

        with patch("tools.scene_data.annotate.verify"), patch("tools.scene_data.annotate.image_part"), patch(
                "tools.scene_data.annotate.chat_json", side_effect=call):
            merged, raw = request_annotations(packet, "model", "url", 10)
        self.assertEqual(calls, [12,6,6])
        self.assertEqual(merged, result)
        self.assertEqual(len(raw), 2)

    def test_repeated_row_becomes_separate_members(self):
        doc = plan_doc()
        doc["structures"].append(dict(id="poles", label="row of poles", kind="object", proportions=[1, .6, .05],
                                      repeat=dict(count=5, part="cylinder"), evidence="row"))
        plan = plan_scene.normalize(doc, PROMPT, [0, 8], N)
        spec = next(s for s in plan["structures"] if s["id"] == "poles")
        self.assertEqual(spec["repeat"], dict(count=5, part="cylinder"))
        rows = {"poles": [dict(entity_id="poles", part_id=f"corner_{c}", kind="corner", geometry_frame=0,
                               geometry_point=[x * W, y * H])
                          for c, x, y in (("nnp", .1, .9), ("pnp", .9, .9), ("npp", .1, .3), ("ppp", .9, .3))]}
        _, shapes, _ = ch.background_structures(rows, dict(structures=[spec]), set(), H, W)
        parts = shapes[0]["parts"]
        self.assertEqual([p["kind"] for p in parts], ["cylinder"] * 5)
        self.assertLess(parts[0]["size"][0], .2)
        self.assertEqual(shapes[0]["_regions"], {})

    def test_cut_off_person_is_a_box(self):
        from tools.scene_data import run_auto
        plan = plan_scene.normalize(plan_doc(), PROMPT, [0, 8], N)
        with patch.object(run_auto, "cut_off", return_value=True), \
                patch.object(run_auto, "read_json", return_value=dict(candidate_ids=["x"])):
            recipe, _ = run_auto.recipe_for(plan, dict(case="c", seed=0, model="m", prompt=PROMPT, frames=N, fps=12.),
                                            dict(selections=[dict(entity_id=e["id"], candidate_id="x")
                                                             for e in plan["entities"]]), Path("."))
        reps = {e["id"]: e["representation"] for e in recipe["scene_plan"]["entities"]}
        self.assertEqual(reps["man"], "box")


class StructureGeometryTests(unittest.TestCase):
    def test_repeat_member_strips_follow_perspective(self):
        corners = {0: {(-.5, .5, .5): [.1, .1], (.5, .5, .5): [.9, .3], (-.5, -.5, .5): [.1, .9],
                       (.5, -.5, .5): [.9, .7]}}
        parts = [dict(id=f"c{i}", center=[c, 0, 0]) for i, c in enumerate(np.linspace(-.45, .45, 4))]
        strips = ch.member_strips(corners, parts, .1)[0]
        self.assertEqual(len(strips), 4)
        widths = [max(p[0] for p in s["polygon"]) - min(p[0] for p in s["polygon"]) for s in strips]
        heights = [max(p[1] for p in s["polygon"]) - min(p[1] for p in s["polygon"]) for s in strips]
        self.assertGreater(heights[0], heights[-1])  # the far end is shorter in the image
        self.assertTrue(all(w > 0 for w in widths))

    def test_opening_and_traversal_use_source_frame_evidence(self):
        quad = [[.4, .2], [.6, .2], [.6, .6], [.4, .6]]
        wall = dict(id="wall", role="wall", mode="perspective", regions=[
            dict(frame=t, polygon=[[.1, .1], [.9, .1], [.9, .8], [.1, .8]]) for t in (0, 1, 2)])
        plan = dict(passages=plan_scene.normalize_passages([
            dict(id="door", wall="wall", evidence="Visible jambs",
                 views=[dict(frame=t, uv=quad) for t in (0, 1)],
                 traversal=dict(subject="actor", evidence="Crosses threshold",
                                keys=[dict(frame=t, distance=t - 1) for t in (0, 1, 2)]))],
            ["wall"], ["actor"], [0, 1, 2], set()))
        mask = np.ones((3, 20, 20), bool)
        passages, phases = ch.opening_phases(
            plan, [wall], {"actor": mask}, np.repeat(np.eye(3)[None], 3, axis=0), (20, 20), (20, 20))
        self.assertEqual(passages, {"door"})
        self.assertEqual(phases[0]["relations"][0]["kind"], "traverses")
        self.assertNotIn("mode", wall)
        np.testing.assert_allclose(wall["openings"][0]["views"][0]["uv"], quad)

    def test_assembly_outline_overlap_does_not_establish_depth_order(self):
        h, w = 100, 130
        actor = np.zeros((1, h, w), bool)
        actor[:, 21:74, 37:58] = True
        shapes = {"cabinet": {0: [[.1, .5], [.8, .5], [.8, .9], [.1, .9]]}}
        depth = np.ones(actor.shape)
        phases, _ = ch.depth_order({"actor": actor}, depth, [], shapes, h, w, 1)
        self.assertEqual(phases, [])
        depth[actor] = .6
        phases, _ = ch.depth_order({"actor": actor}, depth, [], shapes, h, w, 1)
        relation, = [r for phase in phases for r in phase["relations"]]
        self.assertEqual((relation["subject"], relation["object"]), ("actor", "cabinet"))
        polygon = np.asarray(relation["source_regions"][0]["polygon"])
        self.assertLess(np.ptp(polygon[:, 1]), .45)

    def test_depth_order_keeps_each_repeated_part(self):
        h, w = 80, 100
        mask = np.zeros((1, h, w), bool)
        mask[:, 20:50, 15:84] = True
        mask[:, 20:50, 32:37] = False
        members = [dict(id="post1", polygon=[[.32, .07], [.37, .07], [.37, .9], [.32, .9]]),
                   dict(id="post2", polygon=[[.61, .07], [.66, .07], [.66, .9], [.61, .9]])]
        phases, _ = ch.depth_order({"actor": mask}, np.ones(mask.shape), [], {}, h, w, 1, {"row": {0: members}})
        relations = [r for phase in phases for r in phase["relations"]]
        self.assertEqual({(r["subject"], r.get("subject_part"), r.get("object_part")) for r in relations},
                         {("row", "post1", None), ("actor", None, "post2")})

    def test_interpolate_strips_between_observations_only(self):
        first = [[.1, .2], [.2, .2], [.2, .8], [.1, .8]]
        last = [[.3, .2], [.4, .2], [.4, .8], [.3, .8]]
        got = ch.interpolate_strips({1: [dict(id="post", polygon=first)], 3: [dict(id="post", polygon=last)]})
        self.assertEqual(set(got), {1, 2, 3})
        self.assertEqual(got[2][0]["polygon"], [[.2, .2], [.3, .2], [.3, .8], [.2, .8]])

    def test_snap_members_moves_onto_seen_ridges(self):
        h, w = 100, 200
        image = np.full((h, w, 3), 200, np.uint8)
        truth = [.12, .40, .68, .93]  # true members: shifted, rescaled and uneven vs the layout
        for u in truth:
            x = int(20 + u * 160)
            image[10:90, x - 1:x + 2] = 20
        corners = {0: {(-.5, .5, .5): [.1, .1], (.5, .5, .5): [.9, .1], (-.5, -.5, .5): [.1, .9],
                       (.5, -.5, .5): [.9, .9]}}
        parts = [dict(id=f"c{i}", center=[c, 0, 0]) for i, c in enumerate(np.linspace(-.45, .45, 4))]
        got = ch.snap_members(corners, parts, .02, lambda t: image)[0]
        self.assertTrue(np.allclose(got, truth, atol=.02), got)

    def test_strip_fill_reads_occlusion_from_silhouette(self):
        region = np.zeros((40, 40), bool)
        region[5:35, 18:22] = True
        cut = np.zeros((40, 40), bool)
        cut[10:30, 8:18] = cut[10:30, 22:32] = True  # a nearer pole splits the silhouette
        self.assertLess(ch.strip_fill(region, cut), ch.STRIP_HOLLOW)
        whole = cut.copy()
        whole[10:30, 18:22] = True  # the body covers the pole
        self.assertGreater(ch.strip_fill(region, whole), ch.STRIP_FILLED)
        side = np.zeros((40, 40), bool)
        side[10:30, 25:35] = True  # only beside the strip: no evidence
        self.assertIsNone(ch.strip_fill(region, side))

    def test_lift_box_reaches_past_cut_border(self):
        from scene_baseline.temporal_occupancy import lift_box
        n, h, w = 3, 40, 60
        K = np.tile(np.array([[50., 0, 30], [0, 50, 20], [0, 0, 1]]), (n, 1, 1))
        a = dict(depth=np.full((n, h, w), 2.), K=K, c2w=np.tile(np.eye(4), (n, 1, 1)))
        mask = np.zeros((n, h, w), bool)
        boxes = []
        for t in range(n):
            x0 = 30 + 5 * t
            mask[t, 10:30, x0:w] = True
            boxes.append([x0, 10, w - 5, 29])
        centers, size, _ = lift_box(np.array(boxes, float), a, mask, np.eye(3))
        right = (centers[:, 0] + size[0] / 2) / (centers[:, 2] - size[2] / 2) * 50 + 30
        self.assertTrue(np.all(right >= w - 1.5))
