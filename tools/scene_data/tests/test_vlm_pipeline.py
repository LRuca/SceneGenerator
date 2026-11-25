"""VLM-driven pipeline glue: planner, compiler, reviewer and candidate selection, with mocked VLM."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_baseline.storage import reference, write_json
from tools.scene_data import compile_hypotheses as ch
from tools.scene_data import annotate, plan_scene, review_scene, vlm_client
from tools.scene_data.proxy_templates import contact_part, landmark_local

N, H, W = 49, 60, 120
PROMPT = "A silver SUV drives along a road and turns away as the camera pans."


def raw(content, finish="stop"):
    return {"model": "mock", "choices": [{"finish_reason": finish, "message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


class ClientTests(unittest.TestCase):
    def test_parse_fenced_json_and_reject_truncation(self):
        self.assertEqual(vlm_client.parse_json(raw('```json\n{"a": 1}\n```')), {"a": 1})
        with self.assertRaises(ValueError):
            vlm_client.parse_json(raw('{"a": 1}', "length"))
        self.assertEqual(vlm_client.usage(raw("{}"))["total_tokens"], 15)

    def test_chat_requires_key(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            with self.assertRaises(RuntimeError):
                vlm_client.chat("s", [vlm_client.text_part("x")])


class FakeClient:
    """Stand-in for openai.OpenAI: replays a script of exceptions / completions."""
    script = []
    calls = 0

    def __init__(self, **kwargs):
        self.chat = self
        self.completions = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def create(self, **kwargs):
        FakeClient.calls += 1
        item = FakeClient.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return type("R", (), {"choices": item["choices"], "model_dump": lambda self, mode: item})()


class RetryTests(unittest.TestCase):
    def run_script(self, script, **kwargs):
        import openai
        FakeClient.script, FakeClient.calls = list(script), 0
        waits = []
        with patch.dict("os.environ", {"OPENAI_API_KEY": "k"}), patch.object(openai, "OpenAI", FakeClient):
            out = vlm_client.chat_json("s", [vlm_client.text_part("x")], sleep=waits.append, **kwargs)
        return out, waits

    @staticmethod
    def drop():
        import httpx, openai
        return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))

    @staticmethod
    def status(code):
        import httpx, openai
        request = httpx.Request("POST", "http://x")
        return openai.APIStatusError("e", response=httpx.Response(code, request=request), body=None)

    def test_transient_failures_wait_and_retry(self):
        (raw_doc, doc), waits = self.run_script([self.drop(), self.status(503), raw('{"a": 2}')], wait_s=10)
        self.assertEqual(doc, {"a": 2})
        self.assertEqual(waits, [10, 20])
        self.assertEqual(FakeClient.calls, 3)

    def test_client_errors_are_not_retried(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script([self.status(400), raw("{}")])
        self.assertIn("1 attempt", str(ctx.exception))
        self.assertEqual(FakeClient.calls, 1)

    def test_retry_budget_is_bounded(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script([self.drop()] * 3, retries=2, wait_s=1)
        self.assertIn("3 attempt", str(ctx.exception))
        self.assertEqual(vlm_client.backoff(20, 15), vlm_client.MAX_WAIT_S)

    def test_unusable_reply_is_reasked(self):
        (raw_doc, doc), waits = self.run_script([raw("not json"), raw('{"a": 1}', "length"), raw('{"b": 3}')])
        self.assertEqual(doc, {"b": 3})
        self.assertEqual(FakeClient.calls, 3)


class TemplateTests(unittest.TestCase):
    def test_near_far_resolve_to_signed_local_points(self):
        self.assertEqual(landmark_local("vehicle", "front_hub_near", 1), [-.32, -.3, .48])
        self.assertEqual(landmark_local("vehicle", "front_hub_far", 1), [-.32, -.3, -.48])
        self.assertEqual(landmark_local("vehicle", "rear_hub_near", -1), [.32, -.3, -.48])
        self.assertIsNone(landmark_local("vehicle", "front_hub_near", None))
        self.assertEqual(landmark_local("bicycle_rider", "handlebar", None), [.22, -.015, 0])
        self.assertEqual(contact_part("vehicle", "rear_wheel_far", 1), "rear_negative")
        self.assertEqual(contact_part("bicycle_rider", "leading_wheel", None), "leading_wheel_volume")


def plan_doc():
    return dict(analysis="An SUV drives past and turns away.", camera_evidence="The camera pans.",
                entities=[dict(id="car", label="silver SUV", query="silver SUV", query_frame=8,
                               category="vehicle", role="primary", material="metal", evidence="clear")],
                supports=[dict(id="road", label="asphalt road", evidence="asphalt under the wheels")],
                prompt_assessment=[dict(quote="turns away", status="supported", evidence="rear visible")],
                control_prompt="A boxy SUV proxy drives along a road and turns away.")


class PlanTests(unittest.TestCase):
    def test_normalize_and_recipe(self):
        plan = plan_scene.normalize(plan_doc(), PROMPT, [0, 8, 16], N)
        self.assertEqual(plan["entities"][0]["category"], "vehicle")
        metadata = dict(case="case", seed=0, model="m", prompt=PROMPT, frames=80, fps=12.0)
        recipe = plan_scene.build_recipe(plan, metadata, keep=set(), appearance=())
        self.assertEqual(recipe["source_duration_s"], 7)
        self.assertIsInstance(recipe["source_duration_s"], int)
        self.assertEqual(recipe["scene_plan"]["entities"], [])
        self.assertEqual(recipe["observations"], plan_scene.observations(plan))
        fallbacks = recipe["observations"][0]["fallback_queries"]
        self.assertIn("car", fallbacks)
        self.assertNotIn(plan["entities"][0]["query"], fallbacks)


def synthetic_run(root):
    run = root / "model" / "case_n50"
    (run / "geometry").mkdir(parents=True)
    rgb = np.random.default_rng(0).random((N, H, W, 3)).astype(np.float32)
    np.save(run / "rgb.npy", rgb)
    (run / "rgb.mp4").write_bytes(b"synthetic")
    write_json(run / "run.json", dict(frames=N, fps=12.0, prompt=PROMPT))
    write_json(run / "geometry/manifest.json", dict(source_rgb=reference(run / "rgb.npy")))
    masks = np.zeros((2, N, H, W), np.uint8)
    for t in range(N):
        if 20 <= t <= 26:
            continue  # unseen interval inside the clip
        x = 10 + t
        masks[1, t, 20:40, x:x + 40] = 1
    masks[1, 28] = 0  # one-frame dropout closed by the gap rule
    (run / "sam/car").mkdir(parents=True)
    np.savez(run / "sam/car/masks.npz", masks=masks, ids=np.array(["c0", "c1"]))
    write_json(run / "sam/car/manifest.json", dict(entity="car", candidate_ids=["c0", "c1"],
                                                   data=reference(run / "sam/car/masks.npz")))
    bundle = dict(depth=np.ones((N, H, W), np.float32), frame_indices=np.arange(N),
                  original_to_model=np.repeat(np.eye(3)[None], N, 0))
    return run, bundle


def observations():
    rows = []
    for t in (0, 4, 8, 32):
        x = 10 + t
        pts = dict(front_hub_near=[x + 4, 37], rear_hub_near=[x + 34, 37],
                   roof_front_near=[x + 14, 22], roof_rear_near=[x + 36, 22])
        rows += [dict(entity_id="car", kind="landmark", part_id=p, visibility="visible", geometry_frame=t,
                      geometry_point=v) for p, v in pts.items()]
    rows.append(dict(entity_id="car", kind="contact", part_id="front_wheel_near", visibility="visible",
                     geometry_frame=8, geometry_point=[22, 39], related_surface="road"))
    rows.append(dict(entity_id="car", kind="support", part_id="road", visibility="visible", geometry_frame=8,
                     geometry_polygon=[[0, 35], [119, 35], [119, 59], [0, 59]]))
    rows.append(dict(entity_id="car", kind="extent", part_id="whole", visibility="visible", geometry_frame=12,
                     geometry_box_xyxy=[15, 15, 70, 45]))
    return dict(selections=[dict(entity_id="car", candidate_id="c1")], observations=rows)


class CompileTests(unittest.TestCase):
    def test_visibility_gap_rule_and_keys(self):
        masks = np.zeros((10, 8, 8), bool)
        masks[[0, 1, 3, 4, 8, 9], 2:6, 2:6] = True
        seen, shown = ch.visibility(masks)
        self.assertEqual(ch.spans(shown), [(0, 4), (8, 9)])
        keys = ch.key_frames(seen, shown, masks)
        self.assertTrue(all(seen[t] for t in keys))
        self.assertTrue(any(0 <= t <= 4 for t in keys) and any(8 <= t <= 9 for t in keys))

    def test_contact_surface_identity_is_preserved_per_part_and_frame(self):
        rows = [
            dict(kind="contact", part_id=part, visibility="visible", geometry_frame=frame,
                 related_surface=surface, geometry_point=[24.5, 18.5])
            for part, frame, surface in [
                ("leading_wheel", 1, "floor"),
                ("trailing_wheel", 2, "floor"),
                ("leading_wheel", 3, "ramp"),
                ("leading_wheel", 4, "unresolved_surface"),
                ("trailing_wheel", 5, None),
            ]
        ]
        phases = ch.relations_for("rider", "bicycle_rider", rows, {}, np.ones(9, bool),
                                  ["floor", "ramp"], 9, [], image_hw=(50, 100))
        actual = {(rel["subject_part"], rel["object"]): rel["evidence_frames"]
                  for phase in phases for rel in phase["relations"]}
        self.assertTrue(all(rel["contact_scope"] == "evidence_frames"
                            for phase in phases for rel in phase["relations"]))
        self.assertTrue(all(rel["source_contacts"] == [{"frame": rel["evidence_frames"][0], "uv": [.25, .38]}]
                            for phase in phases for rel in phase["relations"]))
        self.assertEqual(actual, {
            ("leading_wheel_volume", "floor"): [1],
            ("leading_wheel_volume", "ramp"): [3],
            ("trailing_wheel_volume", "floor"): [2],
        })

    def test_compile_produces_valid_documents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, bundle = synthetic_run(root)
            write_json(root / "annotations.json", observations())
            plan = plan_scene.normalize(plan_doc(), PROMPT, [0, 8, 16], N)
            write_json(root / "plan.json", plan)
            metadata = dict(case="case", seed=0, model="m", prompt=PROMPT, frames=N, fps=12.0)
            write_json(root / "recipe.json", plan_scene.build_recipe(plan, metadata))
            with patch.object(ch, "load_bundle", return_value=({"source_rgb": reference(run / "rgb.npy")}, bundle)):
                out, report = ch.compile_run(run, root / "annotations.json", root / "plan.json",
                                             root / "recipe.json", root / "compiled")
            self.assertEqual(set(report["written"]), {"spatial", "structure", "interaction", "candidate_selection"})
            spatial = json.loads((out / "spatial_hypotheses.json").read_text())
            car = spatial["entities"][0]
            self.assertEqual([i["frames"] for i in car["unseen_intervals"]], [[20, 26]])
            self.assertEqual([k["frame"] for k in car["rigid_pose"]["keys"]], [0, 4, 8, 32])
            # front hub left of rear hub on the near flank: near is +z.
            self.assertEqual(car["rigid_pose"]["keys"][0]["points"][0]["local"], [-.32, -.3, .48])
            twelve = next(k for k in car["keyframes"] if k["frame"] == 12)
            self.assertLess(twelve["box"][1], 20 / H)  # extent enlarges the mask box
            self.assertNotIn(28, [k["frame"] for k in car["keyframes"]])
            interaction = json.loads((out / "interaction_hypotheses.json").read_text())
            relations = [r for p in interaction["groups"][0]["phases"] for r in p["relations"]]
            observed = {r["subject_part"] for r in relations if r["basis"] == "observed"}
            self.assertEqual(observed, {"front_positive"})
            self.assertEqual(len(relations), 8)  # four wheels in each of two visible spans
            selection = json.loads((out / "candidate_selection.json").read_text())
            self.assertEqual(selection["selections"], {"car": "c1"})

    def test_split_tracks_are_merged_across_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, bundle = synthetic_run(root)
            other = np.zeros((1, N, H, W), np.uint8)
            other[0, 20:27, 20:40, 30:70] = 1  # the same car, found by another query
            (run / "sam/person").mkdir(parents=True)
            np.savez(run / "sam/person/masks.npz", masks=other, ids=np.array(["person:candidate_0"]))
            write_json(run / "sam/person/manifest.json", dict(entity="person", candidate_ids=["person:candidate_0"],
                                                              data=reference(run / "sam/person/masks.npz")))
            doc = observations()
            doc["selections"] = [dict(entity_id="car", candidate_id="c1",
                                      candidate_ids=["c1", "person:candidate_0"])]
            write_json(root / "annotations.json", doc)
            plan = plan_scene.normalize(plan_doc(), PROMPT, [0, 8, 16], N)
            write_json(root / "plan.json", plan)
            metadata = dict(case="case", seed=0, model="m", prompt=PROMPT, frames=N, fps=12.0)
            write_json(root / "recipe.json", plan_scene.build_recipe(plan, metadata))
            with patch.object(ch, "load_bundle", return_value=({"source_rgb": reference(run / "rgb.npy")}, bundle)):
                out, report = ch.compile_run(run, root / "annotations.json", root / "plan.json",
                                             root / "recipe.json", root / "compiled")
            spatial = json.loads((out / "spatial_hypotheses.json").read_text())
            self.assertEqual(spatial["entities"][0].get("unseen_intervals", []), [])
            chosen = json.loads((out / "candidate_selection.json").read_text())["selections"]["car"]
            self.assertEqual(chosen["candidate"], "car:merged")
            merged = json.loads(Path(chosen["manifest"]["path"]).read_text())
            self.assertEqual(merged["candidates"], ["c1", "person:candidate_0"])
            self.assertEqual(sum(merged["visibility"]), N - 1)


def packet(root, available=True, attempt=0):
    evidence = {}
    for name in ("review/after.jpg", "render/contact.jpg"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        import cv2
        cv2.imwrite(str(path), np.zeros((20, 30, 3), np.uint8))
    evidence["comparison"] = reference(root / "review/after.jpg")
    evidence["render/contact.jpg"] = reference(root / "render/contact.jpg")
    return dict(evidence=evidence, candidate_available=available, repair_attempt=attempt, max_repairs=1,
                guidance="g")


class ReviewTests(unittest.TestCase):
    def test_accept_without_video_is_downgraded(self):
        with tempfile.TemporaryDirectory() as folder:
            p = packet(Path(folder))
            review, notes = review_scene.decide(dict(decision="accept", analysis="ok", control_prompt="c"),
                                                p, ["comparison"])
            self.assertEqual(review["decision"], "skip")  # accept -> revise without revision -> skip
            self.assertTrue(notes)

    def test_accept_with_evidence_and_revise_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            p = packet(Path(folder))
            inspected = ["comparison", "render/comparison.mp4"]
            review, _ = review_scene.decide(dict(decision="accept", analysis="ok", control_prompt="c"), p, inspected)
            self.assertEqual(review["decision"], "accept")
            p["repair_attempt"] = 1
            review, _ = review_scene.decide(dict(decision="revise", analysis="x", revision="fix"), p, inspected)
            self.assertEqual(review["decision"], "skip")

    def test_parts_list_only_sent_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parts, inspected = review_scene.build_parts(packet(root), root)
            self.assertEqual(inspected, ["comparison", "render/contact.jpg"])
            self.assertEqual(sum(p["type"] == "image_url" for p in parts), 2)


class BindingTests(unittest.TestCase):
    def test_selection_resolves_multiple_candidates(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from runner import binding
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "out" / "case_n50"
            (run / "sam/car").mkdir(parents=True)
            write_json(run / "sam/car/manifest.json", dict(candidate_ids=["a", "b"], visible_frames=[3, 30], data={}))
            with self.assertRaises(ValueError):
                binding(run, "car")
            write_json(run.parent / "candidate_selection.json", dict(selections={"car": "b"}))
            self.assertEqual(binding(run, "car")["candidate"], "b")

    def test_merged_selection_binds_recorded_union(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from runner import binding
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "out" / "case_n50"
            (run / "geometry").mkdir(parents=True)
            write_json(run / "geometry/manifest.json", dict(id=1))
            (run / "sam/car").mkdir(parents=True)
            write_json(run / "sam/car/manifest.json", dict(candidate_ids=["a", "b"], visible_frames=[3, 30], data={}))
            merged = Path(folder) / "merged"
            merged.mkdir()
            np.savez(merged / "masks.npz", masks=np.ones((1, 12, 2, 2), bool), ids=np.array(["car:merged"]))
            write_json(merged / "manifest.json", dict(geometry_manifest=reference(run / "geometry/manifest.json"),
                                                     data=reference(merged / "masks.npz"), visibility=[True] * 12))
            chosen = dict(manifest=reference(merged / "manifest.json"), data=reference(merged / "masks.npz"),
                          candidate="car:merged")
            write_json(run.parent / "candidate_selection.json", dict(selections={"car": chosen}))
            self.assertEqual(binding(run, "car")["candidate"], "car:merged")
            (run / "geometry/manifest.json").write_text(json.dumps(dict(id=2)))
            with self.assertRaises(ValueError):
                binding(run, "car")


class PickFramesTests(unittest.TestCase):
    def test_views_span_both_ends_of_the_track(self):
        masks = np.zeros((N, 20, 30), bool)
        masks[:, 5:12, 8:20] = True
        rgb = np.random.default_rng(0).random((N, 20, 30, 3)).astype(np.float32)
        frames = [f for f, _ in annotate.pick_frames(rgb, masks, list(range(N)), 6)]
        self.assertEqual(len(frames), 6)
        self.assertLessEqual(frames[0], 4)
        self.assertGreaterEqual(frames[-1], N - 5)
        self.assertEqual(frames, sorted(frames))


if __name__ == "__main__":
    unittest.main()
