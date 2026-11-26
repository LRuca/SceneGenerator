"""Run one source clip through the whole VLM-driven proxy pipeline without a human.

plan (VLM 1) -> observe (VGGT + SAM3) -> annotate (VLM 2) -> recipe -> model source
-> compile hypotheses -> model fit + render -> review (VLM 3) -> [one revision] -> package.

Every stage writes a new immutable folder under --out. The VLM key is read from
OPENAI_API_KEY and is removed from the environment of the geometry/model stages.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scene_baseline.storage import inside, new_run, read_json, reference, verify, write_json
from tools.scene_data.plan_scene import build_recipe

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ("OPENAI_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")


class Blocked(Exception):
    pass


class Auto:
    def __init__(self, out):
        self.out, self.stages, self.vlm = out, [], []
        self.logs = out / "logs"
        self.logs.mkdir()

    def run(self, name, command, vlm=False):
        env = dict(os.environ)
        if not vlm:
            for key in PRIVATE:
                env.pop(key, None)
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        start = time.perf_counter()
        print("AUTO", name, flush=True)
        with (self.logs / f"{name}.log").open("x") as log:
            done = subprocess.run([str(c) for c in command], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.stages.append(dict(stage=name, seconds=round(time.perf_counter() - start, 2), returncode=done.returncode))
        if done.returncode:
            raise RuntimeError(f"Stage {name} failed; see {self.logs / (name + '.log')}")

    def module(self, name, module, *args):
        self.run(name, [sys.executable, "-m", f"tools.scene_data.{module}", *args], vlm=True)

    def pipeline(self, name, *args):
        self.run(name, [sys.executable, ROOT / "tools/scene_data/run_pipeline.py", *args])

    def count(self, stage, path):
        doc = read_json(path)
        value = doc.get("usage") or {}
        self.vlm.append(dict(stage=stage, **{k: int(value.get(k) or 0)
                                             for k in ("prompt_tokens", "completion_tokens", "total_tokens")}))
        return doc


def recipe_for(plan, metadata, annotations, observe_run):
    """Model only the entities with a confirmed candidate; appearance only where package reads masks[0]."""
    selected = {row["entity_id"]: row["candidate_id"] for row in annotations["selections"] if row.get("candidate_id")}
    primary = [e["id"] for e in plan["entities"] if e["role"] == "primary"]
    if not selected or any(e not in selected for e in primary):
        raise Blocked("blocked_no_candidate: " + ", ".join(e for e in primary if e not in selected) or "no entity")
    first = [e for e, c in selected.items()
             if read_json(observe_run / "sam" / e / "manifest.json")["candidate_ids"][:1] == [c]]
    representation = {e["id"]: "box" for e in plan["entities"]
                      if e["category"] == "person" and e["id"] in selected
                      and cut_off(observe_run, e["id"], selected[e["id"]])}
    return build_recipe(plan, metadata, keep=set(selected), appearance=first,
                        representation=representation), selected


CUT_OFF = .5  # share of visible frames whose silhouette crosses the top or bottom image edge


def cut_off(observe_run, entity, candidate):
    """A person whose head or feet leave the frame in most views has no body column to
    hinge; model it as a box (as the hand-built close passers-by were)."""
    sam = read_json(observe_run / "sam" / entity / "manifest.json")
    with np.load(verify(sam["data"]), allow_pickle=False) as archive:
        ids = archive["ids"].tolist()
        if candidate not in ids:
            return False
        masks = archive["masks"][ids.index(candidate)]
    masks = masks > (.5 if masks.dtype.kind == "f" else 0)
    shown = masks.reshape(len(masks), -1).sum(1) >= 64
    if not shown.any():
        return False
    edge = masks[:, :2].any(axis=(1, 2)) | masks[:, -2:].any(axis=(1, 2))
    return bool((edge & shown).sum() > CUT_OFF * shown.sum())


def compare_member_actions(baseline, candidate):
    """Keep previously verified actions and require a newly verified action."""
    def required(document):
        return {a["id"]: a["status"] for a in document.get("actions", ()) if a["required"]}

    before, after = required(baseline), required(candidate)
    lost = sorted(a for a, status in before.items() if status == "verified" and after.get(a) != "verified")
    gained = sorted(a for a, status in after.items() if status == "verified" and before.get(a) != "verified")
    adopted = bool(before.keys() == after.keys() and gained and not lost)
    return dict(adopted=adopted, lost=lost, gained=gained, baseline=before, candidate=after)


def try_interaction_inventory(auto, r, model, run, recipe, compiled, paths, structure, parent):
    baseline = model / "action_coverage.json"
    if not baseline.is_file() or not read_json(baseline).get("required_failures"):
        return model, None
    stage = f"member_interaction_candidate_r{r}"
    inspection = auto.out / stage
    report_path = auto.out / f"{stage}_selection.json"
    candidate = auto.out / f"model_r{r}_interaction_inventory"
    try:
        auto.module(stage, "inspect_members", "--source-run", run, "--compiled", compiled,
                    "--out", inspection, "--previous", structure)
        report = auto.count(stage, inspection / "report.json")
        if report["status"] != "supplemented":
            return model, dict(status=report["status"], inspection=reference(inspection / "report.json"))
        common = ["--recipe", recipe, "--out", candidate, "--reuse-source", run, "--reuse-observations"]
        if parent:
            common += ["--revision-parent", parent]
        auto.pipeline(f"{stage}_source", *common, "--until", "source")
        arguments = dict(paths, structure=inspection / "structure_hypotheses.json")
        if "interaction" in arguments:
            document = read_json(arguments["interaction"])
            document["recipe"] = reference(candidate / "recipe.json")
            arguments["interaction"] = inspection / "candidate_interactions.json"
            write_json(arguments["interaction"], document)
        flags = [item for kind, path in arguments.items() for item in (f"--{kind}-hypotheses", path)]
        auto.pipeline(f"{stage}_fit", *common, "--resume",
                      "--candidate-selection", compiled / "candidate_selection.json", *flags)
        coverage = candidate / "action_coverage.json"
        comparison = compare_member_actions(read_json(baseline), read_json(coverage) if coverage.is_file() else {})
        result = dict(status="adopted" if comparison["adopted"] else "retained_baseline",
                      inspection=reference(inspection / "report.json"), baseline_model=str(model),
                      candidate_model=str(candidate), **comparison)
    except RuntimeError as exc:
        result = dict(status="candidate_stage_failed", reason=str(exc), baseline_model=str(model))
    write_json(report_path, result)
    return (candidate if result["status"] == "adopted" else model), result


def try_route_markup(auto, r, model):
    if not (model/'geometry_review_context.json').is_file():
        return model, None
    stage = f"route_markup_r{r}"
    candidate = auto.out / f"model_r{r}_route_markup"
    command = [sys.executable, "-m", "tools.scene_data.route_markup"]
    feedback = None
    passes = []
    try:
        for suffix in ("", "_feedback"):
            step = stage + suffix
            request = auto.out / step
            trial = auto.out / f"{step}_fit"
            args = ["--feedback", feedback] if feedback else []
            auto.module(step, "route_markup", "query", "--model", model, "--out", request, *args)
            report = auto.count(step, request/"report.json")
            if report["status"] != "proposed":
                passes.append(dict(status=report["status"], report=reference(request/"report.json"),
                                   **({"structure_gaps": report["structure_gaps"]}
                                      if report.get("structure_gaps") else {})))
                break
            auto.run(f"{step}_fit", [*command, "solve", "--model", model, "--input",
                                     verify(report["marks"]), "--out", trial])
            feedback = trial/"report.json"
            selected = read_json(feedback)
            passes.append(dict(status=selected["status"], report=reference(feedback)))
            if selected["status"] == "adopted":
                auto.run(f"{step}_render", [*command, "publish", "--model", model, "--input",
                                            feedback, "--out", candidate])
                return candidate, dict(status="adopted", attempts=passes)
            if selected.get("mode") == "continuous_route":
                if selected["status"] != "semantic_conflict":
                    break
            elif not selected["trials"] and not selected["rejected_marks"]:
                break
        return model, dict(status=passes[-1]["status"], attempts=passes)
    except RuntimeError as exc:
        return model, dict(status="candidate_stage_failed", attempts=passes, reason=str(exc))


def attempt(auto, r, plan_dir, observe_run, plan, metadata, feedback=None, parent=None, reuse_annotations=None):
    out = auto.out
    structure_focus = out / f"route_markup_r{r-1}" / "report.json" if r else None
    if not (structure_focus and structure_focus.is_file() and read_json(structure_focus).get("structure_gaps")):
        structure_focus = None
    annotations_path = reuse_annotations or out / f"annotate_r{r}" / "annotations.json"
    if reuse_annotations is None:
        args = ["--source-run", observe_run, "--out", annotations_path.parent, "--plan", plan_dir / "plan.json", "--live"]
        if feedback:
            args += ["--feedback", feedback]
        auto.module(f"annotate_r{r}", "annotate", *args)
        annotations = auto.count(f"annotate_r{r}", annotations_path)
    else:
        annotations = read_json(annotations_path)
    dispatch_dir = out / f"dispatch_r{r}"
    parent_option = ["--parent", parent] if parent else []
    if structure_focus:
        parent_option += ["--structure-focus", structure_focus]
    auto.module(f"dispatch_r{r}", "tool_dispatch", "--source-run", observe_run, "--plan", plan_dir / "plan.json",
                "--annotations", annotations_path, "--out", dispatch_dir, *parent_option)
    dispatch_path = dispatch_dir / "dispatch.json"
    auto.count(f"dispatch_r{r}", dispatch_path)
    recipe, selected = recipe_for(plan, metadata, annotations, observe_run)
    recipe_dir = new_run(out / f"recipe_r{r}")
    write_json(recipe_dir / "recipe.json", recipe)
    model = out / f"model_r{r}"
    common = ["--recipe", recipe_dir / "recipe.json", "--out", model, "--reuse-source", observe_run,
              "--reuse-observations"] + (["--revision-parent", parent] if parent else [])
    auto.pipeline(f"model_r{r}_source", *common, "--until", "source")
    run = model / f"{recipe['id']}_n50"
    compiled = out / f"compile_r{r}"
    inherit = ["--inherit", out / f"annotate_r{r - 1}" / "annotations.json"] if r else []
    auto.module(f"compile_r{r}", "compile_hypotheses", "--source-run", run, "--annotations",
                annotations_path, "--plan", plan_dir / "plan.json", "--dispatch", dispatch_path,
                "--recipe", model / "recipe.json", "--out", compiled, *inherit)
    report = read_json(compiled / "report.json")
    refill = None
    if report.get("refill"):
        # One more VLM pass into the longest stretch without pose keys, then compile again.
        refill = report["refill"]
        auto.module(f"annotate_r{r}_refill", "annotate", "--source-run", observe_run, "--out",
                    out / f"annotate_r{r}_refill", "--plan", plan_dir / "plan.json", "--live",
                    "--refill", compiled / "report.json", "--previous", annotations_path)
        annotations_path = out / f"annotate_r{r}_refill" / "annotations.json"
        auto.count(f"annotate_r{r}_refill", annotations_path)
        compiled = out / f"compile_r{r}_refill"
        auto.module(f"compile_r{r}_refill", "compile_hypotheses", "--source-run", run, "--annotations",
                    annotations_path, "--plan", plan_dir / "plan.json", "--dispatch", dispatch_path,
                    "--recipe", model / "recipe.json", "--out", compiled, *inherit)
        report = read_json(compiled / "report.json")
    from tools.scene_data.inspect_terrain import contact_points, missing_contact_views, missing_supports
    support_inspection = None
    support_extension = None
    for extend in (False, True):
        if extend:
            if "structure" not in report["written"]:
                continue
            layout = read_json(compiled / report["written"]["structure"])["layout"]
            contacts = contact_points(read_json(annotations_path))
            geometry_frames = read_json(run / "geometry/manifest.json")["frames"]
            if not missing_contact_views(layout, contacts, geometry_frames):
                continue
        elif not missing_supports(plan, report["layout"]):
            continue
        stage = f"support_extension_r{r}" if extend else f"support_inspection_r{r}"
        inspection = out / stage
        auto.module(stage, "inspect_terrain", "--source-run", run,
                    "--compiled", compiled, "--out", inspection, "--plan", plan_dir / "plan.json",
                    "--annotations", annotations_path, *(["--extend-support"] if extend else []))
        status = auto.count(stage, inspection / "report.json")["status"]
        if extend:
            support_extension = status
        else:
            support_inspection = status
        if status == "supplemented":
            annotations_path = inspection / "annotations.json"
            suffix = "support_extension" if extend else "support_refill"
            compiled = out / f"compile_r{r}_{suffix}"
            auto.module(f"compile_r{r}_{suffix}", "compile_hypotheses", "--source-run", run,
                        "--annotations", annotations_path, "--plan", plan_dir / "plan.json",
                        "--dispatch", dispatch_path, "--recipe", model / "recipe.json", "--out", compiled, *inherit)
            report = read_json(compiled / "report.json")
    from tools.scene_data.action_constraints import refill_needed
    if refill_needed(report.get("action_coverage", [])):
        dispatch_dir = out / f"dispatch_r{r}_action_refill"
        auto.module(f"dispatch_r{r}_action_refill", "tool_dispatch", "--source-run", observe_run,
                    "--plan", plan_dir / "plan.json", "--annotations", annotations_path, "--out", dispatch_dir,
                    "--action-refill", compiled / "report.json", "--previous-dispatch", dispatch_path, *parent_option)
        dispatch_path = dispatch_dir / "dispatch.json"
        auto.count(f"dispatch_r{r}_action_refill", dispatch_path)
        compiled = out / f"compile_r{r}_action_refill"
        auto.module(f"compile_r{r}_action_refill", "compile_hypotheses", "--source-run", run,
                    "--annotations", annotations_path, "--plan", plan_dir / "plan.json", "--dispatch", dispatch_path,
                    "--recipe", model / "recipe.json", "--out", compiled, *inherit)
        report = read_json(compiled / "report.json")
    if all(kind in report["written"] for kind in ("spatial", "interaction")):
        from tools.scene_data.spline_refill import targets
        spatial = read_json(compiled / report["written"]["spatial"])
        interactions = read_json(compiled / report["written"]["interaction"])
        targeted = targets(spatial, interactions)
        if targeted:
            request = out / f"spline_refill_r{r}.json"
            write_json(request, dict(geometry=spatial["geometry"], targets=targeted))
            dispatch_dir = out / f"dispatch_r{r}_spline_refill"
            auto.module(f"dispatch_r{r}_spline_refill", "tool_dispatch", "--source-run", observe_run,
                        "--plan", plan_dir / "plan.json", "--annotations", annotations_path,
                        "--out", dispatch_dir, "--spline-refill", request, "--previous-dispatch", dispatch_path,
                        *parent_option)
            dispatch_path = dispatch_dir / "dispatch.json"
            auto.count(f"dispatch_r{r}_spline_refill", dispatch_path)
            compiled = out / f"compile_r{r}_spline_refill"
            auto.module(f"compile_r{r}_spline_refill", "compile_hypotheses", "--source-run", run,
                        "--annotations", annotations_path, "--plan", plan_dir / "plan.json",
                        "--dispatch", dispatch_path, "--recipe", model / "recipe.json", "--out", compiled, *inherit)
            report = read_json(compiled / "report.json")
    structure = None
    member_inspection = None
    additional_inventory = False
    prior_structure_gap = None
    if parent:
        prior_decision = read_json(parent / "agent_decision.json")
        failure = prior_decision.get("failure") or {}
        if failure.get("stage") == "structure":
            prior_structure_gap = failure
        if structure_focus:
            prior_structure_gap = True
    if "structure" in report["written"] and (prior_structure_gap or any(
            shape.get("depth_anchor", {}).get("mode") == "scale_only"
            for shape in read_json(compiled / report["written"]["structure"])["shapes"])):
        inspection = out / f"member_inspection_r{r}"
        auto.module(f"member_inspection_r{r}", "inspect_members", "--source-run", run,
                    "--compiled", compiled, "--out", inspection,
                    *(["--focus", structure_focus] if structure_focus else []))
        member_report = auto.count(f"member_inspection_r{r}", inspection / "report.json")
        member_inspection = member_report["status"]
        additional_inventory = any(member_report.get("additional_inventory_views", {}).values())
        if member_inspection == "supplemented":
            structure = inspection / "structure_hypotheses.json"
    terrain_inspection = None
    if "structure" in report["written"]:
        baseline = structure or compiled / report["written"]["structure"]
        layout = read_json(baseline)["layout"]
        if any(item.get("surface_model") in ("terrain", "auto_ground") and not item.get("detail_regions")
               for item in layout):
            inspection = out / f"terrain_inspection_r{r}"
            auto.module(f"terrain_inspection_r{r}", "inspect_terrain", "--source-run", run,
                        "--compiled", compiled, "--structure", baseline, "--out", inspection)
            terrain_inspection = auto.count(f"terrain_inspection_r{r}", inspection / "report.json")["status"]
            if terrain_inspection == "supplemented":
                structure = inspection / "structure_hypotheses.json"
    paths = {kind: structure if kind == "structure" and structure else compiled / report["written"][kind]
             for kind in ("spatial", "structure", "interaction") if kind in report["written"]}
    flags = [item for kind, path in paths.items() for item in (f"--{kind}-hypotheses", path)]
    auto.pipeline(f"model_r{r}_fit", *common, "--resume", "--candidate-selection",
                  compiled / "candidate_selection.json", *flags)
    member_candidate = None
    if additional_inventory:
        model, member_candidate = try_interaction_inventory(
            auto, r, model, run, recipe_dir / "recipe.json", compiled, paths, paths["structure"], parent)
    model, route_markup = try_route_markup(auto, r, model)
    result = read_json(model / "result.json")
    checks = out / f"event_checks_r{r}.json"
    auto.run(f"event_checks_r{r}", [sys.executable, "-m", "tools.scene_data.check_dispatched_events",
                                    "--model", model, "--compiled", compiled, "--plan", plan_dir / "plan.json",
                                    "--out", checks])
    auto.module(f"review_r{r}", "review_scene", "--out", model, "--event-checks", checks)
    review = auto.count(f"review_r{r}", model / "vlm_review" / "review.json")
    decision = read_json(model / "agent_decision.json")
    failure = decision.get("failure")
    revision = decision.get("revision")
    gaps = [item for attempt in (route_markup or {}).get("attempts", ())
            for item in attempt.get("structure_gaps", ())]
    if review["decision"] == "revise" and gaps:
        problem = max(gaps, key=lambda row: len(row["frames"]))
        detail = (f"Static member {problem['entity']}/{problem['part']} misses the source occlusion region "
                  f"at frames {problem['frames']}. Recheck member identity, its visible endpoints, and its projection.")
        failure = dict(stage="structure", entity=problem["entity"], frames=problem["frames"], evidence=detail)
        revision = detail + ("\n" + revision if revision else "")
    return dict(round=r, model=str(model), status=result.get("status"), decision=review["decision"],
                downgrades=review["downgrades"], selected=selected, compiled=report["written"],
                rigid_keys={e: v.get("rigid_keys") for e, v in report["entities"].items()},
                sparse_keys={e: v.get("sparse_keys") for e, v in report["entities"].items() if v.get("sparse_keys")},
                complete_frames={e: len(v["complete_frames"]) for e, v in report["entities"].items()
                                 if "complete_frames" in v},
                refill=refill, member_inspection=member_inspection, member_candidate=member_candidate,
                route_markup=route_markup,
                support_inspection=support_inspection,
                support_extension=support_extension, terrain_inspection=terrain_inspection, compile=str(compiled),
                skipped=report["skipped"], revision=revision, failure=failure,
                annotations=str(annotations_path), dispatch=reference(dispatch_path), event_checks=reference(checks),
                control_prompt=decision.get("control_prompt"), analysis=decision.get("analysis"))


def package_command(model):
    policy = read_json(model / "review_policy.json")
    snapshot = model / "code_snapshot"
    command = [sys.executable, snapshot / "tools/scene_data/runner.py", "--recipe", model / "recipe.json",
               "--out", model, "--stage", "package", "--review-policy", policy["policy"]]
    if policy["revision_parent"]:
        command.extend(["--revision-parent", policy["revision_parent"]])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path, help="Existing source run with run.json/rgb.npy/rgb.mp4")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--no-package", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    source = inside(args.source_run)
    out = new_run(args.out)
    auto = Auto(out)
    metadata = read_json(source / "run.json")
    rounds, status, error = [], None, None
    try:
        plan_dir = out / "plan"
        auto.module("plan", "plan_scene", "--source-run", source, "--out", plan_dir, "--views", args.views)
        plan = auto.count("plan", plan_dir / "plan.json")
        observe = out / "observe"
        auto.pipeline("observe", "--recipe", plan_dir / "recipe.json", "--out", observe, "--reuse-source", source,
                      "--until", "masks")
        observe_run = observe / f"{metadata['case']}_n50"
        from tools.scene_data.recover_observations import observation_targets

        targets = observation_targets(plan, observe_run)
        if targets:
            recovered = out / "observation_recovery"
            auto.module("observation_recovery", "recover_observations", "--plan", plan_dir / "plan.json",
                        "--source-run", observe_run, "--out", recovered)
            auto.count("observation_recovery", recovered / "decision.json")
            if (recovered / "plan.json").is_file():
                plan_dir = recovered
                plan = read_json(recovered / "plan.json")
                write_json(recovered / "recipe.json", build_recipe(plan, metadata))
                observed = out / "observe_recovery"
                auto.pipeline("observe_recovery", "--recipe", recovered / "recipe.json",
                              "--out", observed, "--reuse-source", observe_run, "--reuse-geometry", "--until", "masks")
                observe_run = observed / f"{metadata['case']}_n50"
        rounds.append(attempt(auto, 0, plan_dir, observe_run, plan, metadata))
        if rounds[-1]["decision"] == "revise":
            reviewed_model = Path(rounds[-1]["model"])
            note = new_run(out / "feedback_r1") / "feedback.txt"
            note.write_text(rounds[-1]["revision"] + "\n")
            failure = rounds[-1].get("failure") or {}
            stage = failure.get("stage")
            reuse_annotations = (Path(rounds[-1]["annotations"])
                                 if stage in ("representation", "structure", "interaction") else None)
            if stage in ("observation", "visibility") and failure["entity"] in {e["id"] for e in plan["entities"]}:
                recovered = out / "observation_repair"
                auto.module("observation_repair", "recover_observations", "--plan", plan_dir / "plan.json",
                            "--source-run", observe_run, "--out", recovered,
                            "--review", reviewed_model / "agent_decision.json")
                if (recovered / "decision.json").is_file():
                    auto.count("observation_repair", recovered / "decision.json")
                if (recovered / "plan.json").is_file():
                    plan_dir = recovered
                    plan = read_json(recovered / "plan.json")
                    write_json(recovered / "recipe.json", build_recipe(plan, metadata))
                    observed = out / "observe_repair"
                    auto.pipeline("observe_repair", "--recipe", recovered / "recipe.json",
                                  "--out", observed, "--reuse-source", observe_run, "--reuse-geometry",
                                  "--until", "masks")
                    observe_run = observed / f"{metadata['case']}_n50"
            rounds.append(attempt(auto, 1, plan_dir, observe_run, plan, metadata, feedback=note,
                                  parent=reviewed_model, reuse_annotations=reuse_annotations))
        status = rounds[-1]["decision"]
        if status == "revise":
            status = "skip"
        if status == "accept" and not args.no_package:
            model = Path(rounds[-1]["model"])
            snapshot = model / "code_snapshot"
            sys.path.insert(0, str(ROOT / "tools/scene_data"))
            from code_snapshot import snapshot_environment
            env = {k: v for k, v in snapshot_environment(snapshot).items() if k not in PRIVATE}
            begin = time.perf_counter()
            with (auto.logs / "package.log").open("x") as log:
                done = subprocess.run(package_command(model), cwd=snapshot, env=env, stdout=log,
                                      stderr=subprocess.STDOUT)
            auto.stages.append(dict(stage="package", seconds=round(time.perf_counter() - begin, 2),
                                    returncode=done.returncode))
            status = "accepted_packaged" if done.returncode == 0 else "accepted_package_failed"
    except Blocked as exc:
        status, error = "blocked_no_candidate", str(exc)
    except Exception as exc:  # recorded, then re-raised after the report
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    tokens = {k: sum(c[k] for c in auto.vlm) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    write_json(out / "auto_report.json", dict(
        schema="scene_data.auto_report.v1", source=reference(source / "run.json"), status=status, error=error,
        rounds=rounds, first_pass_accept=bool(rounds) and rounds[0]["decision"] == "accept",
        stages=auto.stages, vlm_calls=len(auto.vlm), vlm=auto.vlm, tokens=tokens,
        wall_s=round(time.perf_counter() - start, 2),
        stage_seconds=float(np.sum([s["seconds"] for s in auto.stages])),
        human_interventions=0, code=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                                   text=True).stdout.strip(), producer=reference(__file__)))
    print(json.dumps(dict(status=status, error=error, report=str(out / "auto_report.json"))))
    if status == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
