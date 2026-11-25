"""VLM acceptance review of one rendered proxy candidate (agent_review_v1).

The reviewer receives the packet guidance, the source/proxy comparison sheets
and frames sampled from the rendered comparison video, and returns accept,
revise or skip. `inspected` lists exactly the evidence keys that were sent.
The decision is stored through agent_review.record, which enforces the policy.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from scene_baseline.storage import inside, new_run, read_json, reference, verify, write_json
from tools.scene_data.vlm_client import BASE_URL, MODEL, chat_json, image_part, parse_json, text_part, usage

try:
    from tools.scene_data.agent_review import record
except ImportError:  # flat-import snapshots
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from agent_review import record

REVIEWER = "VLM acceptance review via scene_data.review_scene"
STILLS = ("comparison", "render/contact.jpg", "spatial_preview", "source_preview", "structure_overlay_still")
VIDEO = "render/comparison.mp4"
VIDEO_FRAMES = 6
PROMPT = """You are the acceptance reviewer of a coarse single-view 3D proxy ("white model") that was
fitted to a source video to control later video generation. Follow the reviewer guidance in
the context exactly. The images are: the source/proxy comparison sheet, the rendered proxy
contact sheet, the spatial feedback preview, the source contact sheet, and frames sampled in
time order from the side-by-side source|proxy comparison video. Judge from the pictures, not
from any metric. Small deviations that do not change the event or the downstream control are
acceptable. A second substantive error after a repair means skip.

Return one JSON object:
{"decision": "accept"|"revise"|"skip",
 "analysis": "what matches and what does not, with frame references",
 "observations": ["short concrete findings"],
 "uncertainties": ["what cannot be judged from these images"],
 "revision": "only for revise: one general, evidence-based correction to the observations
              (which entity, which frames, what the source shows); null otherwise",
 "control_prompt": "the prompt the proxy clip actually supports, describing subject, motion,
                    camera and setting; required for accept",
 "source_prompt_assessment": "whether the original prompt is supported by the source"}"""


def video_frames(path, count):
    capture = cv2.VideoCapture(str(path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in np.unique(np.linspace(0, max(total - 1, 0), count).round().astype(int)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            frames.append((int(index), frame))
    capture.release()
    return frames, total


def encode(frame, width=1280):
    if frame.shape[1] > width:
        frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def build_parts(packet, folder, focus=(), *, diagnostic_views=False):
    evidence = packet["evidence"]
    context = dict(guidance=packet.get("guidance"), requested_source_prompt=packet.get("requested_source_prompt"),
                   proposed_control_prompt=packet.get("proposed_control_prompt"),
                   candidate_available=packet.get("candidate_available"), repair_attempt=packet.get("repair_attempt"),
                   max_repairs=packet.get("max_repairs"), parent_decision=packet.get("parent_decision"))
    parts, inspected = [text_part(context)], []
    for key in STILLS:
        if key not in evidence:
            continue
        frame = cv2.imread(str(verify(evidence[key])))
        if frame is None:
            continue
        data = encode(frame)
        (folder / f"{key.replace('/', '_')}.jpg").write_bytes(data)
        parts += [text_part(f"evidence: {key}"), image_part(data)]
        inspected.append(key)
    if VIDEO in evidence:
        frames, total = video_frames(verify(evidence[VIDEO]), VIDEO_FRAMES)
        for index, frame in frames:
            data = encode(frame)
            (folder / f"video_{index:04d}.jpg").write_bytes(data)
            parts += [text_part(f"evidence: {VIDEO} frame {index} of {total}"), image_part(data)]
        if focus:
            capture = cv2.VideoCapture(str(verify(evidence[VIDEO])))
            try:
                for index in focus:
                    if index >= total or any(index == t for t, _ in frames):
                        continue
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    if not ok:
                        continue
                    data = encode(frame)
                    (folder / f"event_{index:04d}.jpg").write_bytes(data)
                    parts += [text_part(f"source|proxy event frame {index} of {total}"), image_part(data)]
            finally:
                capture.release()
        if frames:
            inspected.append(VIDEO)
    if diagnostic_views:
        frames = [key for key in evidence if key.startswith('scene_views/frame_')]
        manifest = evidence.get('scene_views/manifest.json')
        preferred = read_json(verify(manifest)).get('review_frames', []) if manifest else []
        preferred += list(focus)
        selected = list(dict.fromkeys(
            [f'scene_views/frame_{t:04d}.jpg' for t in preferred if f'scene_views/frame_{t:04d}.jpg' in evidence]
            + frames))[:4]
        if selected:
            parts.append(text_part("Top and side panels are virtual diagnostics of the candidate. "
                                   "Ground source claims in the source-camera images."))
        for key in sorted(selected):
            parts += [text_part(key), image_part(verify(evidence[key]))]
            inspected.append(key)
    return parts, inspected


def decide(doc, packet, inspected):
    """Turn the VLM reply into a record() call that the policy accepts, downgrading if needed."""
    decision = doc.get("decision")
    notes = []
    text = lambda key: doc.get(key).strip() if isinstance(doc.get(key), str) else ""
    if decision not in ("accept", "revise", "skip"):
        notes.append(f"unknown decision {decision!r} recorded as skip")
        decision = "skip"
    if decision == "accept" and (not packet.get("candidate_available") or "comparison" not in inspected
                                 or not any(k.startswith("render/") and k.endswith(".mp4") for k in inspected)):
        notes.append("accept without a rendered candidate or its evidence; recorded as revise")
        decision = "revise"
    if decision == "accept" and not text("control_prompt"):
        notes.append("accept without a control prompt; recorded as skip")
        decision = "skip"
    if decision == "revise" and (not text("revision") or packet["repair_attempt"] >= packet["max_repairs"]):
        notes.append("revise without a revision or repair budget; recorded as skip")
        decision = "skip"
    analysis = text("analysis") or "The VLM returned no analysis."
    as_list = lambda key: [str(v) for v in doc.get(key, [])] if isinstance(doc.get(key), list) else []
    return dict(decision=decision, reviewer=REVIEWER, analysis=analysis, inspected=inspected,
                observations=as_list("observations"), uncertainties=as_list("uncertainties") + notes,
                revision=text("revision") or None, control_prompt=text("control_prompt") or None,
                source_prompt_assessment=text("source_prompt_assessment") or "not_recorded"), notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Model output folder with agent_review_packet.json")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--timeout", default=240, type=float)
    parser.add_argument("--event-checks", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    out = inside(args.out)
    packet = read_json(out / "agent_review_packet.json")
    folder = new_run(out / "vlm_review")
    focus = []
    system = PROMPT
    checks = None
    if args.event_checks:
        from tools.scene_data.tool_dispatch import STAGES
        checks = read_json(args.event_checks)
        if checks["scene"] != packet["evidence"].get("scene"):
            raise ValueError("Local review checks must bind the reviewed scene")
        axis_frames = [row["frame"] for row in checks["axes"] if row["status"] == "inspect"]
        axes_and_orders = [*axis_frames, *(row["frame"] for row in checks["inspect"])]
        focus = list(dict.fromkeys(axes_and_orders))[:8]
        system += ("\nFor revise also return JSON failure: "
                   '{"stage":"landmarks","entity":"listed_entity_id","frames":[3,4],"evidence":"what fails"}. '
                   "The stage is one of " + ", ".join(STAGES) + ". Choose entity only from this list: "
                   + ", ".join(checks["entities"]) + ". Frames is an array of integers, use zero-based "
                   "frame numbers from the supplied comparison. Use null for an uncertain stage.")
    parts, inspected = build_parts(packet, folder, focus, diagnostic_views=True)
    if not inspected:
        raise ValueError("No visual evidence to review")
    write_json(folder / "input.json", dict(schema="scene_data.review_input.v1",
                                           packet=reference(out / "agent_review_packet.json"),
                                           inspected=inspected, instruction=system, requested_model=args.model,
                                           event_checks=reference(args.event_checks) if checks is not None else None,
                                           producer=reference(__file__)))
    prepared = time.perf_counter()
    raw, doc = chat_json(system, parts, model=args.model, base_url=args.base_url, timeout=args.timeout)
    received = time.perf_counter()
    write_json(folder / "response.json", raw)
    review, notes = decide(doc, packet, inspected)
    if checks is not None and review["decision"] == "revise":
        from tools.scene_data.tool_dispatch import normalize_failure
        review["failure"] = normalize_failure(doc.get("failure"), checks["frames"], set(checks["entities"]))
    route = packet['evidence'].get('route_acceptance')
    if route and review['decision'] == 'accept':
        failures = read_json(verify(route))['required_failures']
        if failures:
            enough = packet['repair_attempt'] < packet['max_repairs']
            first = failures[0]
            evidence = f"Verified route event failed at frame {first['frame']}: {first['reason']}."
            review['decision'] = 'revise' if enough else 'skip'
            if enough:
                review['revision'] = evidence
                review['failure'] = dict(stage=first.get('stage','interaction'), entity=first['entity'],
                                         frames=first['frames'], evidence=evidence)
            notes.append(evidence)
    coverage = packet['evidence'].get('action_coverage')
    if coverage and review['decision'] == 'accept':
        checked = read_json(verify(coverage))
        failed = next((a for a in checked['actions'] if a['id'] in checked['required_failures']),None)
        if failed:
            enough = packet['repair_attempt'] < packet['max_repairs']
            missing = [k for k,v in failed['coverage'].items() if v['status']!='verified']
            evidence = f"Source action {failed['id']} has unverified geometry: {', '.join(missing)}."
            review['decision'] = 'revise' if enough else 'skip'
            if enough:
                review['revision'] = evidence
                review['failure'] = dict(stage='interaction',entity=failed['subject'],
                                         frames=failed['frames'],evidence=evidence)
            notes.append(evidence)
    recorded = record(out, review)
    write_json(folder / "review.json", dict(schema="scene_data.vlm_review.v1", decision=recorded["decision"],
                                            downgrades=notes, model=raw.get("model"), usage=usage(raw),
                                            timing_s=dict(prepare=prepared - start, completion=received - prepared)))
    print(json.dumps(dict(decision=recorded["decision"], downgrades=notes)))


if __name__ == "__main__":
    main()
