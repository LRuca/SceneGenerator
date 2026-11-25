"""Side-by-side evaluation of rendered proxy models (manual or automatic) with one rule set.

Every model is judged by the same VLM acceptance reviewer (review_scene.PROMPT and
evidence selection) as a final round: the packet context is normalised to
repair_attempt = max_repairs and no parent decision, so the reply is accept or skip.
Each model is reviewed `--repeats` times because the reviewer is stochastic. The
per-entity mask IoU comes from the model's own review/review.json (after.per_entity).
Nothing is written into the evaluated model folders; all output goes under --out.

Usage: eval_compare.py --out DIR --case NAME manual=PATH auto=PATH [--case ...]
"""
import argparse
import json
import time
from pathlib import Path

from scene_baseline.storage import inside, new_run, read_json, reference, write_json
from tools.scene_data.review_scene import PROMPT, build_parts, decide
from tools.scene_data.vlm_client import BASE_URL, MODEL, VLMRequestError, chat_json, usage

SCHEMA = "scene_data.eval_compare.v1"


def final_round(packet):
    """Same packet, judged as the last allowed round with no parent context."""
    packet = dict(packet)
    packet["max_repairs"] = int(packet.get("max_repairs") or 0)
    packet["repair_attempt"] = packet["max_repairs"]
    packet["parent_decision"] = None
    return packet


def mask_scores(model):
    path = model / "review" / "review.json"
    if not path.exists():
        return dict(per_entity={}, mean_iou=None, min_iou=None)
    after = read_json(path).get("after") or {}
    per = {k: round(float(v["iou"]), 4) for k, v in (after.get("per_entity") or {}).items()
           if isinstance(v, dict) and v.get("iou") is not None}
    values = list(per.values())
    return dict(per_entity=per, mean_iou=round(sum(values) / len(values), 4) if values else None,
                min_iou=round(min(values), 4) if values else None)


def review_once(model, folder, args):
    packet = final_round(read_json(model / "agent_review_packet.json"))
    folder.mkdir(parents=True, exist_ok=False)
    parts, inspected = build_parts(packet, folder)
    if not inspected:
        return dict(decision="skip", error="no visual evidence")
    start = time.perf_counter()
    try:
        # The client owns transport retries and JSON resubmissions.
        raw, doc = chat_json(PROMPT, parts, model=args.model, base_url=args.base_url, timeout=args.timeout)
    except (VLMRequestError, ValueError, KeyError, IndexError, TypeError) as exc:
        error = dict(decision="error", error=type(exc).__name__,
                     status_code=getattr(exc, "status_code", None))
        if isinstance(exc, VLMRequestError):
            error["error"] = str(exc)
        write_json(folder / "error.json", error)
        return error
    write_json(folder / "response.json", raw)
    review, notes = decide(doc, packet, inspected)
    write_json(folder / "review.json", review)
    return dict(decision=review["decision"], raw_decision=doc.get("decision"), downgrades=notes,
                analysis=review["analysis"][:600], usage=usage(raw), seconds=round(time.perf_counter() - start, 1))


def evaluate(model, folder, args):
    model = inside(model)
    reviews = []
    for i in range(args.repeats):
        review = review_once(model, folder / f"review_{i}", args)
        reviews.append(review)
        if review.get("status_code") in (400, 401, 403, 404, 413, 422):
            break

    valid = [r for r in reviews if r["decision"] != "error"]
    accepted = sum(r["decision"] == "accept" for r in valid)
    return dict(model=reference(model / "agent_review_packet.json"), mask=mask_scores(model), reviews=reviews,
                accept_rate=round(accepted / len(valid), 3) if valid else None,
                valid_reviews=len(valid), requested_reviews=args.repeats,
                tokens=sum(r.get("usage", {}).get("total_tokens", 0) for r in reviews))


def table(results):
    lines = ["| case | variant | VLM accept | mean IoU | min IoU | per-entity IoU |", "|---|---|---|---|---|---|"]
    for case, variants in results.items():
        for name, r in variants.items():
            per = ", ".join(f"{k} {v:.3f}" for k, v in r["mask"]["per_entity"].items())
            fmt = lambda v: "—" if v is None else f"{v:.3f}"
            lines.append(f"| {case} | {name} | {fmt(r['accept_rate'])} | {fmt(r['mask']['mean_iou'])} | "
                         f"{fmt(r['mask']['min_iou'])} | {per} |")
    return "\n".join(lines)


def parse_cases(tokens):
    cases, current = {}, None
    for token in tokens:
        if token.startswith("--case="):
            current = token.split("=", 1)[1]
            cases[current] = {}
        elif "=" in token and current:
            name, path = token.split("=", 1)
            cases[current][name] = Path(path)
        else:
            raise ValueError(f"Unexpected argument {token!r}")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--timeout", default=240, type=float)
    args, rest = parser.parse_known_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cases = parse_cases(rest)
    out = new_run(inside(args.out))
    write_json(out / "input.json", dict(schema=SCHEMA, cases={c: {k: str(v) for k, v in m.items()} for c, m in cases.items()},
                                        repeats=args.repeats, instruction=PROMPT, producer=reference(__file__)))
    results = {}
    for case, variants in cases.items():
        results[case] = {}
        for name, model in variants.items():
            results[case][name] = evaluate(model, out / case / name, args)
            print(json.dumps(dict(case=case, variant=name, accept_rate=results[case][name]["accept_rate"],
                                  mean_iou=results[case][name]["mask"]["mean_iou"])), flush=True)
    write_json(out / "eval.json", dict(schema=SCHEMA, results=results))
    (out / "eval.md").write_text(table(results) + "\n")
    print(table(results))


if __name__ == "__main__":
    main()
