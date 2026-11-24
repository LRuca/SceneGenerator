# Scene data pipeline

The default entry point now uses [agent review](AGENT_REVIEW_zh.md): one bounded
coarse proposal, source/proxy visual and temporal evidence, and an agent's
accept/revise/skip decision. Numeric diagnostics do not veto candidates or
packaging. At most one same-source repair is allowed by default. Historical
metric gates remain available only through `--review-policy metric_legacy`.
The review packet/recorder is an agent handoff; `run_auto` (below) wires it to a Venus VLM end to end.

This directory records the generic pipeline, recipes, acceptance contracts and
reproducible tests. Runtime outputs, media, checkpoints, caches and credentials
are excluded from Git. The execution repository on wkx-8 is SceneGenerator,
branch `codex/general-scene-data` in its own isolated worktree.

Non-human objects use boxes or articulated box assemblies. Human proxies use a
sphere head and boxes with knee/waist joints. Fine anatomy and movement belong
to the downstream text/appearance conditions. Hidden geometry is an explicit
prior, not measured truth.

Semantic colors are chosen jointly per scene to separate primary actors and key
props. Support/background surfaces are neutral; agents may explicitly declare
`semantic_style.hue` in [0,1). Automatic colors are stable for the same roster,
independent of input order, motion or material. Materials retain broad surface
cues. This render policy is not a visual acceptance gate. See the fresh-source
human/cat experiments and controlled color comparison in [075](reviews/batch_075/README_zh.md).

`make_recipes.py --out NEW_DIRECTORY` builds the supported human/container/table
shot family from one explicit posture declaration. Source text, control text and
the human proxy must agree. Importing it never writes recipes; existing output
directories are rejected. Historical recipes keep their original evidence.

Acceptance separates source prompt fidelity, scene geometry/state continuity,
proxy visibility and downstream spatial/appearance control. A provider success
is not data acceptance. Sparse/missing segmentation is unknown, not absence.

The v6 frozen heldout ran from fresh observations through proxy/render with no
per-case parameter adjustment. Its Seedance result preserved opening/hold but
changed head/lid occlusion, so strict spatial acceptance failed. This failure is
retained as a negative regression for downstream quality contracts.

The historical constrained-calibration comparison is recorded in
[068](reviews/source_constraints_068/README_zh.md). Explicit per-frame
source-positive visibility constraints restore that audit on all three frozen
inputs, but red-toolbox whole-entity ownership and briefcase terminal hold still
fail. The numeric optimizer remains experimental; default orchestration now
uses the agent review path. Those fixed-case metric failures remain
diagnostic evidence; they are not automatic rejection decisions in the new flow.
The numeric constraint expansion drafted after068 was withdrawn from execution.
No new training sample is accepted.

### Automatic image annotations

After the masks stage, run `runner.py --stage annotate` with the same recipe
and output directory. The stage sends images directly to Venus with
`gpt-6.2-astra` using `OPENAI_API_KEY`. The geometry environment needs
the OpenAI Python SDK, plus network access to the Venus endpoint.

For an existing source run, use `python -m tools.scene_data.annotate
--source-run RUN --out NEW_DIRECTORY --live` from the repository root, with
`SCENEGEN_ROOT` set to the workspace root. Omit `--live` to inspect the
sampled crops and full frames before a request. `--entity` can select one
or several SAM query IDs, and `--max-frames` controls the per-candidate
view budget.

The stage saves the input images and transforms, raw completion, normalized
observations and a review sheet. A landmark's search box and estimated point,
a contact point and a support polygon retain their original source and
geometry coordinates. These are VLM annotations for later geometric review.

### Fully automatic VLM chain (`run_auto`)

`python -m tools.scene_data.run_auto --source-run SOURCE_RUN --out NEW_DIR`
runs one source clip end to end with no hand-written recipe, frame IDs or
pixel coordinates. Each VLM call goes to Venus (`gpt-6.2-astra`) through
`vlm_client.py`.

1. `plan_scene` (VLM①) reads sampled source frames and returns entities
   (id, category vehicle/bicycle_rider/person/generic, a short SAM query, a
   query frame), support surfaces and a control prompt. It also adds generic
   `fallback_queries`, which are used only when the main query finds no SAM
   candidate.
2. `observe` runs the runner `source`/`geometry`/`masks` stages (VGGT +
   SAM3) through `run_pipeline --until masks`.
3. `annotate` (VLM②) picks the SAM candidate(s) of each entity. It may
   return a list when SAM split one object into several tracks. It then
   marks landmarks, contacts and support polygons on crops and full frames.
   View centres span both ends of each track. The first and last frames are
   always included as full-frame overviews for support polygons.
4. `compile_hypotheses` turns the annotations into spatial, structure,
   interaction and candidate-selection hypotheses. These cover visibility
   spans, rigid-pose keys from `proxy_templates`, support layout and
   `supported_by` phases. Merged candidates are written as a union mask under
   `compile_rN/merged/<entity>/` and bound by sha.
5. `run_pipeline --resume` fits the model.
6. `review_scene` (VLM③) compares source and proxy stills and the comparison
   video. It returns accept, revise or skip. A revise sends its feedback back
   to VLM② for round 1, which happens at most once. Accept snapshots the
   model and runs `runner --stage package`.

Everything is written to `auto_report.json`: stages, seconds, VLM tokens,
code commit and `human_interventions=0`.

Required environment: `SCENEGEN_ROOT`, `OPENAI_API_KEY` (pass it through
stdin or the environment, never a file), `HTTP(S)_PROXY` to reach Venus,
`SCENEGEN_GF_SOURCE` (GeometryForcing checkout) and `SCENEGEN_VGGT_WEIGHTS`
(VGGT-1B). The geometry stages run without the key or proxy. On wkx-8 the
wrapper is `$GAFU/conda/cache/scene-vlm-tmp/auto.sh SOURCE_RUN NAME`; set
`GPU=` to pick devices.

Second stage (2133a00):
- **Per-frame silhouette completeness.** `complete_frames()` in compile marks a frame as complete unless it touches the image border, carries a VLM extent, has an area below 0.8 of the local median, or touches another entity's mask after a 5px dilation. Rigid pose uses `occupancy='per_frame'`: complete frames get the two-sided silhouette term, and the other frames only require the projection to contain the visible mask. Leave-one-key-out landmark error picks `per_frame` or `envelope` inside the fit and records the choice in `report.occupancy_selection`. No audit data is used.
- **Graded keys.** Frames with 4 or more points are strong PnP keys. When the largest key gap exceeds `KEY_GAP=8`, 3-point frames are promoted to `sparse` keys, solved with P3P and disambiguated by the envelope cost. Frames with 1–2 points become translation-only `anchors`. Grounded templates are `upright`.
- **Templates.** The bicycle hubs use a `mask_pad` of 0.35.
- **Gap refill.** `report.refill` lists the gap frames, at most 4 per entity. `run_auto` then runs `annotate --refill --previous` and `compile_rN_refill` before the fit.

Known limits: a revise can only re-annotate; it cannot change the fit.
person/generic have no rigid pose and no interaction. No `occludes` relation
is produced. Background structures other than support terrain are not
modelled. Templates cover vehicles and bicycles only.
