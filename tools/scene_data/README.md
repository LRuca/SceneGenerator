# Scene data pipeline

The default entry point now uses [agent review](AGENT_REVIEW_zh.md): one bounded
coarse proposal, source/proxy visual and temporal evidence, and an agent's
accept/revise/skip decision. Numeric diagnostics do not veto candidates or
packaging. At most one same-source repair is allowed by default. Historical
metric gates remain available only through `--review-policy metric_legacy`.
The review packet/recorder is an agent handoff, not an autonomous VLM service.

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
