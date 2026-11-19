# Scene data pipeline

This directory records the generic pipeline, recipes, acceptance contracts and
reproducible tests. Runtime outputs, media, checkpoints, caches and credentials
are excluded from Git. The execution repository on wkx-8 is SceneGenerator,
branch `codex/general-scene-data` in its own isolated worktree.

Non-human objects use boxes or articulated box assemblies. Human proxies use a
sphere head and boxes with knee/waist joints. Fine anatomy and movement belong
to the downstream text/appearance conditions. Hidden geometry is an explicit
prior, not measured truth.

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

The latest constrained-calibration comparison is recorded in
[068](reviews/source_constraints_068/README_zh.md). Explicit per-frame
source-positive visibility constraints restore that audit on all three frozen
inputs, but red-toolbox whole-entity ownership and briefcase terminal hold still
fail. The implementation remains experimental; the production recipe is
unchanged. Do not continue by retrying these cases or treating subset feasibility
as full scene/action feasibility. The saved reports bind the exported geometry,
retain the independent failures and define the required contract coverage before
another fit. No new training sample is accepted.
