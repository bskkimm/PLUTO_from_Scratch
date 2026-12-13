# PLUTO training readiness and current evidence

The compact pool contains 4,081 train logs and 10 held-out validation logs.
`pluto.compact_pool` can prepare an explicitly bounded pool, check official split
membership and the selected map, and resume per-log outputs. `--feature-mode
heuristic` is a study adapter. `--feature-mode official-base` invokes a clean,
pinned official feature-only checkout (b9964b649c660f1f4a971d614c66f5992e24c18a)
for preparation; it does not use the upstream model. Its output retains numeric
raw features in compressed NPZ. The trainer reconstructs a feature and regenerates
official contrastive augmentation with an epoch-specific deterministic seed.
This option requires the pinned official checkout, nuPlan SDK, numba, casadi,
OpenCV and compatible scientific dependencies on PYTHONPATH at both preparation
and training time. The local architecture and objective remain educational and
are not checkpoint-compatible or established as official parity.

A real 16-scene training / 16-scene validation pilot finished an epoch, resumed
for a second, and produced 3 MLflow MP4s per epoch from the same official feature
builder. Its loss and metrics are plumbing diagnostics. The base-cache pilot used
an average 377,147 bytes per sample for one training log. Extrapolating 1,176,125
scenes gives about 413 GiB before validation, indexing, filesystem overhead and
free-space reserve; 280 GiB free cannot hold it. This is not a representative
multi-log estimate. No full pool has been materialized.

A separate 50-scene, supervised-only warm-cache test measured approximately
41, 76, 112, 147, 161 and 177 scenes/s at batch sizes 1, 2, 4, 8, 16 and 32 on
an RTX 4090, respectively. This is not contrastive or end-to-end full-pool
throughput. A real-scene unequal-mask comparison produced relative gradient
L2 difference 0.17 between batch and per-scene gradient averaging, so no claim
of equivalent optimization is made. BF16 was rejected by earlier gradient tests.
The official-base contrastive loader is sequential batch one; it has not been
benchmarked for a full run.

Run `python -m pluto.readiness --help` for the conservative readiness audit.
The bounded pilot is not full-run-ready: storage, complete pool coverage, a
representative contrastive batch/throughput benchmark, and an independent GPU
resume comparison remain. Official data augmentation is on-the-fly but uses the
upstream preprocessing-only dependency; unbounded extraction should follow a
representative multi-city storage measurement and a tested storage strategy.
The three visualizations are diagnostic open-loop predictions, not a nuPlan
closed-loop score.

The full compact pool contains approximately 4.15 million training anchors before
boundary filtering. The earlier 1,176,125-scene estimate was for a different
selection and must not be used as the full-pool count. A representative eligible
count and multi-log size measurement are still required before allocating a cache.
The trainer verifies and records the clean pinned official checkout, clean nuPlan
checkout and key dependency versions. A changed recorded environment is rejected
on resume; broader binary and transitive dependency reproducibility remains unverified.
The readiness audit consequently refuses to certify official-base training until
augmentation, storage, throughput and runtime identity have independent evidence.

A December inventory counted 4,149,067 train anchors in 4,081 logs. Selecting
existing anchors nearest a 2 Hz time grid after an approximate first/last timestamp
trim yielded 1,573,925 train candidates. This is an upper-level estimate, not
an official SDK eligibility count: actual validity checks can remove more.
At the single-log pilot's 377,148 bytes per scene, the estimate is 553 GiB
before validation and overhead. Lossless Zstandard level 9 on those 16 individual
scenes averaged 336,027 bytes (about 493 GiB projected); grouping consecutive
scenes into a compressed tar reduced the average to 283,932 bytes, still about
416 GiB. These are not representative across cities or logs and do not establish
random-access training throughput.

The 16-scene single-log official-base pilot produced zero valid negative examples
in each of three independently seeded augmentation epochs. This is not evidence
that other scenes lack negatives, but it does mean the pilot did not exercise the
contrastive loss. A multi-log, interaction-rich real-data probe with valid negatives
and optimizer gradients is required before declaring training ready.

A later bounded 2 Hz pilot built 24 training scenes from the first three train
logs and 24 validation scenes from three held-out logs. The train logs' mean
compressed base-scene sizes were 773,506, 677,681 and 675,026 bytes (overall
708,737); they are early windows from three logs, not a representative sample.
Applying that average to the approximate 2 Hz count would be about 1,039 GiB.
For three deterministic augmentation epochs, all 24 scenes produced valid
negatives per epoch. A GPU FP32 pilot with the paper-shape local model, official
augmentation and released-style collision objective completed one epoch and
logged contrastive loss 0.696. On this tiny warm-cache run, training plus 24-scene
validation took 2.47 seconds of reported active epoch time, excluding data
preparation, video logging and most startup. This is not a full-run benchmark.

A 150,000-scene study selection is recorded under
`outputs/shared_scene_pilot/pluto_study_selection_v1`: 600 source logs, including
281 Singapore, 281 Boston, 34 Las Vegas and 4 Pittsburgh, with up to 250 anchors
spread across each log after approximate 2 Hz selection. Official eligibility
and failed windows reduce the actual total; scenario-type balance is not yet
verified. A pilot from one log per city yielded 30/32 train examples with average
compressed size 453,387 bytes, projecting approximately 63.3 GiB for 150,000;
this sample is too small for a firm estimate. Per-scene lossless Zstandard level 9
averaged 419,960 bytes, a 7.4% reduction relative to NPZ on this sample.

The pinned official route builder failed for every selected sample in a Boston
log due to an unresolved graph start edge. The adapter translates this specific
upstream failure into an invalid scene but propagates unrelated programming
errors. The pool builder can record and skip unusable training logs, drawing on reserve
logs until a specified scene target is reached; validation failures remain strict.
The long-running local job uses an earlier snapshot and must be audited separately. A separate four-city pilot
completed a GPU epoch with contrastive loss 0.592 and logged three BEV videos.
