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

## December 15 real-data audit and bounded GPU checks

The combined cache contained 466,913 training scenes. Every referenced NPZ file
passed SHA-256 verification and raw mask shape/dtype checks. A separate,
non-destructive filtered manifest retained 457,069 scenes with at least one valid
ego future and reference point; it records 9,844 exclusions (3,094 without an
ego future, 6,746 without a reference, and 4 without either). The 2,402-scene
validation pool was checksum-checked and inspected for finite tensors; a filtered
manifest retains 2,371 scenes, excluding 31 with no ego future. Of the retained
scenes, 324 have no reference and use the model’s reference-free fallback; removing
those would eliminate the only Pittsburgh validation log. MLflow logs fallback
and reference-based errors separately. This policy can bias the data and is not a substitute for an official
scenario filter or closed-loop evaluation. The original files remain unchanged.

In an independently selected 96-scene four-city sample, 69 negative views were
valid, one original scene had no valid future and a different scene had no valid
reference. A 200-scene actor-mask check found 27 actors in 24 scenes with only a
single valid observation, previously dropped by the local model. Official-base
training now preserves this validity. The validation pool was rebuilt at the same
2,402 source timestamps; the corrected mask is present in the audited scenes,
including 518 actors with only isolated observations in the reference-present subset. Legacy tensor batches still
use the older fallback. Three video clips were regenerated with corrected actor masks and 50 valid target
and reference frames each. The shifted turn clip changes heading by about 46 degrees
across its ten seconds. A bounded GPU/MLflow pilot logged the three videos, loss,
validation and provisional ETA; videos were verified as 50 frames at 5 Hz.

A 96-training-scene, 16-validation-scene RTX 4090 FP32 diagnostic, with warm
local cache and one CPU math thread, took 6.91 seconds at batch one and 3.42
seconds at batch eight in separate non-deterministic runs. With deterministic
operations enabled, batch eight with two workers took 2.95 seconds in a separate
trial (the tiny sample and startup overhead limit comparability). Batch size eight
changes optimizer update frequency; it is not equivalent to eight batch-one
optimizer updates. For four real scenes with dropout disabled, the scene-mean
batch loss matched the mean individual loss, with relative gradient L2 difference
4.75e-6. This does not establish equivalent training quality. A two-epoch pilot
with deterministic batch eight, two workers and shuffle had exactly matching
model weights after an epoch-boundary restart. The deterministic mode uses
fixed-SDF bilinear sampling and deterministic history interpolation and requires
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization. The local GPU pilot
peaked at about 987 MiB allocated and 1,194 MiB reserved; the full-data peak and
throughput remain unmeasured. Around 61 GiB disk was free after cache preparation;
checkpoint/video pilot artifacts were small, but the full job needs monitoring.

Do not treat the preflight as a full-run certification: feature parity with
upstream, representative validation labels, all checkpoint scenarios, full-scale
throughput and long-run learning remain unverified. In particular, the automated
readiness checker remains intentionally conservative for bounded official-base
pools, and the code was not used to start full training in this audit.

A later 94-scene (three-city validation subset) warm-cache diagnostic with
batch sizes 8, 16 and 32, two CPU workers, FP32 and deterministic mode took
3.02, 2.46 and 2.48 seconds respectively for a single training epoch plus 12
validation scenes. GPU peak allocations were approximately 1.0, 2.0 and 3.7 GiB.
For 16 real scenes, batch-mean loss agreed with the mean individual loss and
relative gradient L2 difference was 7.80e-6 with dropout disabled. These checks
do not establish equivalent stochastic updates or model quality. An accelerated
batch size changes optimizer-update frequency and must be selected as part of the
training recipe; no universal equivalence is claimed. The generic non-official
prepared-manifest path continues to report batch-averaged training metrics.

For deterministic CUDA execution, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before
starting Python and pass `--deterministic`. For official-base data, optional
`--loader-batch-size 8 --loader-workers 2 --shuffle-data` enables the tested
batching, CPU augmentation and epoch-seeded shuffle; use the conservative default
batch size of one unless the changed optimization schedule is appropriate.
Three corrected video clips use current-frame actor validity and dimensions, so
an actor with only a current observation can appear in BEV. Raw recorded current
actor geometry is optional for older tensor manifests, which retain the legacy
visualization fallback.

A subsequent 1,024-scene balanced four-city warm-cache benchmark used the same
shuffled official-base data, FP32, deterministic CUDA, model and 12 validation
scenes. End-to-end active epoch times were 93.16 s for batch 1 / zero workers,
16.74 s for batch 8 / two workers, and 11.07 s for batch 16 / two workers.
The latter is roughly 8.4x the former in scenes per second, with far fewer
optimizer updates; it is not equivalent training. A separate batch-16 loader-only
run with two workers processed 1,024 scenes in 5.98 s (171 scenes/s), excluding
model execution. Full-manifest construction took 16.76 s and about 0.94 GiB peak
host RSS. Full-epoch and cold-cache throughput and long-run learning remain
unmeasured. The full 2,371-scene validation plus 94-scene training and 3 videos
completed a bounded epoch in 41.9 active seconds, including validation/video.
