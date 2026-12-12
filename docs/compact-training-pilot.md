# Compact nuPlan to PLUTO: bounded pilot

The optional bridge reconstructs one verified compact nuPlan log in a temporary
directory, prepares 1–64 explicitly chosen 5 Hz anchor windows with the existing
heuristic PLUTO feature builder, and publishes a checksum-verified batch manifest.
It restores once per pilot; it does not read directly from Parquet during training.
It requires the `plantf` compact-data package, PyArrow, and PLUTO's `nuplan-map`
extra. Install or expose the companion PlanTF checkout explicitly, and set
`PYTHONPATH` to it as well as this checkout. The compact archive and maps are
read-only; reserve space for a reconstructed log and the output features.

```sh
python -m pip install -e '.[compact-data,nuplan-map]'
export PYTHONPATH="/path/to/PlanTF_from_Scratch:$PYTHONPATH"
python -m pluto.compact_pilot --dataset /path/to/compact/SOURCE_SHA256 \
  --map /path/to/map.gpkg --output /path/to/new-pilot --split validation \
  --timestamp 1623185983949530 --modes 12
```

Timestamps must occur in `anchors.parquet`. Split labels are supplied by the user;
this pilot does **not** verify official log membership or split isolation. A failed
run may leave unpublished window files; use a new empty output directory. The
feature builder is heuristic: route paths, masks and causal contrastive views are
not official parity. In particular, a window may have no valid reference path.
Do not train on validation data; the command above only demonstrates extraction.

## Local pilot evidence

On a retained mini validation log, two 5 Hz windows were prepared in 9.2 seconds,
including 8.0 seconds to reconstruct the log. For one window, all 24 tensors
matched direct extraction from the original SQLite database exactly. The selected
window had zero reference paths, so this does not validate reference-conditioned
planning. Two GPU optimizer steps ran with the `paper_shape` architecture and a
supervised-only objective; this is a diagnostic, not full PLUTO training.

On the RTX 4090, an experimental model-independent tuner measured roughly 70.4
samples/s median for batch-one FP32 over two eight-step measurements. BF16 was
rejected: the one-batch relative gradient difference was 0.413 (threshold 0.1),
although loss difference was 0.00041. The sample covers two scenes from one log,
uses warm repeated inputs, excludes validation/MLflow and is not evidence of
full-run throughput, quality or a speedup. The FP32 benchmark is a baseline, not
a recommended full-run configuration.

Before full training: validate the official training/validation membership and
reference-path and contrastive-view builders; prepare representative, separate
training and validation pools; implement scalable batching and validation; then
repeat correctness, recovery, disk and throughput tests on realistic samples.

A second pilot used two separate training-log windows with four heuristic
references each. Batch-one FP32 measured 42.8 samples/s median over the same
small timing scope; BF16's gradient relative error was 1.33 and was rejected.
These windows are from a different log and are not held-out validation results.

## Per-epoch validation and BEV videos

For a diagnostic run, provide a separately prepared validation manifest and a
video-scene manifest. Each clip manifest must be a validation split, contain
its source hash and consecutive 5 Hz timestamps, and must come from a different
log than the single-log training manifest. These checks do not verify official
split membership. Each clip must contain 50 frames at 5 Hz, giving a 10-second video. A video-scene JSON file references clip manifests relative to
itself:

```json
{"version": 1, "fps": 5, "clips": [
  {"id": "lane_following", "manifest": "lane_following/manifest.json"},
  {"id": "turn", "manifest": "turn/manifest.json"},
  {"id": "lateral_shift", "manifest": "lateral_shift/manifest.json"}
]}
```

Install `.[video,tracking]` and FFmpeg with libx264. Pass
`--validation-manifest /path/to/validation/manifest.json`,
`--video-scenes /path/to/videos.json`, and `--mlflow-uri sqlite:///runs/mlflow.db`
to `pluto.train`. The run logs `validation/selected_ade_m` and, for each epoch,
three MP4 files under `epochs/epoch_NNN/bev_videos`. Videos show the selected
open-loop trajectory, recorded future and available map/agent features. A lateral
shift is not automatically a verified lane change. The reference builder and
validation results are diagnostic rather than official nuPlan scores.

The local two-training/two-validation-window GPU pilot logged all three videos;
these data are far too small for training a useful model. Build and audit larger,
separate pools and the official feature/contrastive inputs before a full run.
