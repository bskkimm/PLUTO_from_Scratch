# Compact nuPlan to PLUTO: bounded pilot

The optional bridge reconstructs one verified compact nuPlan log in a temporary
directory, prepares 1–16 explicitly chosen 5 Hz anchor windows with the existing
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
