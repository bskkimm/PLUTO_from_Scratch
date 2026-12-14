# Compact nuPlan pool preparation

`pluto.compact_pool` converts existing compact-table logs into training and
validation manifests of cached PLUTO tensors. It reconstructs each log once in
a temporary directory, checks its identity and map version, builds 5 Hz
anchored 2 s history / 8 s future examples, and verifies checksums before
publishing. Restarting an identical job checks and reuses completed per-log
shards. Input receipts must match the official nuPlan splitter; duplicate log
names, sources across splits, changed manifests, maps or implementation are
rejected. Map files and compact input are read-only.

```sh
python -m pluto.compact_pool \
  --pool /path/to/compact --maps /path/to/maps --splitter /path/to/nuplan.yaml \
  --output /path/to/new-pool --max-logs 2 --max-anchors-per-log 100 \
  --reserve-gib 20 --cpu-threads 1 --max-log-seconds 1800
```

`--max-logs` is per split, and `0` means all; `--max-anchors-per-log 0` means
all potentially eligible 5 Hz anchors. Positive anchor limits select the first
eligible anchors, not a randomized or representative sample. Optionally pass
`--train-sources` and `--validation-sources` JSON files containing explicit
source SHA-256 arrays; both must be provided and belong to the correct split.
The output's `train.json` and `validation.json` are compatible with
`BatchManifest`; each currently contains **one sample per batch**. All per-log
manifests retain failed timestamps, exception text, map hashes, the preparation
recipe and source hashes. A configured maximum extraction-failure fraction stops
publication; the default is 5%. Inspect errors and selection before using data.

The implementation reserves space for a conservative per-log reconstruction
estimate and checks a free-space floor per window. It is **sequential**, has no
costmap generation, and cannot guarantee the estimate fits every disk or log.
The per-log deadline excludes SQLite restoration; failure leaves no published
shard and rerunning retries that log. Incomplete `.staging` directories are not
training inputs. Full-pool preparation is not yet proven at scale.

The local two-log, 40-anchor-per-log smoke produced 40 distinct train and 40
validation samples with no per-window failures, using the same 5 Hz anchor index
as the retained compact archive; this is not representative of the entire pool.
This path uses the repository's **heuristic map/reference builder**; it does not
produce PLUTO's official CIL masks or validate official feature or route parity.
Consequently it only supports explicitly labeled supervised experiments until
those separate correctness requirements are met. Do not claim faithful PLUTO
training, official benchmark scores, or closed-loop safety from this cache.

`--anchor-hz 2` selects existing anchors nearest a 0.5-second grid for each
log after window eligibility checks. Because the compact anchors are approximately
5 Hz, the selected timestamps cannot generally be exactly 0.5 seconds apart;
actual gaps vary. This changes the frequency of training examples, not the
history/future resolution within each example. It is recorded in the job recipe
and manifest. This option does not guarantee that a full cache fits on disk.

When a per-log cap is used, `--anchor-selection uniform` spreads the selected
examples across the eligible log rather than selecting only its beginning. The
cap can reduce the effective example rate below the `--anchor-hz` input rate.

To train from two disjoint official-base pools without copying their data, place
both pool directories below a common parent and create a manifest there:

```bash
python -m pluto.combine_manifests \
  --input /data/pool-a/train.json --input /data/pool-b/train.json \
  --output /data/combined-train.json --verify
```

Omit `--verify` to avoid reading every data file during combination; the trainer
still checks each file when loading it. Source logs must be disjoint and key
feature settings must match. These checks do not establish that independently
prepared features are numerically equivalent. Keep the source directories in
place and audit their preparation environments before full training.
Each input's sampling limits and unused-source list remain in the combined
manifest's provenance. Different per-log caps are allowed; inspect those records
when assessing the resulting sample distribution.
