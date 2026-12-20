# PLUTO from Scratch

An educational PyTorch implementation of [PLUTO](https://arxiv.org/abs/2404.14327v1), a vector-based autonomous-driving planner. The repository includes a runnable synthetic example, an illustrated walkthrough, and tools for bounded experiments with nuPlan data.

**Status:** This is an incomplete reimplementation, not a checkpoint-compatible port or a reproduction of the paper's results. A 25-epoch real-data training run has completed; complete feature and model parity and official nuPlan closed-loop evaluation remain unverified. The comparison targets [official PLUTO revision `b9964b6`](https://github.com/jchengai/pluto/tree/b9964b649c660f1f4a971d614c66f5992e24c18a).

## What is here

- A vector scene encoder, reference-conditioned trajectory decoder, prediction and reference-free heads, imitation and contrastive objectives, and optional collision losses.
- Synthetic and prepared-data training, epoch-boundary checkpoints and resume, optional MLflow tracking, validation, and diagnostic bird's-eye-view videos.
- Tools for preparing compact nuPlan pools. The heuristic path uses local map and reference approximations; the `official-base` path uses a pinned upstream feature builder and on-the-fly augmentation, with additional external dependencies. Neither makes the local model official-equivalent.
- An illustrated notebook, CPU tests, and bounded benchmark and readiness tools.

## Quick start

From the repository root, with Python 3.10 or 3.11:

```sh
python -m pip install -e .
export OMP_NUM_THREADS=1
python -m pluto.train --out runs/smoke --epochs 3
python -m pluto.evaluate runs/smoke/checkpoint.pt
```

The package pins PyTorch 2.9.1. This example uses random initialization and a small synthetic batch. Evaluation uses the **same seeded batch as training**, so the reported average displacement error is a smoke-test diagnostic, not evidence of generalization or nuPlan performance. Use a new output directory for each run, or add `--resume` with the same configuration to continue a compatible checkpoint.

To run the offline notebook code in a fresh process without Jupyter:

```sh
PYTHONPATH=. python scripts/run_notebook.py
```

To run the CPU test suite, install the test and optional feature dependencies first. Tests requiring unavailable optional tools may be skipped; FFmpeg with libx264 is needed for video generation.

```sh
python -m pip install -e '.[test,science,nuplan-map,tracking,video,compact-data]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -m pytest -q -p no:cacheprovider tests
```

Use `python -m pluto.train --help` and `python -m pluto.evaluate --help` for command-line options. See the [command guide](COMMAND_GUIDE.md) for prepared manifests, collision loss, tracking, and resume details.

## Real-data status

The `paper_shape` model completed **25 epochs** on 457,069 prepared training scenes, with 2,371 held-out validation scenes, using FP32 on GPU, batch size 8, contrastive learning, and the released-style collision option. The best recorded selected-trajectory open-loop average displacement error (ADE) was **1.232 m at epoch 23**; epoch 25 achieved **1.251 m**. ADE averages position error over valid future points, in metres. These are diagnostics on the prepared validation set, not official nuPlan closed-loop scores. The heuristic feature builder, local model, loss integration, and evaluation differ from the released system.

The trainer retained only the final epoch 25 checkpoint; the epoch 23 best weights were not saved. The three clips below show **epoch 25** predictions from the retained checkpoint against recorded futures. Each is 10 seconds at 5 Hz; “lateral shift” is not a verified lane change. Run details and hashes are in the [training summary](reports/training-run-summary.json).

| Lane following | Turn | Lateral shift |
| --- | --- | --- |
| ![Epoch 25 lane-following prediction](assets/training/lane_following.gif) | ![Epoch 25 turn prediction](assets/training/turn.gif) | ![Epoch 25 lateral-shift prediction](assets/training/lateral_shift.gif) |

Use separate training and validation manifests for held-out evaluation. With MLflow installed, add `--mlflow-uri sqlite:///runs/mlflow.db` to training and run `mlflow ui --backend-store-uri sqlite:///runs/mlflow.db` to view its logs. When configured, training records validation metrics, prediction videos, and epoch-boundary progress estimates.

The [training-readiness report](docs/full-training-readiness.md) records the pool audits, GPU pilot conditions, measurements, and remaining gates. For preparation instructions and dependencies, see [compact pool preparation](docs/compact-pool.md) and the [bounded compact-data pilot](docs/compact-training-pilot.md). Real-data preparation requires existing datasets and maps; it is not part of the synthetic quick start.

## Notebook and references

- [Illustrated walkthrough](notebooks/pluto_e2e_walkthrough.ipynb) — the GitHub-facing lesson, with model definitions and worked examples.
- [Offline-image notebook](notebooks/pluto_e2e_walkthrough_offline.ipynb) — the same lesson with embedded images; its code requires the installed `pluto` package.
- [Paper-to-code map](docs/paper-to-code.md) — implementation choices and known deviations.
- [Implementation review](docs/implementation-review.md) — comparisons with the pinned official source.
- [Paper brief](docs/paper-brief.md) — sources, data, compute, and evaluation scope.
