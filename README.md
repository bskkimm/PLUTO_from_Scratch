# PLUTO from Scratch

An educational PyTorch implementation of [PLUTO](https://arxiv.org/abs/2404.14327v1), with a runnable CPU example and an illustrated teaching notebook.

The implementation is compared with the [official PLUTO code at revision b9964b6](https://github.com/jchengai/pluto/tree/b9964b649c660f1f4a971d614c66f5992e24c18a).

The implementation includes scene encoding, factorized trajectory decoding, imitation and contrastive losses, training checkpoints, and diagnostic evaluation. Real-data GPU training has been exercised; this does not establish a completed reproduction. Official nuPlan reproduction, pretrained-weight compatibility, and closed-loop performance remain unverified. Synthetic results are diagnostics.

## Quick start

Use Python 3.10 or 3.11. The package pins PyTorch 2.9.1.
The install command includes optional dependencies for the full test suite.
For the synthetic training and evaluation example alone, `python -m pip install -e .` is sufficient.

```sh
python -m pip install -e '.[test,science,nuplan-map,tracking]'
export OMP_NUM_THREADS=1
python -m pluto.train --out runs/smoke --epochs 3
python -m pluto.evaluate runs/smoke/checkpoint.pt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider tests
```

The evaluation command uses the same seeded synthetic batch as training. Its
displacement error is a smoke-test diagnostic, not a measure of generalization
or nuPlan planning performance. Use a new output directory for each run, or add
`--resume` to continue a compatible checkpoint.

Run `python -m pluto.train --help` or `python -m pluto.evaluate --help` to see
the available command-line options.

## Real-data training and monitoring

Real-data training requires prepared PLUTO inputs and the dependencies described in
the [full-training guide](docs/full-training-readiness.md). Use separate training
and validation manifests to evaluate on held-out data. The
[command guide](COMMAND_GUIDE.md) covers training and resume options. The optional
[compact-data bridge](docs/compact-training-pilot.md) is one way to reuse a
preprocessed nuPlan dataset; it is not required for the synthetic example.

With MLflow installed, add `--mlflow-uri sqlite:///runs/mlflow.db` to a training
command and start the local dashboard with:

```sh
mlflow ui --backend-store-uri sqlite:///runs/mlflow.db
```

When configured with validation and video scenes, training logs validation
metrics and BEV prediction videos. Open-loop displacement error and these videos
are diagnostics, not official nuPlan closed-loop scores. Progress and time
estimates are recorded at epoch boundaries.

## Notebook and documentation

To run the walkthrough's code without Jupyter, from the repository root run
`PYTHONPATH=. python scripts/run_notebook.py` after installing the package. It
uses synthetic data and prints the results in the terminal.

- [Illustrated walkthrough](notebooks/pluto_e2e_walkthrough.ipynb) — model definitions, worked examples, and 12 figures.
- [Offline-image notebook](notebooks/pluto_e2e_walkthrough_offline.ipynb) — the same lesson with embedded images; its code still requires the installed `pluto` package.
- [Full-training readiness](docs/full-training-readiness.md) — measured preparation status, constraints, and checks.
- [Compact-data pilot](docs/compact-training-pilot.md) — bounded reuse of the shared nuPlan dataset; not full-training ready.
- [Command guide](COMMAND_GUIDE.md) — training, evaluation, data preparation, and optional features.
- [Paper-to-code mapping](docs/paper-to-code.md) — implementation details and deviations.
- [Implementation review](docs/implementation-review.md) — source audit, fixes, and remaining gaps.
- [Paper brief](docs/paper-brief.md) — sources, validation scope, and remaining work.
