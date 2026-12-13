"""Audit prepared PLUTO datasets before a full run; no training is started."""

import argparse
import json
from pathlib import Path

import torch

from .dataset import BatchManifest
from .provenance import source_identities
from .video import load_video_scenes


def _indices(size, limit):
    return (
        sorted(
            {
                round(i * (size - 1) / (min(size, limit) - 1))
                for i in range(min(size, limit))
            }
        )
        if size > 1 and limit > 1
        else [0]
    )


def audit_training(
    train_path, validation_path, video_path=None, sample_limit=64, require_cuda=True
):
    """Check splits and representative tensors; the sample does not prove full-pool fidelity."""
    if sample_limit < 1:
        raise ValueError("sample_limit must be positive")
    raw = json.loads(Path(train_path).read_text())
    if raw.get("format") in ("pluto-triplet-v1", "pluto-official-base-v1"):
        from .official_store import TripletDataset

        train = TripletDataset(train_path, expected_format=raw["format"])
        train.split = train.provenance.get("split")
        triplet = True
    else:
        train = BatchManifest(train_path)
        triplet = False
    base = raw.get("format") == "pluto-official-base-v1"
    validation = BatchManifest(validation_path)
    errors = []
    if train.split != "train" or validation.split != "validation":
        errors.append("train and validation manifest splits are incorrect")
    train_sources = source_identities(train.provenance)
    validation_sources = source_identities(validation.provenance)
    if train_sources & validation_sources:
        errors.append("training and validation sources overlap")
    if require_cuda and not torch.cuda.is_available():
        errors.append("CUDA is unavailable")
    limits = train.provenance.get("selection_limits")
    if (
        not isinstance(limits, dict)
        or limits.get("max_logs_per_split") != 0
        or limits.get("max_anchors_per_log") != 0
        or limits.get("explicit_source_selection") is not False
    ):
        errors.append(
            "training pool is bounded or its full-pool coverage is unverified"
        )
    if train.provenance.get("fixed_augmentation_views"):
        errors.append("contrastive augmentation views are fixed across epochs")
    if base:
        errors.append(
            "official-base augmentation and actual contrastive throughput are not validated by this audit"
        )
        errors.append(
            "full-pool storage fit and resume environment identity require independent verification"
        )
    counts = {}
    for name, dataset in (("train", train), ("validation", validation)):
        checks = {
            "sampled": 0,
            "without_reference": 0,
            "without_causal_labels": 0,
            "valid_contrastive_examples": 0,
            "invalid_target": 0,
            "nonfinite": 0,
        }
        for i in _indices(len(dataset), sample_limit):
            batch = dataset[i]
            if name == "train" and base:
                checks["sampled"] += 1
                checks["nonfinite"] += int(
                    any(
                        v.is_floating_point() and not torch.isfinite(v).all().item()
                        for v in batch.values()
                    )
                )
                continue
            if name == "train" and triplet:
                checks["valid_contrastive_examples"] += int(
                    batch["contrast_valid"].sum().item()
                )
                batch = {
                    key[5:]: value
                    for key, value in batch.items()
                    if key.startswith("orig.")
                }
            checks["sampled"] += 1
            checks["without_reference"] += int(
                (~batch["reference_mask"].any(dim=-1).any(dim=-1)).sum().item()
            )
            checks["without_causal_labels"] += int(
                not triplet and not {"interactive", "leading"} <= batch.keys()
            )
            checks["invalid_target"] += int(not batch["target_mask"].any().item())
            checks["nonfinite"] += int(
                any(
                    v.is_floating_point() and not torch.isfinite(v).all().item()
                    for v in batch.values()
                )
            )
        counts[name] = checks
        if checks["invalid_target"] or checks["nonfinite"]:
            errors.append(f"{name} contains invalid sampled tensors")
        if (
            name == "train"
            and triplet
            and not base
            and checks["valid_contrastive_examples"] == 0
        ):
            errors.append("sampled contrastive views contain no valid negatives")
        if name == "train" and checks["without_causal_labels"]:
            errors.append(
                "training samples lack causal masks required for contrastive learning"
            )
        if name == "train" and checks["without_reference"]:
            errors.append(
                "training sample has no reference path; inspect preprocessing and fallback"
            )
        if not dataset.provenance.get("split_verified"):
            errors.append(f"{name} split membership is not independently verified")
        if not dataset.provenance.get("map_verified"):
            errors.append(f"{name} map identity is not independently verified")
        if name == "train" and not dataset.provenance.get("causal_labels_validated"):
            errors.append("causal-label construction has not been validated")
        if not dataset.provenance.get("reference_builder_validated"):
            errors.append(f"{name} reference-path builder has not been validated")
    if video_path:
        load_video_scenes(video_path, train_sources, expected_future=80)
    else:
        errors.append("three video scenes are not configured")
    return {
        "ready": not errors,
        "errors": errors,
        "sampled": counts,
        "train_sources": len(train_sources),
        "validation_sources": len(validation_sources),
        "scope": "sampled preflight, not official feature parity or closed-loop evaluation",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--videos")
    p.add_argument("--sample-limit", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    report = audit_training(a.train, a.validation, a.videos, a.sample_limit, not a.cpu)
    Path(a.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
