"""Resumable, per-log preparation from compact nuPlan to PLUTO batch manifests.

This bridge uses the local heuristic feature builder; it does not establish
released PLUTO preprocessing, causal contrastive features or planning parity.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import torch

from .dataset import BatchManifest
from .nuplan_actors import read_ego_and_actors
from .nuplan_ego import _yaw
from .nuplan_map import add_map_features, read_route_context
from .prepare import _file_sha256


class UnusableLogError(ValueError):
    """A source log has insufficient valid scenes for the requested recipe."""

    def __init__(self, message, *, failures=(), attempted=0):
        super().__init__(message)
        self.failures = list(failures)
        self.attempted = attempted


def skippable_window_error(exc, feature_mode):
    if feature_mode == "heuristic":
        return isinstance(exc, ValueError)
    from .official_window import InvalidOfficialWindow

    return isinstance(exc, InvalidOfficialWindow)


def _atomic_json(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def select_anchor_rate(timestamps, hz):
    """Select existing timestamps nearest a regular grid, without inventing frames."""
    from bisect import bisect_left
    import math

    if not math.isfinite(hz) or not 0 < hz <= 5:
        raise ValueError("anchor frequency must be in (0, 5] Hz")
    if not timestamps:
        return []
    if any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("anchor timestamps must be strictly increasing")
    period = 1_000_000 / hz
    selected = []
    i = 0
    while (target := timestamps[0] + round(i * period)) <= timestamps[-1]:
        right = min(bisect_left(timestamps, target), len(timestamps) - 1)
        left = max(0, right - 1)
        chosen = (
            timestamps[left]
            if target - timestamps[left] <= timestamps[right] - target
            else timestamps[right]
        )
        if not selected or selected[-1] != chosen:
            selected.append(chosen)
        i += 1
    return selected


def cap_anchors(timestamps, cap, mode):
    """Limit selected anchors by position or evenly across the log."""
    if cap < 0 or mode not in ("first", "uniform"):
        raise ValueError("invalid anchor cap or selection mode")
    if not cap or len(timestamps) <= cap:
        return timestamps
    if mode == "first":
        return timestamps[:cap]
    if cap == 1:
        return [timestamps[len(timestamps) // 2]]
    return [
        timestamps[round(i * (len(timestamps) - 1) / (cap - 1))] for i in range(cap)
    ]


def inventory(pool, splitter):
    """Verify source receipts against official log split names, deduplicating copies."""
    import yaml

    root = Path(pool).resolve(strict=True)
    splits = yaml.safe_load(Path(splitter).read_text())["log_splits"]
    membership = {"train": set(splits["train"]), "validation": set(splits["val"])}
    records = {}
    for path in sorted((root / "receipts").glob("*.json")):
        receipt = json.loads(path.read_text())
        digest = receipt.get("sha256")
        split = receipt.get("split")
        name = Path(receipt.get("source", "")).name
        if (
            split not in membership
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(f"invalid receipt {path}")
        if Path(name).stem not in membership[split]:
            raise ValueError(f"receipt log outside official {split} split: {name}")
        source = root / digest
        manifest_path = source / "manifest.json"
        manifest_hash = _file_sha256(manifest_path)
        if manifest_hash != (source / "manifest.sha256").read_text().strip():
            raise ValueError("compact manifest checksum mismatch")
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("source_sha256") != digest
            or manifest.get("source_name") != name
        ):
            raise ValueError("receipt and compact source disagree")
        record = {
            "digest": digest,
            "split": split,
            "source_name": name,
            "compact_manifest_sha256": manifest_hash,
        }
        if digest in records and records[digest] != record:
            raise ValueError("conflicting duplicate source receipt")
        records[digest] = record
    if not records:
        raise ValueError("no compact receipts")
    logs = {}
    for item in records.values():
        prior = logs.setdefault(item["source_name"], item["digest"])
        if prior != item["digest"]:
            raise ValueError("same log name has different source content")
    return sorted(records.values(), key=lambda x: (x["split"], x["source_name"]))


def _map_for_log(restored, map_root, source_name):
    with sqlite3.connect(
        Path(restored).resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        logs = db.execute("SELECT logfile, map_version FROM log").fetchall()
    if len(logs) != 1 or logs[0][0] != Path(source_name).stem:
        raise ValueError("restored database has inconsistent log identity")
    map_version = logs[0][1]
    if not isinstance(map_version, str) or not re.fullmatch(r"[a-z0-9-]+", map_version):
        raise ValueError("invalid map version in restored log")
    candidates = sorted((Path(map_root) / map_version).glob("*/map.gpkg"))
    if len(candidates) != 1 or not candidates[0].is_file():
        raise ValueError(f"expected exactly one map.gpkg for {map_version}")
    return candidates[0], map_version


def _window(restored, map_path, timestamp, modes):
    batch = read_ego_and_actors(restored, timestamp, include_interaction_labels=True)
    with sqlite3.connect(
        Path(restored).resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        ego = db.execute(
            "SELECT x,y,qw,qx,qy,qz,epsg FROM ego_pose WHERE timestamp<=? ORDER BY timestamp DESC LIMIT 1",
            (timestamp,),
        ).fetchone()
    if ego is None:
        raise ValueError("no ego pose for anchor")
    route, lights = read_route_context(restored, timestamp)
    return add_map_features(
        batch,
        map_path,
        (ego[0], ego[1], _yaw(*ego[2:6])),
        int(ego[6]),
        route_ids=route,
        traffic_states=lights,
        modes=modes,
    )


def _verify_shard(directory, record, recipe_hash):
    manifest = Path(directory) / "manifest.json"
    payload = json.loads(manifest.read_text())
    if payload.get("format") in ("pluto-triplet-v1", "pluto-official-base-v1"):
        from .official_store import TripletDataset

        data = TripletDataset(manifest, expected_format=payload["format"])
        data.split = data.provenance.get("split")
        data.verify()
    else:
        data = BatchManifest(manifest)
    provenance = data.provenance
    if (
        data.split != record["split"]
        or provenance.get("source_sha256") != record["digest"]
    ):
        raise ValueError("prepared shard provenance does not match source")
    if provenance.get("recipe_sha256") != recipe_hash:
        raise ValueError("prepared shard recipe changed")
    return data


def prepare_log(record, pool, maps, output, recipe, recipe_hash):
    """Restore one log once, materialize samples in staging, then publish atomically."""
    import pyarrow.parquet as pq
    from plantf.data.compact_nuplan import restore_compact

    root = Path(output)
    digest, split = record["digest"], record["split"]
    target = root / "shards" / split / digest
    if target.exists():
        return _verify_shard(target, record, recipe_hash)
    dataset = Path(pool) / digest
    # Restoring SQLite and staging samples use the same filesystem. This is a
    # conservative estimate, not a substitute for monitoring free disk.
    compact_bytes = sum(p.stat().st_size for p in dataset.iterdir() if p.is_file())
    required = recipe["reserve_bytes"] + max(2 * 1024**3, 8 * compact_bytes)
    if shutil.disk_usage(root).free < required:
        raise RuntimeError("insufficient space for log reconstruction and reserve")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging_root = root / ".staging"
    staging_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"{digest[:12]}-", dir=staging_root
    ) as scratch:
        stage = Path(scratch) / "shard"
        stage.mkdir()
        restored = Path(scratch) / "source.db"
        restore_compact(dataset, restored)
        map_path, map_version = _map_for_log(restored, maps, record["source_name"])
        map_hash = _file_sha256(map_path)
        if recipe["map_sha256"].get(str(map_path.relative_to(Path(maps)))) != map_hash:
            raise ValueError("map changed during preparation")
        timestamps = (
            pq.read_table(dataset / "anchors.parquet", columns=["timestamp_us"])
            .column(0)
            .to_pylist()
        )
        total_anchors = len(timestamps)
        with sqlite3.connect(restored.resolve().as_uri() + "?mode=ro", uri=True) as db:
            first, last = db.execute(
                "SELECT MIN(timestamp), MAX(timestamp) FROM ego_pose"
            ).fetchone()
        if first is None or last is None:
            raise ValueError("empty ego history")
        # Exclude windows that cannot possibly contain the required history and future.
        # Remaining gaps still undergo the feature builder's per-timestep checks.
        timestamps = [
            t for t in timestamps if first + 2_200_000 <= t <= last - 8_200_000
        ]
        if recipe["feature_mode"] in ("official", "official-base"):
            # SDK samples by lidar row index; ego timestamps alone cannot prove 20 past and 80 future samples.
            with sqlite3.connect(
                restored.resolve().as_uri() + "?mode=ro", uri=True
            ) as db:
                lidar_rows = db.execute(
                    "SELECT timestamp,prev_token,next_token FROM lidar_pc ORDER BY timestamp"
                ).fetchall()
            lidar_times = [row[0] for row in lidar_rows]
            broken = [0]
            for _, previous, following in lidar_rows:
                broken.append(broken[-1] + int(previous is None or following is None))
            from bisect import bisect_left

            valid_timestamps = []
            for timestamp in timestamps:
                index = bisect_left(lidar_times, timestamp)
                if (
                    40 <= index < len(lidar_times) - 160
                    and broken[index + 161] == broken[index - 40]
                ):
                    valid_timestamps.append(timestamp)
            timestamps = valid_timestamps
        eligible_candidates = len(timestamps)
        if recipe["anchor_hz"] is not None:
            timestamps = select_anchor_rate(timestamps, recipe["anchor_hz"])
        timestamps = cap_anchors(
            timestamps, recipe["max_anchors_per_log"], recipe["anchor_selection"]
        )
        entries, failures = [], []
        log_started = time.monotonic()
        for timestamp in timestamps:
            if (
                recipe["max_log_seconds"]
                and time.monotonic() - log_started > recipe["max_log_seconds"]
            ):
                raise TimeoutError("per-log preparation deadline exceeded")
            if shutil.disk_usage(root).free < recipe["reserve_bytes"]:
                raise RuntimeError("free disk below configured reserve")
            try:
                if (
                    recipe["feature_mode"] in ("official", "official-base")
                    and split == "train"
                ):
                    from .official_window import official_window, sample_seed

                    batch = official_window(
                        restored,
                        maps,
                        timestamp,
                        recipe["modes"],
                        seed=sample_seed(digest, timestamp),
                        triplet="base"
                        if recipe["feature_mode"] == "official-base"
                        else True,
                    )
                elif recipe["feature_mode"] in ("official", "official-base"):
                    from .official_window import official_window

                    batch = official_window(
                        restored, maps, timestamp, recipe["modes"], triplet=False
                    )
                else:
                    batch = _window(restored, map_path, timestamp, recipe["modes"])
            except ValueError as exc:
                if not skippable_window_error(exc, recipe["feature_mode"]):
                    raise
                failures.append(
                    {"timestamp_us": timestamp, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            is_triplet = (
                recipe["feature_mode"] in ("official", "official-base")
                and split == "train"
            )
            filename = (
                f"{len(entries):06d}.npz" if is_triplet else f"{len(entries):06d}.pt"
            )
            file = stage / filename
            if is_triplet:
                import numpy as np

                np.savez_compressed(
                    file, **{k: v.detach().cpu().numpy() for k, v in batch.items()}
                )
            else:
                with file.open("xb") as f:
                    torch.save({k: v.detach().cpu() for k, v in batch.items()}, f)
            entries.append(
                {
                    "path": filename,
                    "sha256": _file_sha256(file),
                    "timestamp_us": timestamp,
                }
            )
        if not entries:
            detail = failures[0]["error"] if failures else "no eligible timestamps"
            raise UnusableLogError(
                f"no valid windows for {record['source_name']}: {detail}",
                failures=failures,
                attempted=len(timestamps),
            )
        if len(failures) / len(timestamps) > recipe["max_failure_fraction"]:
            raise UnusableLogError(
                f"too many failed windows for {record['source_name']}",
                failures=failures,
                attempted=len(timestamps),
            )
        payload = {
            "format": (
                "pluto-official-base-v1"
                if recipe["feature_mode"] == "official-base"
                else "pluto-triplet-v1"
            )
            if recipe["feature_mode"] in ("official", "official-base")
            and split == "train"
            else "pluto-batches-v1",
            "split": split,
            "entries"
            if recipe["feature_mode"] in ("official", "official-base")
            and split == "train"
            else "batches": entries,
            "provenance": {
                "kind": "compact-nuplan-official-feature-v1"
                if recipe["feature_mode"] in ("official", "official-base")
                else "compact-nuplan-heuristic-pool-v1",
                "split": split,
                "source_sha256": digest,
                "source_name": record["source_name"],
                "recipe_sha256": recipe_hash,
                "map_version": map_version,
                "map_sha256": map_hash,
                "modes": recipe["modes"],
                "future_samples": 80,
                "source_anchors": total_anchors,
                "history_future_candidates": eligible_candidates,
                "attempted": len(timestamps),
                "failures": failures,
                "limitations": "heuristic features; no official builder or causal-view parity",
            },
        }
        _atomic_json(stage / "manifest.json", payload)
        _verify_shard(stage, record, recipe_hash)
        os.rename(stage, target)
    return _verify_shard(target, record, recipe_hash)


def build_pool(
    pool,
    maps,
    splitter,
    output,
    *,
    max_logs=0,
    max_anchors_per_log=0,
    reserve_gib=10.0,
    modes=12,
    max_failure_fraction=0.05,
    train_sources=None,
    validation_sources=None,
    max_log_seconds=0,
    cpu_threads=1,
    feature_mode="heuristic",
    official_source=None,
    anchor_hz=None,
    anchor_selection="first",
    skip_unusable_train_logs=False,
    target_train_samples=0,
):
    """Create split-isolated train and validation manifests; restart verifies each shard."""
    if (
        max_logs < 0
        or max_anchors_per_log < 0
        or reserve_gib < 1
        or modes < 2
        or max_log_seconds < 0
        or cpu_threads < 1
        or target_train_samples < 0
    ):
        raise ValueError("invalid resource or model limits")
    cap_anchors([], 0, anchor_selection)
    if anchor_hz is not None:
        select_anchor_rate([], anchor_hz)
    if not 0 <= max_failure_fraction < 1:
        raise ValueError("invalid failure fraction")
    if feature_mode not in ("heuristic", "official", "official-base"):
        raise ValueError("invalid feature mode")
    if feature_mode == "official" and max_logs == 0 and max_anchors_per_log == 0:
        raise ValueError(
            "unbounded fixed-view official extraction is disabled until full storage and augmentation readiness are verified"
        )
    official_commit = None
    upstream_identity = None
    if feature_mode in ("official", "official-base"):
        import subprocess
        import importlib.util

        if official_source is None:
            raise ValueError("official source checkout required")
        official_path = Path(official_source).resolve(strict=True)
        spec = importlib.util.find_spec("src.feature_builders.pluto_feature_builder")
        if (
            spec is None
            or spec.origin is None
            or not Path(spec.origin).resolve().is_relative_to(official_path)
        ):
            raise ValueError("imported official source does not match checkout")
        official_commit = subprocess.check_output(
            ["git", "-C", str(official_path), "rev-parse", "HEAD"], text=True
        ).strip()
        if (
            official_commit != "b9964b649c660f1f4a971d614c66f5992e24c18a"
            or subprocess.check_output(
                ["git", "-C", str(official_path), "status", "--porcelain"], text=True
            ).strip()
        ):
            raise ValueError("official source checkout must be clean and pinned")
        from .runtime_identity import official_runtime_identity

        upstream_identity = official_runtime_identity()
        if Path(upstream_identity["official"]["root"]) != official_path:
            raise ValueError("official augmentation import does not match checkout")
    pool = Path(pool).resolve(strict=True)
    maps = Path(maps).resolve(strict=True)
    splitter = Path(splitter).resolve(strict=True)
    root = Path(output).resolve()
    records = inventory(pool, splitter)
    if (train_sources is None) != (validation_sources is None):
        raise ValueError("provide both train and validation source selections")
    if train_sources is not None:
        selected = {"train": set(train_sources), "validation": set(validation_sources)}
        if not all(selected.values()) or selected["train"] & selected["validation"]:
            raise ValueError("source selections must be nonempty and disjoint")
        found = {
            split: {r["digest"] for r in records if r["split"] == split}
            for split in selected
        }
        if any(not selected[split] <= found[split] for split in selected):
            raise ValueError("source selection is absent or belongs to the wrong split")
        records = [r for r in records if r["digest"] in selected[r["split"]]]
        ranking = {
            "train": {v: i for i, v in enumerate(train_sources)},
            "validation": {v: i for i, v in enumerate(validation_sources)},
        }
        records.sort(
            key=lambda r: (r["split"] != "validation", ranking[r["split"]][r["digest"]])
        )
    if max_logs:
        # Apply to each split so bounded pilots include held-out data.
        records = [
            r
            for s in ("train", "validation")
            for r in [x for x in records if x["split"] == s][:max_logs]
        ]
    if {r["split"] for r in records} != {"train", "validation"}:
        raise ValueError("both train and validation sources are required")
    map_files = sorted(maps.glob("*/*/map.gpkg"))
    if not map_files:
        raise ValueError("no maps found")
    map_hashes = {str(path.relative_to(maps)): _file_sha256(path) for path in map_files}
    code = {
        name: _file_sha256(Path(__file__).parent / name)
        for name in (
            "compact_pool.py",
            "prepare.py",
            "nuplan_ego.py",
            "nuplan_actors.py",
            "nuplan_map.py",
            "causal_features.py",
            "official_window.py",
            "official_preparation.py",
            "official_adapter.py",
            "official_store.py",
            "runtime_identity.py",
            "data.py",
        )
    }
    recipe = {
        "version": 1,
        "pool": str(pool),
        "maps": str(maps),
        "map_sha256": map_hashes,
        "splitter_sha256": _file_sha256(splitter),
        "sources": records,
        "max_logs_per_split": max_logs,
        "max_anchors_per_log": max_anchors_per_log,
        "anchor_hz": anchor_hz,
        "anchor_selection": anchor_selection,
        "skip_unusable_train_logs": skip_unusable_train_logs,
        "target_train_samples": target_train_samples,
        "reserve_bytes": int(reserve_gib * 1024**3),
        "modes": modes,
        "max_failure_fraction": max_failure_fraction,
        "max_log_seconds": max_log_seconds,
        "cpu_threads": cpu_threads,
        "feature_mode": feature_mode,
        "official_commit": official_commit,
        "upstream_identity": upstream_identity,
        "code_sha256": code,
    }
    recipe_hash = hashlib.sha256(
        json.dumps(recipe, sort_keys=True).encode()
    ).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cpu_threads)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = root / "job.json"
        if job.exists() and json.loads(job.read_text()) != recipe:
            raise ValueError("existing job recipe or inventory changed")
        if not job.exists():
            if any(p.name != ".lock" for p in root.iterdir()):
                raise FileExistsError("refusing nonempty unrelated output")
            _atomic_json(job, recipe)
        combined = {"train": [], "validation": []}
        excluded = {"train": [], "validation": []}
        accepted = {"train": [], "validation": []}
        unused = {"train": [], "validation": []}
        started = time.monotonic()
        for item in records:
            if (
                item["split"] == "train"
                and target_train_samples
                and len(combined["train"]) >= target_train_samples
            ):
                unused["train"].append(item["digest"])
                continue
            rejected_path = root / "rejected" / (item["digest"] + ".json")
            if rejected_path.exists():
                rejection = json.loads(rejected_path.read_text())
                if rejection.get("recipe_sha256") != recipe_hash:
                    raise ValueError("rejected log recipe changed")
                excluded[item["split"]].append(rejection)
                continue
            try:
                data = prepare_log(item, pool, maps, root, recipe, recipe_hash)
            except UnusableLogError as exc:
                if not skip_unusable_train_logs or item["split"] != "train":
                    raise
                rejection = {
                    "source_sha256": item["digest"],
                    "source_name": item["source_name"],
                    "reason": str(exc),
                    "attempted": exc.attempted,
                    "failures": exc.failures,
                    "recipe_sha256": recipe_hash,
                }
                rejected_path.parent.mkdir(exist_ok=True)
                _atomic_json(rejected_path, rejection)
                excluded[item["split"]].append(rejection)
                print(
                    json.dumps({"excluded": item["source_name"], "reason": str(exc)}),
                    flush=True,
                )
                continue
            accepted[item["split"]].append(item["digest"])
            for path, digest in data.entries:
                combined[item["split"]].append(
                    {"path": str(path.relative_to(root)), "sha256": digest}
                )
            print(
                json.dumps(
                    {
                        "log": item["source_name"],
                        "split": item["split"],
                        "samples": len(data),
                        "elapsed_seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
        if target_train_samples and len(combined["train"]) < target_train_samples:
            raise ValueError(
                f"training target not reached: {len(combined['train'])}/{target_train_samples}; all source outcomes retained for audit"
            )
        for split in ("train", "validation"):
            dest = root / f"{split}.json"
            result = {
                "format": (
                    "pluto-official-base-v1"
                    if feature_mode == "official-base"
                    else "pluto-triplet-v1"
                )
                if feature_mode in ("official", "official-base") and split == "train"
                else "pluto-batches-v1",
                "split": split,
                "entries"
                if feature_mode in ("official", "official-base") and split == "train"
                else "batches": combined[split],
                "provenance": {
                    "kind": "compact-nuplan-official-feature-v1"
                    if feature_mode in ("official", "official-base")
                    else "compact-nuplan-heuristic-pool-v1",
                    "split": split,
                    "official_commit": official_commit,
                    "fixed_augmentation_views": feature_mode == "official"
                    and split == "train",
                    "selection_limits": {
                        "max_logs_per_split": max_logs,
                        "max_anchors_per_log": max_anchors_per_log,
                        "explicit_source_selection": train_sources is not None,
                    },
                    "source_sha256s": accepted[split],
                    "excluded_sources": excluded[split],
                    "unused_source_sha256s": unused[split],
                    "target_train_samples": target_train_samples,
                    "recipe_sha256": recipe_hash,
                    "modes": modes,
                    "future_samples": 80,
                    "anchor_hz": anchor_hz,
                    "anchor_selection": anchor_selection,
                    "split_verified": True,
                    "map_verified": True,
                    "causal_labels_validated": feature_mode
                    in ("official", "official-base"),
                    "reference_builder_validated": feature_mode
                    in ("official", "official-base"),
                    "limitations": "fixed offline augmentation views; local model and objective are not official-parity"
                    if feature_mode == "official"
                    else "official base features with regenerated augmentation; local model and objective are not official-parity"
                    if feature_mode == "official-base"
                    else "heuristic features; no official builder or causal-view parity",
                },
            }
            pending = dest.with_suffix(".pending")
            _atomic_json(pending, result)
            if feature_mode in ("official", "official-base") and split == "train":
                from .official_store import TripletDataset

                verified = TripletDataset(pending, expected_format=result["format"])
                verified.verify()
            else:
                BatchManifest(pending)
            os.replace(pending, dest)
    return {
        "train": str(root / "train.json"),
        "validation": str(root / "validation.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "maps", "splitter", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument(
        "--max-logs", type=int, required=True, help="per split; 0 selects all"
    )
    parser.add_argument(
        "--max-anchors-per-log", type=int, required=True, help="0 selects all"
    )
    parser.add_argument(
        "--anchor-hz",
        type=float,
        default=None,
        help="approximate scene rate; original trajectory resolution is unchanged",
    )
    parser.add_argument(
        "--anchor-selection", choices=("first", "uniform"), default="first"
    )
    parser.add_argument(
        "--skip-unusable-train-logs",
        action="store_true",
        help="record unusable train logs and continue; validation remains strict",
    )
    parser.add_argument(
        "--target-train-samples",
        type=int,
        default=0,
        help="stop after reaching this target at a log boundary; 0 disables",
    )
    parser.add_argument("--reserve-gib", type=float, default=10)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument(
        "--feature-mode",
        choices=("heuristic", "official", "official-base"),
        default="heuristic",
    )
    parser.add_argument(
        "--official-source", help="clean pinned official checkout for offline features"
    )
    parser.add_argument(
        "--max-log-seconds", type=float, default=0, help="0 disables deadline"
    )
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--max-failure-fraction", type=float, default=0.05)
    parser.add_argument(
        "--train-sources", type=Path, help="JSON array of source hashes"
    )
    parser.add_argument(
        "--validation-sources", type=Path, help="JSON array of source hashes"
    )
    args = vars(parser.parse_args())
    for name in ("train_sources", "validation_sources"):
        if args[name] is not None:
            values = json.loads(args[name].read_text())
            if not isinstance(values, list) or not all(
                isinstance(v, str) for v in values
            ):
                parser.error(f"{name} must be a JSON array of hashes")
            args[name] = values
    print(json.dumps(build_pool(**args)))


if __name__ == "__main__":
    main()
