"""Bounded diagnostic bridge from the shared compact nuPlan format to PLUTO."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from .dataset import BatchManifest
from .prepare import prepare_nuplan


def prepare_compact_pilot(dataset, map_path, output, split, timestamps, modes=12):
    """Restore one verified compact log once and prepare explicit diagnostic windows.

    This uses the existing heuristic feature builder, not official PLUTO preprocessing.
    The compact archive and maps remain untouched. A published manifest is immutable;
    a partially completed directory has no top-level manifest and must not be trained.
    """
    import pyarrow.parquet as pq
    from plantf.data.compact_nuplan import restore_compact

    dataset = Path(dataset).resolve(strict=True)
    map_path = Path(map_path).resolve(strict=True)
    output = Path(output)
    timestamps = list(timestamps)
    if split not in ("train", "validation"):
        raise ValueError("split must be train or validation")
    if not 1 <= len(timestamps) <= 64 or len(set(timestamps)) != len(timestamps):
        raise ValueError("provide 1–64 unique timestamps")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing nonempty output")
    manifest = json.loads((dataset / "manifest.json").read_text())
    source = manifest["source_sha256"]
    if dataset.name != source:
        raise ValueError("compact dataset directory must match source SHA-256")
    available = set(
        pq.read_table(dataset / "anchors.parquet", columns=["timestamp_us"])
        .column("timestamp_us")
        .to_pylist()
    )
    if any(t not in available for t in timestamps):
        raise ValueError("timestamps must be 5 Hz compact anchors")
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    window_provenance = []
    with tempfile.TemporaryDirectory(prefix="pluto-compact-pilot-") as temporary:
        restored = Path(temporary) / "source.db"
        restore_compact(dataset, restored)
        restored_seconds = time.monotonic() - started
        for number, timestamp in enumerate(timestamps):
            directory = output / f"window_{number:03}"
            path = prepare_nuplan(
                restored, map_path, timestamp, directory, split, modes=modes
            )
            record = json.loads(path.read_text())
            batch = record["batches"][0]
            window_provenance.append(record["provenance"])
            entries.append(
                {
                    "path": f"{directory.name}/{batch['path']}",
                    "sha256": batch["sha256"],
                    "timestamp_us": timestamp,
                }
            )
    result = {
        "format": "pluto-batches-v1",
        "split": split,
        "batches": entries,
        "provenance": {
            "kind": "compact-nuplan-heuristic-pilot-v1",
            "source_sha256": source,
            "compact_manifest_sha256": hashlib.sha256(
                (dataset / "manifest.json").read_bytes()
            ).hexdigest(),
            "timestamps_us": timestamps,
            "window_provenance": window_provenance,
            "preprocessing_sha256": {
                name: hashlib.sha256(
                    (Path(__file__).parent / name).read_bytes()
                ).hexdigest()
                for name in (
                    "compact_pilot.py",
                    "prepare.py",
                    "nuplan_ego.py",
                    "nuplan_actors.py",
                    "nuplan_map.py",
                    "data.py",
                )
            },
            "modes": modes,
            "future_samples": 80,
            "limitations": "bounded diagnostic; heuristic features, no official parity",
        },
    }
    path = output / "manifest.json"
    temporary = output / ".manifest.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    BatchManifest(temporary)
    temporary.replace(path)
    return {
        "manifest": str(path),
        "windows": len(entries),
        "restore_seconds": restored_seconds,
        "elapsed_seconds": time.monotonic() - started,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=("train", "validation"), required=True)
    p.add_argument("--timestamp", action="append", type=int, required=True)
    p.add_argument("--modes", type=int, default=12)
    a = p.parse_args()
    print(
        json.dumps(
            prepare_compact_pilot(
                a.dataset, a.map, a.output, a.split, a.timestamp, a.modes
            )
        )
    )


if __name__ == "__main__":
    main()
