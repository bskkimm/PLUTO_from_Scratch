"""Atomic numeric storage for offline official-feature triplet diagnostics."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_triplet(directory, triplet, provenance):
    """Write one compressed numeric-only triplet; never replace existing outputs."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / "triplet.npz"
    manifest = root / "manifest.json"
    if data_path.exists() or manifest.exists():
        raise FileExistsError("refusing existing triplet")
    if not isinstance(provenance, dict) or not all(
        isinstance(v, torch.Tensor) for v in triplet.values()
    ):
        raise ValueError("expected tensor triplet and provenance")
    data_tmp = root / ".triplet.tmp.npz"
    manifest_tmp = root / ".manifest.tmp"
    created_data = False
    try:
        np.savez_compressed(
            data_tmp, **{k: v.detach().cpu().numpy() for k, v in triplet.items()}
        )
        os.link(data_tmp, data_path)
        created_data = True
        record = {
            "format": "pluto-triplet-v1",
            "entries": [{"path": data_path.name, "sha256": _sha(data_path)}],
            "provenance": provenance,
        }
        manifest_tmp.write_text(json.dumps(record, indent=2) + "\n")
        os.link(manifest_tmp, manifest)
    except Exception:
        if created_data:
            data_path.unlink(missing_ok=True)
        raise
    finally:
        data_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
    return manifest


class TripletDataset(Dataset):
    """Load immutable numeric-only triplets with per-entry SHA checks."""

    def __init__(self, manifest, expected_format="pluto-triplet-v1"):
        self.path = Path(manifest).resolve(strict=True)
        raw = self.path.read_bytes()
        self.identity = hashlib.sha256(raw).hexdigest()
        obj = json.loads(raw)
        if obj.get("format") != expected_format or not obj.get("entries"):
            raise ValueError("invalid triplet manifest")
        self.format = expected_format
        self.provenance = obj.get("provenance", {})
        self.entries = []
        for entry in obj["entries"]:
            path = (self.path.parent / entry["path"]).resolve()
            digest = entry["sha256"]
            if not path.is_relative_to(self.path.parent) or len(digest) != 64:
                raise ValueError("invalid triplet entry")
            self.entries.append((path, digest))

    def verify(self):
        for path, digest in self.entries:
            if _sha(path) != digest:
                raise ValueError(f"triplet checksum mismatch: {path}")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        path, digest = self.entries[i]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("triplet checksum mismatch")
        import io

        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            result = {
                key: torch.from_numpy(np.array(data[key], copy=True))
                for key in data.files
            }
        if self.format == "pluto-triplet-v1" and (
            "contrast_valid" not in result
            or not all(
                any(k.startswith(prefix + ".") for k in result)
                for prefix in ("orig", "pos", "neg")
            )
        ):
            raise ValueError("triplet views incomplete")
        return result
