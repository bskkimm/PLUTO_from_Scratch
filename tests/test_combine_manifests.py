import hashlib
import json

import numpy as np
import pytest

from pluto.combine_manifests import combine_official_base
from pluto.official_store import TripletDataset


def create_pool(root, name, source, *, modes=12):
    folder = root / name
    folder.mkdir()
    data = folder / "item.npz"
    np.savez_compressed(data, value=np.array([len(name)]))
    manifest = folder / "train.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "pluto-official-base-v1",
                "entries": [
                    {
                        "path": data.name,
                        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                    }
                ],
                "provenance": {
                    "split": "train",
                    "kind": "compact-nuplan-official-feature-v1",
                    "source_sha256s": [source],
                    "official_commit": "a" * 40,
                    "modes": modes,
                    "future_samples": 80,
                    "anchor_hz": 2,
                    "anchor_selection": "uniform",
                    "fixed_augmentation_views": False,
                },
            }
        )
    )
    return manifest


def test_combine_keeps_sources_and_loads_both_scenes(tmp_path):
    a = create_pool(tmp_path, "one", "source-a")
    b = create_pool(tmp_path, "two", "source-b")
    out = combine_official_base([a, b], tmp_path / "combined.json", verify=True)
    data = TripletDataset(out, expected_format="pluto-official-base-v1")
    assert len(data) == 2 and {data[i]["value"].item() for i in range(2)} == {3}
    assert set(data.provenance["source_sha256s"]) == {"source-a", "source-b"}
    assert len(data.provenance["input_manifests"]) == 2
    with pytest.raises(FileExistsError):
        combine_official_base([a, b], out)


def test_reject_overlap_incompatible_and_outside_root(tmp_path):
    a = create_pool(tmp_path, "one", "same")
    b = create_pool(tmp_path, "two", "same")
    with pytest.raises(ValueError, match="overlap"):
        combine_official_base([a, b], tmp_path / "combined.json")
    obj = json.loads(b.read_text())
    obj["provenance"]["source_sha256s"] = ["distinct"]
    obj["provenance"]["modes"] = 3
    b.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="modes"):
        combine_official_base([a, b], tmp_path / "combined.json")
    with pytest.raises(ValueError, match="outside"):
        combine_official_base([a, b], tmp_path / "one" / "combined.json")


def test_combine_preserves_conservative_audit_and_default_rate(tmp_path):
    a = create_pool(tmp_path, "one", "source-a")
    b = create_pool(tmp_path, "two", "source-b")
    for path in (a, b):
        obj = json.loads(path.read_text())
        obj["provenance"]["anchor_hz"] = None
        obj["provenance"]["map_verified"] = True
        obj["provenance"]["split_verified"] = True
        obj["provenance"]["excluded_sources"] = [
            {"source_sha256": "excluded-" + path.parent.name, "reason": "invalid"}
        ]
        path.write_text(json.dumps(obj))
    out = combine_official_base([a, b], tmp_path / "combined.json")
    provenance = json.loads(out.read_text())["provenance"]
    assert provenance["anchor_hz"] is None
    assert provenance["map_verified"] and provenance["split_verified"]
    assert not provenance["causal_labels_validated"]
    assert len(provenance["excluded_sources"]) == 2
    assert all("input_manifest_sha256" in x for x in provenance["excluded_sources"])


def test_verify_rejects_corrupt_data_without_publishing(tmp_path):
    a = create_pool(tmp_path, "one", "source-a")
    b = create_pool(tmp_path, "two", "source-b")
    (b.parent / "item.npz").write_bytes(b"corrupt")
    out = tmp_path / "combined.json"
    with pytest.raises(ValueError, match="checksum"):
        combine_official_base([a, b], out, verify=True)
    assert not out.exists()


def test_combined_provenance_retains_each_input_sampling_limits(tmp_path):
    a = create_pool(tmp_path, "one", "source-a")
    b = create_pool(tmp_path, "two", "source-b")
    for i, path in enumerate((a, b)):
        obj = json.loads(path.read_text())
        obj["provenance"]["selection_limits"] = {"max_anchors_per_log": 100 + i}
        obj["provenance"]["unused_source_sha256s"] = [f"unused-{i}"]
        path.write_text(json.dumps(obj))
    out = combine_official_base([a, b], tmp_path / "combined.json")
    inputs = json.loads(out.read_text())["provenance"]["input_manifests"]
    assert [x["selection_limits"]["max_anchors_per_log"] for x in inputs] == [100, 101]
    assert [x["unused_source_sha256s"] for x in inputs] == [["unused-0"], ["unused-1"]]


def test_output_permissions_follow_umask(tmp_path):
    import os
    import stat

    a = create_pool(tmp_path, "one", "source-a")
    b = create_pool(tmp_path, "two", "source-b")
    old = os.umask(0o027)
    try:
        out = combine_official_base([a, b], tmp_path / "combined.json")
    finally:
        os.umask(old)
    assert stat.S_IMODE(out.stat().st_mode) == 0o640
