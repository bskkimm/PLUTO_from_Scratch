import pytest

from pluto.prepare import write_batch_manifest
from pluto.provenance import source_identities
from pluto.readiness import _indices, audit_training
from pluto.synthetic import sample_batch


def test_uniform_sample_indices_cover_endpoints():
    assert _indices(100, 4) == [0, 33, 66, 99]
    assert _indices(1, 64) == [0]


def test_unverified_heuristic_data_never_claims_full_readiness(tmp_path):
    batch = sample_batch(1, 4)
    train = write_batch_manifest(
        batch, tmp_path / "train", "train", {"source_sha256": "train"}
    )
    val = write_batch_manifest(
        batch, tmp_path / "val", "validation", {"source_sha256": "val"}
    )
    report = audit_training(train, val, sample_limit=1, require_cuda=False)
    assert not report["ready"]
    assert any("causal" in error for error in report["errors"])
    assert any("video" in error for error in report["errors"])


def test_source_provenance_requires_disjoint_identity():
    assert source_identities({"source_sha256s": ["a", "b"]}).isdisjoint(
        source_identities({"source_sha256": "c"})
    )
    with pytest.raises(ValueError):
        source_identities({"source_sha256s": ["a", "a"]})


def test_official_base_audit_reports_unverified_augmentation(tmp_path):
    import hashlib
    import json
    import numpy as np

    source = tmp_path / "base.npz"
    np.savez_compressed(source, **{"ego.history": np.zeros((2, 3))})
    manifest = tmp_path / "train.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "pluto-official-base-v1",
                "entries": [
                    {
                        "path": source.name,
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                ],
                "provenance": {"split": "train", "source_sha256": "train"},
            }
        )
    )
    val = write_batch_manifest(
        sample_batch(1, 4), tmp_path / "val", "validation", {"source_sha256": "val"}
    )
    report = audit_training(manifest, val, sample_limit=1, require_cuda=False)
    assert not report["ready"]
    assert any("augmentation" in error for error in report["errors"])
