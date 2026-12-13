import pytest

from pluto.provenance import source_identities


def test_source_identity_accepts_single_or_pool_and_rejects_ambiguity():
    assert source_identities({"source_sha256": "a"}) == {"a"}
    assert source_identities({"source_sha256s": ["a", "b"]}) == {"a", "b"}
    for value in (
        {},
        {"source_sha256s": []},
        {"source_sha256s": ["a", "a"]},
        {"source_sha256": "a", "source_sha256s": ["b"]},
    ):
        with pytest.raises(ValueError):
            source_identities(value)


def test_multi_source_training_rejects_any_validation_overlap(tmp_path):
    from pluto.prepare import write_batch_manifest
    from pluto.synthetic import sample_batch
    from pluto.train import run_training

    batch = sample_batch(1, 4)
    training = write_batch_manifest(
        batch, tmp_path / "train", "train", {"source_sha256s": ["a", "b"]}
    )
    validation = write_batch_manifest(
        batch, tmp_path / "validation", "validation", {"source_sha256s": ["c", "b"]}
    )
    with pytest.raises(ValueError, match="overlap"):
        run_training(
            tmp_path / "run",
            epochs=1,
            manifest=training,
            validation_manifest=validation,
        )
