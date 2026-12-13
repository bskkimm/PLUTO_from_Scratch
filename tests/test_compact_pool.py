import hashlib
import json
import sqlite3
import sys
import types

import pytest
import torch

from pluto import compact_pool
from pluto.dataset import BatchManifest


def setup_pool(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    (pool / "receipts").mkdir(parents=True)
    mapping = {}
    for split, name, digest in (
        ("train", "train-log", "a" * 64),
        ("validation", "val-log", "b" * 64),
    ):
        d = pool / digest
        d.mkdir()
        (d / "manifest.json").write_text(
            json.dumps({"source_name": f"{name}.db", "source_sha256": digest})
        )
        (d / "manifest.sha256").write_text(
            hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest()
        )
        (pool / "receipts" / f"{name}.json").write_text(
            json.dumps(
                {"source": f"/missing/{name}.db", "split": split, "sha256": digest}
            )
        )
        mapping[digest] = name
    splitter = tmp_path / "splits.yaml"
    splitter.write_text("log_splits:\n  train: [train-log]\n  val: [val-log]\n")
    maps = tmp_path / "maps"
    (maps / "test-city" / "1").mkdir(parents=True)
    (maps / "test-city" / "1" / "map.gpkg").write_bytes(b"map")
    parquet = types.ModuleType("pyarrow.parquet")

    class Table:
        def column(self, _):
            return self

        def to_pylist(self):
            return [20_000_000, 20_200_000, 20_400_000]

    parquet.read_table = lambda *args, **kwargs: Table()
    arrow = types.ModuleType("pyarrow")
    arrow.parquet = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", arrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    compact = types.ModuleType("plantf.data.compact_nuplan")
    calls = []

    def restore(dataset, destination):
        calls.append(dataset.name)
        with sqlite3.connect(destination) as db:
            db.execute("CREATE TABLE ego_pose (timestamp INTEGER)")
            db.executemany("INSERT INTO ego_pose VALUES (?)", [(0,), (100_000_000,)])
            db.execute("CREATE TABLE log (logfile TEXT, map_version TEXT)")
            db.execute(
                "INSERT INTO log VALUES (?, ?)", (mapping[dataset.name], "test-city")
            )

    compact.restore_compact = restore
    monkeypatch.setitem(sys.modules, "plantf", types.ModuleType("plantf"))
    monkeypatch.setitem(sys.modules, "plantf.data", types.ModuleType("plantf.data"))
    monkeypatch.setitem(sys.modules, "plantf.data.compact_nuplan", compact)
    monkeypatch.setattr(
        compact_pool,
        "_window",
        lambda db, path, timestamp, modes: {"target": torch.tensor([timestamp])},
    )
    return pool, maps, splitter, calls


def test_pool_creates_split_manifests_and_resumes_without_reconstruction(
    tmp_path, monkeypatch
):
    pool, maps, splitter, calls = setup_pool(tmp_path, monkeypatch)
    output = tmp_path / "out"
    result = compact_pool.build_pool(
        pool, maps, splitter, output, max_logs=1, max_anchors_per_log=2
    )
    assert len(calls) == 2
    train, validation = (
        BatchManifest(result["train"]),
        BatchManifest(result["validation"]),
    )
    assert len(train) == len(validation) == 2
    assert train.provenance["source_sha256s"] == ["a" * 64]
    assert validation.provenance["source_sha256s"] == ["b" * 64]
    compact_pool.build_pool(
        pool, maps, splitter, output, max_logs=1, max_anchors_per_log=2
    )
    assert len(calls) == 2
    with pytest.raises(ValueError, match="recipe"):
        compact_pool.build_pool(
            pool, maps, splitter, output, max_logs=1, max_anchors_per_log=3
        )
    (maps / "test-city" / "1" / "map.gpkg").write_bytes(b"changed-map")
    with pytest.raises(ValueError, match="recipe"):
        compact_pool.build_pool(
            pool, maps, splitter, output, max_logs=1, max_anchors_per_log=2
        )


def test_pool_rejects_wrong_split_and_wrong_map_without_publishing(
    tmp_path, monkeypatch
):
    pool, maps, splitter, _ = setup_pool(tmp_path, monkeypatch)
    wrong = pool / "receipts" / "val-log.json"
    value = json.loads(wrong.read_text())
    value["split"] = "train"
    wrong.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="official"):
        compact_pool.build_pool(pool, maps, splitter, tmp_path / "out", max_logs=1)
    value["split"] = "validation"
    wrong.write_text(json.dumps(value))
    (maps / "test-city" / "1" / "map.gpkg").unlink()
    with pytest.raises(ValueError, match="maps found"):
        compact_pool.build_pool(pool, maps, splitter, tmp_path / "out2", max_logs=1)
    assert not (tmp_path / "out2" / "train.json").exists()


def test_pool_checks_capacity_and_rejects_excess_failed_windows(tmp_path, monkeypatch):
    pool, maps, splitter, _ = setup_pool(tmp_path, monkeypatch)
    monkeypatch.setattr(
        compact_pool.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=0)
    )
    with pytest.raises(RuntimeError, match="space"):
        compact_pool.build_pool(pool, maps, splitter, tmp_path / "space", max_logs=1)
    monkeypatch.undo()
    pool, maps, splitter, _ = setup_pool(tmp_path / "second", monkeypatch)

    def bad_window(db, path, timestamp, modes):
        if timestamp == 20_000_000:
            raise ValueError("not enough history")
        return {"target": torch.tensor([timestamp])}

    monkeypatch.setattr(compact_pool, "_window", bad_window)
    with pytest.raises(ValueError, match="too many"):
        compact_pool.build_pool(pool, maps, splitter, tmp_path / "failures", max_logs=1)
    assert not (tmp_path / "failures" / "train.json").exists()


def test_two_hz_sampling_uses_nearest_existing_anchors_without_duplicates():
    times = [0, 200_000, 400_000, 600_000, 800_000, 1_000_000]
    assert compact_pool.select_anchor_rate(times, 2) == [0, 400_000, 1_000_000]
    assert compact_pool.select_anchor_rate([0, 2_000_000], 2) == [0, 2_000_000]
    with pytest.raises(ValueError):
        compact_pool.select_anchor_rate(times, 0)


def test_pool_records_scene_rate_and_samples_without_changing_windows(
    tmp_path, monkeypatch
):
    pool, maps, splitter, _ = setup_pool(tmp_path, monkeypatch)
    result = compact_pool.build_pool(
        pool, maps, splitter, tmp_path / "out", max_logs=1, anchor_hz=2
    )
    data = BatchManifest(result["train"])
    assert len(data) == 1
    assert data.provenance["anchor_hz"] == 2
    import io

    assert (
        torch.load(io.BytesIO(data._bytes(0)), weights_only=True)["target"].item()
        == 20_000_000
    )
    with pytest.raises(ValueError, match="recipe"):
        compact_pool.build_pool(
            pool, maps, splitter, tmp_path / "out", max_logs=1, anchor_hz=3
        )


def test_uniform_cap_covers_log_and_is_deterministic():
    assert compact_pool.cap_anchors(list(range(11)), 3, "uniform") == [0, 5, 10]
    assert compact_pool.cap_anchors(list(range(4)), 10, "uniform") == list(range(4))
    assert compact_pool.cap_anchors(list(range(5)), 2, "first") == [0, 1]
    with pytest.raises(ValueError):
        compact_pool.cap_anchors([1], 1, "unknown")


def test_pool_quarantines_only_known_unusable_training_logs_and_reports_them(
    tmp_path, monkeypatch
):
    pool, maps, splitter, _ = setup_pool(tmp_path, monkeypatch)
    digest = "c" * 64
    source = pool / digest
    source.mkdir()
    (source / "manifest.json").write_text(
        json.dumps({"source_name": "bad-log.db", "source_sha256": digest})
    )
    (source / "manifest.sha256").write_text(
        hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
    )
    (pool / "receipts" / "bad-log.json").write_text(
        json.dumps({"source": "bad-log.db", "split": "train", "sha256": digest})
    )
    splitter.write_text(
        "log_splits:\n  train: [train-log, bad-log]\n  val: [val-log]\n"
    )
    original = compact_pool.prepare_log

    def prepare(record, *args):
        if record["digest"] == digest:
            raise compact_pool.UnusableLogError("no valid windows")
        return original(record, *args)

    monkeypatch.setattr(compact_pool, "prepare_log", prepare)
    result = compact_pool.build_pool(
        pool,
        maps,
        splitter,
        tmp_path / "out",
        max_anchors_per_log=2,
        skip_unusable_train_logs=True,
    )
    train = BatchManifest(result["train"])
    assert train.provenance["source_sha256s"] == ["a" * 64]
    assert train.provenance["excluded_sources"][0]["source_sha256"] == digest
    assert len(train) == 2


def test_target_stops_after_a_complete_log_and_reports_unused_sources(
    tmp_path, monkeypatch
):
    pool, maps, splitter, _ = setup_pool(tmp_path, monkeypatch)
    digest = "c" * 64
    source = pool / digest
    source.mkdir()
    (source / "manifest.json").write_text(
        json.dumps({"source_name": "extra-log.db", "source_sha256": digest})
    )
    (source / "manifest.sha256").write_text(
        hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
    )
    (pool / "receipts" / "extra-log.json").write_text(
        json.dumps({"source": "extra-log.db", "split": "train", "sha256": digest})
    )
    splitter.write_text(
        "log_splits:\n  train: [train-log, extra-log]\n  val: [val-log]\n"
    )
    result = compact_pool.build_pool(
        pool,
        maps,
        splitter,
        tmp_path / "out",
        max_anchors_per_log=2,
        target_train_samples=1,
        train_sources=["a" * 64, digest],
        validation_sources=["b" * 64],
    )
    data = BatchManifest(result["train"])
    assert len(data) == 2
    assert data.provenance["source_sha256s"] == ["a" * 64]
    assert data.provenance["unused_source_sha256s"] == [digest]


def test_quarantine_preserves_failed_scene_details(tmp_path, monkeypatch):
    pool, maps, splitter, _ = setup_pool(tmp_path, monkeypatch)
    original = compact_pool._window

    def failing(db, path, timestamp, modes):
        raise ValueError(f"invalid scene {timestamp}")

    monkeypatch.setattr(compact_pool, "_window", failing)
    with pytest.raises(compact_pool.UnusableLogError) as caught:
        compact_pool.build_pool(
            pool, maps, splitter, tmp_path / "out", max_logs=1, max_anchors_per_log=2
        )
    assert len(caught.value.failures) == 2
    assert caught.value.failures[0]["timestamp_us"] == 20_000_000
    assert "invalid scene" in caught.value.failures[0]["error"]
    monkeypatch.setattr(compact_pool, "_window", original)
