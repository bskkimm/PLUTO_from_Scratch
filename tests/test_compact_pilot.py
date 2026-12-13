import json
import sys
import types

import pytest
import torch

from pluto.compact_pilot import prepare_compact_pilot
from pluto.dataset import BatchManifest
from pluto.prepare import write_batch_manifest
from pluto.synthetic import sample_batch


def test_pilot_restores_once_and_publishes_checked_batches(tmp_path, monkeypatch):
    parquet = types.ModuleType("pyarrow.parquet")

    class AnchorTable:
        def column(self, name):
            assert name == "timestamp_us"
            return self

        def to_pylist(self):
            return [100, 200, 300]

    parquet.read_table = lambda *args, **kwargs: AnchorTable()
    arrow = types.ModuleType("pyarrow")
    arrow.parquet = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", arrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    digest = "a" * 64
    source = tmp_path / digest
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps({"source_sha256": digest}))
    map_path = tmp_path / "map.gpkg"
    map_path.write_bytes(b"map")
    calls = []
    compact = types.ModuleType("plantf.data.compact_nuplan")

    def restore(dataset, destination):
        calls.append((dataset, destination))
        destination.write_bytes(b"restored")

    compact.restore_compact = restore
    monkeypatch.setitem(sys.modules, "plantf", types.ModuleType("plantf"))
    monkeypatch.setitem(sys.modules, "plantf.data", types.ModuleType("plantf.data"))
    monkeypatch.setitem(sys.modules, "plantf.data.compact_nuplan", compact)

    def prepare(log, map_file, timestamp, output, split, modes):
        return write_batch_manifest(
            sample_batch(1, 80, seed=timestamp), output, split, {"modes": modes}
        )

    monkeypatch.setattr("pluto.compact_pilot.prepare_nuplan", prepare)
    result = prepare_compact_pilot(
        source, map_path, tmp_path / "output", "validation", [100, 200]
    )
    data = BatchManifest(result["manifest"])
    assert len(calls) == 1 and len(data) == 2
    assert data.provenance["window_provenance"] == [{"modes": 12}, {"modes": 12}]
    assert "prepare.py" in data.provenance["preprocessing_sha256"]
    assert torch.equal(data[0]["target"], sample_batch(1, 80, seed=100)["target"])
    with pytest.raises(FileExistsError):
        prepare_compact_pilot(
            source, map_path, tmp_path / "output", "validation", [100]
        )
    with pytest.raises(ValueError, match="anchors"):
        prepare_compact_pilot(source, map_path, tmp_path / "missing", "train", [999])
    assert not (tmp_path / "missing" / "manifest.json").exists()
