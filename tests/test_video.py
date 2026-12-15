import hashlib
import json
import shutil

import pytest
import torch

from pluto.model import Pluto, PlutoConfig
from pluto.prepare import write_batch_manifest
from pluto.synthetic import sample_batch
from pluto.video import load_video_scenes, render_videos


def make_scenes(tmp_path):
    clips = []
    for clip_index, name in enumerate(("lane_following", "turn", "lateral_shift")):
        directory = tmp_path / name
        manifest = write_batch_manifest(sample_batch(1, 4), directory, "validation", {})
        payload = json.loads(manifest.read_text())
        stamps = [1000000 + i * 200000 for i in range(50)]
        payload["batches"] = []
        for i, stamp in enumerate(stamps):
            frame = sample_batch(1, 4)
            frame["target"][0, 0, 0] = clip_index * 100 + i
            file = directory / f"frame-{i}.pt"
            torch.save(frame, file)
            payload["batches"].append(
                {
                    "path": file.name,
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "timestamp_us": stamp,
                }
            )
        payload["provenance"] = {
            "source_sha256": name,
            "timestamps_us": stamps,
            "window_provenance": [{"timestamp_us": stamp} for stamp in stamps],
        }
        manifest.write_text(json.dumps(payload))
        clips.append({"id": name, "manifest": f"{name}/manifest.json"})
    path = tmp_path / "videos.json"
    path.write_text(json.dumps({"version": 1, "fps": 5, "clips": clips}))
    return path


def test_video_manifest_rejects_training_overlap_and_bad_timing(tmp_path):
    path = make_scenes(tmp_path)
    assert len(load_video_scenes(path, "train")) == 3
    with pytest.raises(ValueError, match="separate"):
        load_video_scenes(path, {"different", "turn"})
    with pytest.raises(ValueError, match="separate"):
        load_video_scenes(path, "turn")
    record_path = tmp_path / "turn/manifest.json"
    obj = json.loads(record_path.read_text())
    obj["provenance"]["timestamps_us"][1] += 500000
    record_path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="timestamps"):
        load_video_scenes(path)

    obj["provenance"]["timestamps_us"][1] -= 500000
    obj["batches"][0], obj["batches"][1] = obj["batches"][1], obj["batches"][0]
    record_path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="frame identity"):
        load_video_scenes(path)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg unavailable")
def test_actual_video_render_preserves_rng_and_mode(tmp_path):
    pytest.importorskip("matplotlib")
    path = make_scenes(tmp_path)
    model = Pluto(
        PlutoConfig(
            dim=16, heads=4, encoder_layers=1, decoder_layers=1, modes=3, future_steps=4
        )
    ).train()
    before = torch.get_rng_state().clone()
    clips = [
        (name, data, timestamps[:2])
        for name, data, timestamps in load_video_scenes(path)
    ]
    output = render_videos(model, clips, tmp_path, "cpu", 1)
    assert len(output) == 3 and all(p.stat().st_size > 100 for p in output)
    assert model.training and torch.equal(before, torch.get_rng_state())


def test_video_failure_replayed_on_final_epoch_resume(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from pluto.train import run_training

    data = write_batch_manifest(
        sample_batch(1, 4), tmp_path / "train", "train", {"source_sha256": "train"}
    )
    scenes = make_scenes(tmp_path / "scenes")
    uri = "sqlite:///" + str(tmp_path / "mlflow.db")

    def fail(*args, **kwargs):
        raise RuntimeError("render failed")

    monkeypatch.setattr("pluto.video.render_videos", fail)
    with pytest.raises(RuntimeError, match="render failed"):
        run_training(
            tmp_path / "run",
            epochs=1,
            manifest=data,
            tracking_uri=uri,
            video_scenes=scenes,
        )
    state = torch.load(tmp_path / "run/checkpoint.pt", weights_only=False)
    assert state["epoch"] == 1 and state["video_pending"]
    failed = mlflow.tracking.MlflowClient(tracking_uri=uri).get_run(state["run_id"])
    assert failed.info.status == "FAILED"

    def succeed(model, clips, output, device, epoch):
        paths = []
        for name, _, _ in clips:
            path = tmp_path / f"{name}.mp4"
            path.write_bytes(b"video")
            paths.append(path)
        return paths

    monkeypatch.setattr("pluto.video.render_videos", succeed)
    run_training(
        tmp_path / "run",
        epochs=1,
        manifest=data,
        tracking_uri=uri,
        video_scenes=scenes,
        resume=True,
    )
    state = torch.load(tmp_path / "run/checkpoint.pt", weights_only=False)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    assert not state["video_pending"]
    assert (
        len(client.list_artifacts(state["run_id"], "epochs/epoch_001/bev_videos")) == 3
    )
    assert client.get_run(state["run_id"]).info.status == "FINISHED"


def test_validation_metric_and_overlap_check(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from pluto.train import run_training

    batch = sample_batch(1, 4)
    train = write_batch_manifest(
        batch, tmp_path / "train-data", "train", {"source_sha256": "train"}
    )
    validation = write_batch_manifest(
        batch, tmp_path / "val-data", "validation", {"source_sha256": "val"}
    )
    uri = "sqlite:///" + str(tmp_path / "mlflow.db")
    result = run_training(
        tmp_path / "run",
        epochs=1,
        manifest=train,
        validation_manifest=validation,
        tracking_uri=uri,
    )
    state = torch.load(result, weights_only=False)
    run = mlflow.tracking.MlflowClient(tracking_uri=uri).get_run(state["run_id"])
    assert run.data.metrics["validation/selected_ade_m"] >= 0
    duplicate = write_batch_manifest(
        batch, tmp_path / "duplicate", "validation", {"source_sha256": "train"}
    )
    with pytest.raises(ValueError, match="overlap"):
        run_training(
            tmp_path / "bad", epochs=1, manifest=train, validation_manifest=duplicate
        )


def test_video_manifest_rejects_prebatched_frames(tmp_path):
    path = make_scenes(tmp_path)
    record = tmp_path / "turn/manifest.json"
    obj = json.loads(record.read_text())
    batched = record.parent / "batch-two.pt"
    torch.save(sample_batch(2, 4), batched)
    obj["batches"][0]["path"] = batched.name
    obj["batches"][0]["sha256"] = hashlib.sha256(batched.read_bytes()).hexdigest()
    record.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="exactly one"):
        load_video_scenes(path)


def test_repeated_tensor_frames_are_rejected(tmp_path):
    path = make_scenes(tmp_path)
    record = tmp_path / "turn" / "manifest.json"
    obj = json.loads(record.read_text())
    obj["batches"][1]["path"] = obj["batches"][0]["path"]
    obj["batches"][1]["sha256"] = obj["batches"][0]["sha256"]
    record.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="duplicate video frames"):
        load_video_scenes(path)


def test_reencoded_duplicate_scene_is_rejected(tmp_path):
    path = make_scenes(tmp_path)
    record = tmp_path / "turn" / "manifest.json"
    obj = json.loads(record.read_text())
    original = torch.load(record.parent / obj["batches"][0]["path"], weights_only=True)
    duplicate = record.parent / "reencoded.pt"
    torch.save(original, duplicate)
    obj["batches"][1]["path"] = duplicate.name
    obj["batches"][1]["sha256"] = hashlib.sha256(duplicate.read_bytes()).hexdigest()
    record.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="duplicate video frames"):
        load_video_scenes(path)


def test_validation_logs_reference_and_fallback_metrics(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from pluto.train import run_training

    train = write_batch_manifest(
        sample_batch(1, 4), tmp_path / "train", "train", {"source_sha256": "train"}
    )
    validation_batch = sample_batch(2, 4)
    validation_batch["reference_mask"][1] = False
    val = write_batch_manifest(
        validation_batch, tmp_path / "val", "validation", {"source_sha256": "val"}
    )
    uri = "sqlite:///" + str(tmp_path / "metrics.db")
    checkpoint = run_training(
        tmp_path / "run",
        epochs=1,
        manifest=train,
        validation_manifest=val,
        tracking_uri=uri,
    )
    state = torch.load(checkpoint, weights_only=False)
    metrics = (
        mlflow.tracking.MlflowClient(tracking_uri=uri)
        .get_run(state["run_id"])
        .data.metrics
    )
    assert metrics["validation/with_reference_points"] > 0
    assert metrics["validation/fallback_points"] > 0
    assert metrics["validation/with_reference_ade_m"] >= 0
    assert metrics["validation/fallback_ade_m"] >= 0


def test_render_actor_inputs_use_current_validity_and_shape():
    from pluto.video import current_actor_render_data

    batch = sample_batch(1, 4)
    batch["agent_mask"][:, 1] = False
    batch["agent_current_valid"] = torch.tensor([[True, True, False]])
    batch["agent_current_shape"] = torch.tensor([[[2.0, 4.0], [2.1, 4.2], [1.0, 2.0]]])
    active, shapes = current_actor_render_data(batch)
    assert active.tolist() == [True, True, False]
    torch.testing.assert_close(torch.from_numpy(shapes[1]), torch.tensor([2.1, 4.2]))
