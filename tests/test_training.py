import torch
from pluto.train import run_training


def test_epoch_resume_matches_uninterrupted(tmp_path):
    whole = tmp_path / "whole"
    split = tmp_path / "split"
    run_training(whole, epochs=3, seed=123)
    run_training(split, epochs=3, seed=123, stop_after=1)
    run_training(split, epochs=3, seed=123, resume=True)
    a = torch.load(whole / "checkpoint.pt", map_location="cpu", weights_only=False)
    b = torch.load(split / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert a["epoch"] == b["epoch"] == 3
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key]), key
    assert a["config"]["min_lr"] == 1e-6
    assert a["config"]["optimizer_policy"] == "official-module-decay-v1"
    assert a["scheduler"] == b["scheduler"]
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    assert len(a["optimizer"]["param_groups"]) == 2
    assert all(g["lr"] == 1e-6 for g in a["optimizer"]["param_groups"])
    for key, state in a["optimizer"]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, b["optimizer"]["state"][key][name])


def test_resume_rejects_changed_seed(tmp_path):
    run_training(tmp_path, epochs=2, seed=1, stop_after=1)
    try:
        run_training(tmp_path, epochs=2, seed=2, resume=True)
    except ValueError as e:
        assert "config" in str(e)
    else:
        raise AssertionError("expected incompatible config rejection")


def test_tiny_fixture_learns(tmp_path, capsys):
    import json

    run_training(tmp_path, epochs=5, seed=123)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[-1]["loss"] < rows[0]["loss"]


def test_cil_training_resume_matches_uninterrupted(tmp_path):
    a, b = tmp_path / "whole", tmp_path / "split"
    run_training(a, epochs=2, seed=17, cil=True)
    run_training(b, epochs=2, seed=17, cil=True, stop_after=1)
    run_training(b, epochs=2, seed=17, cil=True, resume=True)
    x = torch.load(a / "checkpoint.pt", map_location="cpu", weights_only=False)
    y = torch.load(b / "checkpoint.pt", map_location="cpu", weights_only=False)
    for key in x["model"]:
        assert torch.equal(x["model"][key], y["model"][key]), key


def test_cpu_bfloat16_training_and_resume(tmp_path):
    whole, resumed = tmp_path / "whole", tmp_path / "resumed"
    run_training(whole, epochs=2, precision="bf16")
    run_training(resumed, epochs=2, stop_after=1, precision="bf16")
    run_training(resumed, epochs=2, resume=True, precision="bf16")
    checkpoint = torch.load(
        resumed / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    baseline = torch.load(
        whole / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["epoch"] == 2
    assert checkpoint["config"]["precision"] == "bf16"
    assert "scaler" in checkpoint
    assert all(
        torch.equal(checkpoint["model"][key], baseline["model"][key])
        for key in baseline["model"]
    )


def test_unavailable_cuda_fails_clearly(tmp_path):
    import pytest

    if torch.cuda.is_available():
        pytest.skip("requires no CUDA")
    with pytest.raises(RuntimeError, match="CUDA"):
        run_training(tmp_path, epochs=1, device="cuda")
    assert not (tmp_path / "checkpoint.pt").exists()


def test_resume_rejects_changed_implementation_provenance(tmp_path):
    import pytest

    run_training(tmp_path, epochs=2, stop_after=1)
    checkpoint = tmp_path / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state["implementation_sha256"]["model.py"] = "0" * 64
    torch.save(state, checkpoint)
    previous = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="implementation"):
        run_training(tmp_path, epochs=2, resume=True)
    assert checkpoint.read_bytes() == previous


def test_deterministic_mode_is_recorded_in_checkpoint(tmp_path):
    from pluto.train import run_training

    before = torch.are_deterministic_algorithms_enabled()
    try:
        path = run_training(tmp_path / "deterministic", epochs=1, deterministic=True)
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["config"]["deterministic"] is True
    finally:
        torch.use_deterministic_algorithms(before)


def test_deterministic_mode_restores_caller_state_on_success_and_error(tmp_path):
    import pytest
    from pluto.train import run_training

    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        run_training(tmp_path / "ok", epochs=1, deterministic=True)
        assert not torch.are_deterministic_algorithms_enabled()
        with pytest.raises(ValueError):
            run_training(
                tmp_path / "bad", epochs=1, deterministic=True, collision_mode="bad"
            )
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.use_deterministic_algorithms(before)


def test_epoch_metrics_weight_incomplete_batches_by_scene_count():
    from pluto.train import weighted_epoch_mean

    assert weighted_epoch_mean([(1.0, 8), (10.0, 1)]) == 2.0
