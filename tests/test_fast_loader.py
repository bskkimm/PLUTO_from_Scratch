import hashlib
import json

import pytest
import torch

from pluto.fast_loader import DeferredManifest, collate_prepared, make_loader
from pluto.synthetic import sample_batch


def _small_batch(seed, agents=3, maps=3, refs=2, statics=2, map_points=5, ref_points=6):
    data = sample_batch(1, 4, seed=seed)
    for key in ("agents", "agent_mask"):
        data[key] = data[key][:, :agents]
    for key in ("agent_target", "agent_target_mask"):
        data[key] = data[key][:, : agents - 1]
    for key in ("map", "map_mask"):
        data[key] = data[key][:, :maps, :map_points]
    for key in ("reference", "reference_mask"):
        data[key] = data[key][:, :refs, :ref_points]
    for key in ("static", "static_mask"):
        data[key] = data[key][:, :statics]
    return data


def _manifest(tmp_path, batches):
    entries = []
    for i, batch in enumerate(batches):
        path = tmp_path / f"{i}.pt"
        torch.save(batch, path)
        entries.append(
            {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"format": "pluto-batches-v1", "split": "train", "batches": entries})
    )
    return path


def test_collate_pads_variable_scene_dimensions_and_preserves_masks():
    small = _small_batch(
        1, agents=2, maps=1, refs=0, statics=0, map_points=3, ref_points=4
    )
    large = _small_batch(2)
    combined = collate_prepared([small, large])
    assert combined["agents"].shape == (2, 3, 5, 9)
    assert combined["agent_target"].shape == (2, 2, 4, 6)
    assert combined["map"].shape == (2, 3, 5, 10)
    assert combined["reference"].shape == (2, 2, 6, 6)
    assert not combined["reference_mask"][0].any()
    assert not combined["agent_mask"][0, 2].any()
    assert not combined["map_mask"][0, 0, 3:].any()
    assert not combined["static_mask"][0].any()
    assert torch.equal(combined["agents"][0, :2], small["agents"][0])
    assert torch.equal(
        combined["target"], torch.cat([small["target"], large["target"]])
    )


def test_collate_rejects_missing_keys_and_time_mismatch():
    first, second = _small_batch(1), _small_batch(2)
    second.pop("static_mask")
    with pytest.raises(ValueError, match="keys"):
        collate_prepared([first, second])
    second = _small_batch(2)
    second["target"] = second["target"][:, :-1]
    with pytest.raises(ValueError, match="target"):
        collate_prepared([first, second])


def test_collate_rejects_unhandled_insertion_metadata():
    first = _small_batch(1)
    first["insertion_donor_batch"] = torch.tensor([0])
    with pytest.raises(ValueError, match="insertion"):
        collate_prepared([first])


def test_loader_is_deterministic_complete_and_defers_checksum(tmp_path):
    batches = [_small_batch(i) for i in range(5)]
    path = _manifest(tmp_path, batches)

    def collect(epoch):
        return [
            tuple(batch["ego_state"][:, 0].tolist())
            for batch in make_loader(
                path, batch_size=2, seed=9, epoch=epoch, shuffle=True
            )
        ]

    first = collect(0)
    assert first == collect(0)
    assert first != collect(1)
    assert sum(map(len, first)) == 5
    (tmp_path / "0.pt").write_bytes(b"corrupt")
    lazy = DeferredManifest(path)
    with pytest.raises(ValueError, match="checksum"):
        lazy[0]
    with pytest.raises(ValueError, match="checksum"):
        lazy.verify()


def test_batched_model_matches_individual_inference_for_variable_objects():
    from pluto.model import Pluto, PlutoConfig

    torch.manual_seed(8)
    model = Pluto(
        PlutoConfig(
            dim=16,
            heads=4,
            encoder_layers=1,
            decoder_layers=1,
            modes=3,
            future_steps=4,
            dropout=0.0,
            state_dropout=0.0,
        )
    ).eval()
    first = _small_batch(1, agents=2, maps=1, refs=0, statics=0)
    second = _small_batch(2, agents=3, maps=3, refs=2, statics=2)
    with torch.no_grad():
        expected = [model(x)["selected"] for x in (first, second)]
        actual = model(collate_prepared([first, second]))["selected"]
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, torch.cat(expected), atol=1e-5, rtol=1e-5)


def test_multiworker_loader_matches_single_worker_and_keeps_partial_batch(tmp_path):
    path = _manifest(tmp_path, [_small_batch(i) for i in range(5)])

    def collect(workers):
        loader = make_loader(
            path, batch_size=2, seed=14, epoch=3, shuffle=True, workers=workers
        )
        return [batch["ego_state"] for batch in loader]

    single, multi = collect(0), collect(2)
    assert [len(v) for v in single] == [2, 2, 1]
    assert len(multi) == len(single)
    assert all(torch.equal(a, b) for a, b in zip(single, multi))


def test_batched_equal_mask_gradients_match_mean_individual_gradients():
    from pluto.model import Pluto, PlutoConfig
    from pluto.objective import supervised_objective

    torch.manual_seed(17)
    model = Pluto(
        PlutoConfig(
            dim=16,
            heads=4,
            encoder_layers=1,
            decoder_layers=1,
            modes=3,
            future_steps=4,
            dropout=0.0,
            state_dropout=0.0,
        )
    ).eval()
    samples = [_small_batch(1), _small_batch(2)]
    batched_loss = supervised_objective(
        model(collate_prepared(samples)), collate_prepared(samples)
    )["total"]
    batched_grad = torch.autograd.grad(
        batched_loss, tuple(model.parameters()), allow_unused=True
    )
    separate_loss = sum(supervised_objective(model(x), x)["total"] for x in samples) / 2
    separate_grad = torch.autograd.grad(
        separate_loss, tuple(model.parameters()), allow_unused=True
    )
    assert torch.allclose(batched_loss, separate_loss, atol=1e-5, rtol=1e-5)
    for a, b in zip(batched_grad, separate_grad):
        assert (a is None and b is None) or (
            a is not None
            and b is not None
            and torch.allclose(a, b, atol=1e-5, rtol=1e-4)
        )


def test_batched_and_individual_optimizer_updates_match_with_equal_masks():
    import copy
    from pluto.model import Pluto, PlutoConfig
    from pluto.objective import supervised_objective

    torch.manual_seed(18)
    cfg = PlutoConfig(
        dim=16,
        heads=4,
        encoder_layers=1,
        decoder_layers=1,
        modes=3,
        future_steps=4,
        dropout=0.0,
        state_dropout=0.0,
    )
    model = Pluto(cfg).eval()
    other = copy.deepcopy(model)
    samples = [_small_batch(10), _small_batch(20)]
    left = torch.optim.AdamW(model.parameters(), lr=1e-4)
    right = torch.optim.AdamW(other.parameters(), lr=1e-4)
    joined = collate_prepared(samples)
    supervised_objective(model(joined), joined)["total"].backward()
    for sample in samples:
        (supervised_objective(other(sample), sample)["total"] / len(samples)).backward()
    left.step()
    right.step()
    delta = torch.cat(
        [
            (a - b).detach().reshape(-1)
            for a, b in zip(model.parameters(), other.parameters())
        ]
    )
    baseline = torch.cat([a.detach().reshape(-1) for a in model.parameters()])
    assert delta.norm() / baseline.norm() < 1e-5
    assert delta.abs().max() < 2e-5


def test_training_with_batched_loader_resume(tmp_path):
    import hashlib
    import json

    from pluto.synthetic import sample_batch
    from pluto.train import run_training

    root = tmp_path / "data"
    root.mkdir()
    entries = []
    for index in range(3):
        path = root / f"{index}.pt"
        torch.save(sample_batch(1, 4, seed=index), path)
        entries.append(
            {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps({"format": "pluto-batches-v1", "split": "train", "batches": entries})
    )
    run = tmp_path / "run"
    checkpoint = run_training(
        run,
        epochs=2,
        manifest=manifest,
        loader_batch_size=2,
        shuffle_data=True,
        stop_after=1,
    )
    first = torch.load(checkpoint, weights_only=False)
    assert first["optimizer_steps"] == 2
    run_training(
        run,
        epochs=2,
        manifest=manifest,
        loader_batch_size=2,
        shuffle_data=True,
        resume=True,
    )
    last = torch.load(checkpoint, weights_only=False)
    assert last["epoch"] == 2 and last["optimizer_steps"] == 4


def test_older_empty_static_type_can_be_mixed_with_present_static():
    first = _small_batch(1, statics=0)
    second = _small_batch(2, statics=2)
    second["static_type"] = torch.tensor([[1, 2]])
    batch = collate_prepared([first, second])
    assert batch["static_type"].tolist() == [[0, 0], [1, 2]]
    assert not batch["static_mask"][0].any()


def test_collate_preserves_single_observation_and_validates_mask():
    batch = sample_batch(1, 4)
    batch["agent_mask"][0, 1] = False
    batch["agent_observed"] = batch["agent_mask"].any(-1)
    batch["agent_observed"][0, 1] = True
    out = collate_prepared([batch, batch])
    assert out["agent_observed"][:, 1].all()
    batch["agent_observed"] = batch["agent_observed"].float()
    with pytest.raises(ValueError, match="agent_observed"):
        collate_prepared([batch])


def test_collate_rejects_invalid_current_actor_metadata():
    batch = sample_batch(1, 4)
    batch["agent_current_valid"] = torch.ones(batch["agents"].shape[:2])
    batch["agent_current_shape"] = torch.ones(*batch["agents"].shape[:2], 2)
    with pytest.raises(ValueError, match="agent_current_valid"):
        collate_prepared([batch])
