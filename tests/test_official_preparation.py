import copy
import random

import numpy as np
import pytest
import torch

from pluto.official_preparation import prepare_official_triplet
from pluto.synthetic import sample_batch


class FakeFeature:
    def __init__(self, data):
        self.data = data
        self.data_p = None
        self.data_n = None
        self.data_n_info = None

    def to_feature_tensor(self):
        return self

    @staticmethod
    def collate(items):
        return items[0]


class FakeAugmentor:
    def augment(self, features):
        item = features["feature"]
        item.data["cost_maps"] = np.ones((500, 500, 1), dtype=np.float32)
        item.data["random_value"] = (
            np.random.random() + random.random() + torch.rand(()).item()
        )
        item.data_p = copy.deepcopy(item.data)
        item.data_p["cost_maps"] *= 2
        item.data_n = copy.deepcopy(item.data)
        item.data_n_info = {"valid_mask": True}
        return features, None


def test_triplet_is_seeded_restores_rng_and_does_not_mutate(monkeypatch):
    sample = sample_batch(1, 4)
    monkeypatch.setattr(
        "pluto.official_preparation.convert_normalized_batch", lambda *_a, **_k: sample
    )
    feature = FakeFeature({"cost_maps": np.zeros((600, 600, 1))})
    py_state, np_state, torch_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    one = prepare_official_triplet(feature, FakeAugmentor(), seed=9)
    two = prepare_official_triplet(feature, FakeAugmentor(), seed=9)
    assert all(torch.equal(one[k], two[k]) for k in one)
    assert one["orig.sdf"].shape == (1, 500, 500)
    assert one["orig.sdf"].mean() == 1 and one["pos.sdf"].mean() == 2
    assert one["contrast_valid"].tolist() == [True]
    assert feature.data["cost_maps"].shape == (600, 600, 1) and feature.data_p is None
    assert random.getstate() == py_state and np.array_equal(
        np.random.get_state()[1], np_state[1]
    )
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_triplet_rejects_invalid_inputs_and_restores_rng_on_failure(monkeypatch):
    sample = sample_batch(1, 4)
    monkeypatch.setattr(
        "pluto.official_preparation.convert_normalized_batch", lambda *_a, **_k: sample
    )
    feature = FakeFeature({})
    with pytest.raises(ValueError, match="seed"):
        prepare_official_triplet(feature, FakeAugmentor(), seed=-1)

    class Broken(FakeAugmentor):
        def augment(self, features):
            result, _ = super().augment(features)
            result["feature"].data_p["cost_maps"] = np.zeros((5, 5, 1))
            return result, None

    state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="cost map"):
        prepare_official_triplet(feature, Broken(), seed=5)
    assert torch.equal(torch.get_rng_state(), state)


def test_compressed_triplet_runs_contrastive_collision_training(tmp_path):
    from pluto.official_store import TripletDataset, save_triplet
    from pluto.train import run_training

    sample = sample_batch(1, 4)
    sample["sdf"] = torch.ones(1, 16, 16, dtype=torch.float16)
    triplet = {
        f"{prefix}.{k}": v
        for prefix in ("orig", "pos", "neg")
        for k, v in sample.items()
    }
    triplet["contrast_valid"] = torch.tensor([True])
    manifest = save_triplet(
        tmp_path / "data", triplet, {"split": "train", "source_sha256": "a"}
    )
    data = TripletDataset(manifest)
    assert data[0]["orig.sdf"].dtype == torch.float16
    path = run_training(
        tmp_path / "run",
        epochs=1,
        cil=True,
        collision_mode="released",
        triplet_manifest=manifest,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["optimizer_steps"] == 1
    entry = tmp_path / "data/triplet.npz"
    entry.write_bytes(entry.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        data[0]


def test_numeric_feature_round_trip_preserves_nested_data():
    from pluto.official_preparation import (
        flatten_official_feature,
        unflatten_official_feature,
    )

    feature = FakeFeature(
        {
            "agent": {"position": np.arange(12, dtype=np.float32).reshape(2, 3, 2)},
            "angle": 0.5,
            "causal": {"mask": np.array([True, False])},
        }
    )
    arrays = flatten_official_feature(feature)
    restored = unflatten_official_feature(arrays, FakeFeature)
    assert np.array_equal(
        restored.data["agent"]["position"], feature.data["agent"]["position"]
    )
    assert np.array_equal(
        restored.data["causal"]["mask"], feature.data["causal"]["mask"]
    )
    with pytest.raises(ValueError, match="dtype"):
        flatten_official_feature(FakeFeature({"bad": ["text"]}))


def test_official_pool_recipe_mismatch_is_rejected(tmp_path):
    from pluto.official_store import save_triplet
    from pluto.train import run_training

    sample = sample_batch(1, 4)
    triplet = {
        f"{prefix}.{k}": v
        for prefix in ("orig", "pos", "neg")
        for k, v in sample.items()
    }
    triplet["contrast_valid"] = torch.tensor([True])
    manifest = save_triplet(
        tmp_path / "data",
        triplet,
        {
            "split": "train",
            "source_sha256": "a",
            "kind": "compact-nuplan-official-feature-v1",
            "modes": 12,
            "future_samples": 80,
        },
    )
    with pytest.raises(ValueError, match="mode"):
        run_training(tmp_path / "run", epochs=1, cil=True, triplet_manifest=manifest)


def test_official_internal_noise_generator_is_seeded_and_restored(monkeypatch):
    class NoiseSource:
        def __init__(self):
            self.rng = np.random.default_rng(17)

    class InternalNoiseAugmentor(FakeAugmentor):
        def __init__(self):
            self._random_offset_generator = NoiseSource()

        def augment(self, features):
            result, target = super().augment(features)
            value = float(self._random_offset_generator.rng.random())
            for view in (
                result["feature"].data,
                result["feature"].data_p,
                result["feature"].data_n,
            ):
                view["noise"] = value
            return result, target

    def convert(data, **kwargs):
        output = sample_batch(1, 4)
        output["ego_state"][:] = data["noise"]
        return output

    monkeypatch.setattr("pluto.official_preparation.convert_normalized_batch", convert)
    augmentor = InternalNoiseAugmentor()
    state = copy.deepcopy(augmentor._random_offset_generator.rng.bit_generator.state)
    feature = FakeFeature({})
    a = prepare_official_triplet(feature, augmentor, seed=1)
    b = prepare_official_triplet(feature, augmentor, seed=2)
    again = prepare_official_triplet(feature, augmentor, seed=1)
    assert torch.equal(a["orig.ego_state"], again["orig.ego_state"])
    assert not torch.equal(a["orig.ego_state"], b["orig.ego_state"])
    assert augmentor._random_offset_generator.rng.bit_generator.state == state
