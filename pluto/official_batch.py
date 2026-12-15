"""Batch official online views while retaining masks and source ordering."""

import hashlib
import torch
from torch.utils.data import DataLoader, Dataset
from .fast_loader import collate_prepared


def collate_official_triplets(entries):
    if not entries:
        raise ValueError("empty contrastive batch")
    result = {
        "contrast_valid": torch.cat(
            [entry["contrast_valid"] for entry in entries], dim=0
        )
    }
    for prefix in ("orig", "pos", "neg"):
        views = [
            {
                key[len(prefix) + 1 :]: value
                for key, value in entry.items()
                if key.startswith(prefix + ".")
            }
            for entry in entries
        ]
        for item in views:
            if "agent_type" in item:
                item["agent_type"] = item["agent_type"].long()
        view = collate_prepared(views)
        result.update({f"{prefix}.{key}": value for key, value in view.items()})
    return result


class OfficialTripletViews(Dataset):
    def __init__(self, data, *, epoch, seed, modes):
        if data.format != "pluto-official-base-v1":
            raise ValueError("official-base dataset required")
        self.data, self.epoch, self.seed, self.modes = data, epoch, seed, modes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        from src.features.pluto_feature import PlutoFeature
        from src.data_augmentation.contrastive_scenario_generator import (
            ContrastiveScenarioGenerator,
        )
        from .official_preparation import (
            prepare_official_triplet,
            unflatten_official_feature,
        )

        arrays = {k: v.numpy() for k, v in self.data[index].items()}
        digest = self.data.entries[index][1]
        seed = int.from_bytes(
            hashlib.sha256(f"{self.seed}:{self.epoch}:{digest}".encode()).digest()[:4],
            "big",
        )
        feature = unflatten_official_feature(arrays, PlutoFeature)
        return prepare_official_triplet(
            feature,
            ContrastiveScenarioGenerator(),
            seed=seed,
            modes=self.modes,
            radius=120.0,
        )


def make_official_batch_loader(
    data, *, epoch, seed, modes, batch_size, workers, shuffle=False
):
    if batch_size < 1 or workers < 0:
        raise ValueError("invalid batch or worker count")
    generator = torch.Generator().manual_seed(seed + epoch)
    return DataLoader(
        OfficialTripletViews(data, epoch=epoch, seed=seed, modes=modes),
        batch_size=batch_size,
        num_workers=workers,
        shuffle=shuffle,
        drop_last=False,
        collate_fn=collate_official_triplets,
        generator=generator,
    )
