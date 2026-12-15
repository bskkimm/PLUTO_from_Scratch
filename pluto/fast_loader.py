"""Checksum-preserving batched loading for prepared PLUTO tensor scenes.

Each manifest entry may itself contain one or more scenes. ``batch_size`` counts
entries; the actual number of scenes is ``batch['target'].shape[0]``. The loader
never drops the last group and pads only scene-object and polyline-point axes.
Unknown tensors must have matching shapes. Causal donor-insertion indices are
rejected because their cross-entry indexing needs explicit semantics.
"""

from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader

from .dataset import BatchManifest


class DeferredManifest(BatchManifest):
    """Avoid an initial full-cache scan; still hash each file before each load.

    Corruption in an unused entry is discovered later, when it is read. Call
    ``verify()`` explicitly to perform the normal whole-manifest scan.
    """

    def __init__(self, path):
        self._initializing = True
        try:
            super().__init__(path)
        finally:
            self._initializing = False

    def verify(self):
        if not self._initializing:
            super().verify()


# Variable object count for each feature and mask; axis 0 is the existing batch.
_GROUPS = {
    "agents": "agents",
    "agent_mask": "agents",
    "agent_observed": "agents",
    "agent_current_valid": "agents",
    "agent_current_shape": "agents",
    "agent_pose": "agents",
    "agent_type": "agents",
    "interactive": "agents",
    "leading": "agents",
    "positive_removable": "agents",
    "interaction_label": "agents",
    "agent_target": "agent_targets",
    "agent_target_mask": "agent_targets",
    "map": "maps",
    "map_mask": "maps",
    "map_pose": "maps",
    "map_type": "maps",
    "on_route": "maps",
    "traffic_light": "maps",
    "speed_limit": "maps",
    "speed_known": "maps",
    "traffic_mask": "maps",
    "traffic_replacement": "maps",
    "static": "statics",
    "static_mask": "statics",
    "static_pose": "statics",
    "static_type": "statics",
    "reference": "references",
    "reference_mask": "references",
    "reference_pose": "references",
}
_POINT_KEYS = {"map", "map_mask", "reference", "reference_mask"}


def _validate(sample):
    if not isinstance(sample, Mapping) or not all(
        isinstance(v, torch.Tensor) for v in sample.values()
    ):
        raise ValueError("each prepared batch must be a tensor dictionary")
    if any(key.startswith("insertion_") for key in sample):
        raise ValueError(
            "insertion metadata cannot be rebatched without donor index remapping"
        )
    required = {
        "agents",
        "agent_mask",
        "ego_state",
        "map",
        "map_mask",
        "static",
        "static_mask",
        "reference",
        "reference_mask",
        "target",
        "target_mask",
        "agent_target",
        "agent_target_mask",
        "mode_label",
    }
    if not required <= sample.keys():
        raise ValueError("prepared batch keys are incomplete")
    batch, agents = sample["agents"].shape[:2]
    if (
        batch < 1
        or agents < 1
        or any(v.ndim < 1 or v.shape[0] != batch for v in sample.values())
    ):
        raise ValueError(
            "all tensors need the same nonempty batch dimension and an ego agent"
        )
    groups = {
        "agents": agents,
        "agent_targets": agents - 1,
        "maps": sample["map"].shape[1],
        "statics": sample["static"].shape[1],
        "references": sample["reference"].shape[1],
    }
    for key, group in _GROUPS.items():
        if key in sample and (
            sample[key].ndim < 2 or sample[key].shape[1] != groups[group]
        ):
            raise ValueError(f"inconsistent {group} shape for {key}")
    if "agent_observed" in sample and (
        sample["agent_observed"].dtype != torch.bool
        or sample["agent_observed"].shape != (batch, agents)
        or (sample["agent_mask"].any(-1) & ~sample["agent_observed"]).any()
    ):
        raise ValueError("invalid agent_observed mask")
    if "agent_current_valid" in sample and (
        sample["agent_current_valid"].dtype != torch.bool
        or sample["agent_current_valid"].shape != (batch, agents)
    ):
        raise ValueError("invalid agent_current_valid mask")
    if "agent_current_shape" in sample and sample["agent_current_shape"].shape != (
        batch,
        agents,
        2,
    ):
        raise ValueError("invalid agent_current_shape")
    for feature, mask in (
        ("agents", "agent_mask"),
        ("map", "map_mask"),
        ("reference", "reference_mask"),
        ("agent_target", "agent_target_mask"),
    ):
        if (
            sample[feature].shape[:-1] != sample[mask].shape
            or sample[mask].dtype != torch.bool
        ):
            raise ValueError(f"invalid {feature} mask")
    if (
        sample["static_mask"].shape != sample["static"].shape[:2]
        or sample["static_mask"].dtype != torch.bool
    ):
        raise ValueError("invalid static mask")
    if (
        sample["target"].shape[:-1] != sample["target_mask"].shape
        or sample["target_mask"].dtype != torch.bool
    ):
        raise ValueError("invalid target mask")
    if sample["agent_target"].shape[2] != sample["target"].shape[1]:
        raise ValueError("agent target horizon differs from target")
    return groups


def collate_prepared(samples):
    """Combine prepared batches with zero padding and false validity masks."""
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    # Older prepared scenes omit static_type only when there are no static objects.
    normalized = []
    needs_static_type = any("static_type" in sample for sample in samples)
    for sample in samples:
        if (
            needs_static_type
            and "static_type" not in sample
            and "static" in sample
            and sample["static"].shape[1] == 0
        ):
            sample = {
                **sample,
                "static_type": torch.zeros(
                    sample["static"].shape[:2],
                    dtype=torch.long,
                    device=sample["static"].device,
                ),
            }
        normalized.append(sample)
    samples = normalized
    groups = [_validate(sample) for sample in samples]
    keys = set(samples[0])
    if any(set(sample) != keys for sample in samples[1:]):
        raise ValueError("all samples must have identical keys")
    maxima = {name: max(group[name] for group in groups) for name in groups[0]}
    result = {}
    for key in sorted(keys):
        values = [sample[key] for sample in samples]
        first = values[0]
        if any(
            value.dtype != first.dtype
            or value.device != first.device
            or value.ndim != first.ndim
            for value in values
        ):
            raise ValueError(f"inconsistent dtype, device or rank for {key}")
        target = list(first.shape)
        target[0] = sum(value.shape[0] for value in values)
        group = _GROUPS.get(key)
        if group is not None:
            target[1] = maxima[group]
        if key in _POINT_KEYS:
            target[2] = max(value.shape[2] for value in values)
        variable_axes = (
            {0}
            | ({1} if group is not None else set())
            | ({2} if key in _POINT_KEYS else set())
        )
        for value in values:
            if any(
                value.shape[i] != first.shape[i]
                for i in range(value.ndim)
                if i not in variable_axes
            ):
                raise ValueError(f"incompatible fixed dimension for {key}")
        output = first.new_zeros(target)
        offset = 0
        for value in values:
            slices = [slice(offset, offset + value.shape[0])] + [
                slice(0, size) for size in value.shape[1:]
            ]
            output[tuple(slices)] = value
            offset += value.shape[0]
        result[key] = output
    return result


def make_loader(
    manifest,
    *,
    batch_size,
    epoch,
    seed=0,
    shuffle=True,
    workers=0,
    pin_memory=False,
    persistent_workers=False,
    prefetch_factor=2,
):
    """Build an epoch-seeded, non-dropping PyTorch loader over checked batches."""
    if (
        batch_size < 1
        or epoch < 0
        or workers < 0
        or prefetch_factor < 1
        or (persistent_workers and workers == 0)
    ):
        raise ValueError("invalid loader settings")
    dataset = (
        manifest if isinstance(manifest, BatchManifest) else DeferredManifest(manifest)
    )
    generator = torch.Generator().manual_seed(seed + epoch)
    options = (
        {"prefetch_factor": prefetch_factor, "persistent_workers": persistent_workers}
        if workers
        else {}
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=collate_prepared,
        generator=generator,
        **options,
    )
