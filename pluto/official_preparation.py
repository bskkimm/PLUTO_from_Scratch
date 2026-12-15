"""Offline conversion of externally prepared official PLUTO contrastive views.

The official feature builder and augmentation are optional preprocessing-only
inputs, injected by the caller. The local model never imports their dependencies.
"""

import copy
import random

import numpy as np
import torch

from .official_adapter import convert_normalized_batch


def prepare_official_triplet(feature, augmentor, *, seed, modes=12, radius=120.0):
    """Build one released-style triplet with reproducible, isolated randomness.

    `feature` is a normalized upstream PlutoFeature containing causal labels,
    600x600x1 cost map and references; `augmentor.augment` is the upstream
    ContrastiveScenarioGenerator interface. A deep copy is made before upstream
    mutates the anchor. Result is a flat tensor dictionary with `orig.`, `pos.`,
    `neg.` prefixes and `contrast_valid` [1]; anchor and positive signed-distance
    fields use [1,500,500] and retain upstream's 0.2 m, positive-safe convention.
    The output is a study adapter and does not establish model/operator parity.
    """
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    original_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    noise = getattr(augmentor, "_random_offset_generator", None)
    generator = getattr(noise, "rng", None)
    internal_state = (
        copy.deepcopy(generator.bit_generator.state)
        if isinstance(generator, np.random.Generator)
        else None
    )
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        if internal_state is not None:
            generator.bit_generator.state = type(generator.bit_generator)(seed).state
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        result, _ = augmentor.augment({"feature": copy.deepcopy(feature)})
        item = result["feature"]
        if (
            item.data_p is None
            or item.data_n is None
            or not isinstance(item.data_n_info, dict)
        ):
            raise ValueError("augmentor must produce positive, negative and validity")
        validity = item.data_n_info.get("valid_mask")
        if not isinstance(validity, (bool, np.bool_)):
            raise ValueError("negative validity must be boolean")
        flattened = {"contrast_valid": torch.tensor([bool(validity)], dtype=torch.bool)}
        for prefix, raw in (
            ("orig", item.data),
            ("pos", item.data_p),
            ("neg", item.data_n),
        ):
            if not isinstance(raw, dict):
                raise ValueError("view must be a feature dictionary")
            converted_feature = type(feature)(data=raw).to_feature_tensor()
            collated = converted_feature.collate([converted_feature]).data
            view = convert_normalized_batch(collated, modes=modes, radius=radius)
            if not all(isinstance(v, torch.Tensor) for v in view.values()):
                raise ValueError("converted view must contain tensors only")
            if prefix != "neg":
                cost = raw.get("cost_maps")
                if not isinstance(cost, np.ndarray) or cost.shape != (500, 500, 1):
                    raise ValueError("expected augmented 500x500x1 cost map")
                if not np.isfinite(cost).all():
                    raise ValueError("cost map must be finite")
                view["sdf"] = torch.from_numpy(
                    np.array(cost[..., 0], dtype=np.float16, copy=True)
                )[None]
            flattened.update(
                {
                    f"{prefix}.{key}": value.detach().cpu().clone()
                    for key, value in view.items()
                }
            )
        return flattened
    finally:
        if internal_state is not None:
            generator.bit_generator.state = internal_state
        random.setstate(original_state[0])
        np.random.set_state(original_state[1])
        torch.set_rng_state(original_state[2])
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def flatten_official_feature(feature):
    """Serialize numeric official fields without pickle for optional augmentation workers."""
    result = {}
    for group, value in feature.data.items():
        values = value.items() if isinstance(value, dict) else [(None, value)]
        for name, item in values:
            array = np.asarray(item)
            if array.dtype.kind not in "biuf":
                raise ValueError(f"unsupported official feature dtype: {group}.{name}")
            result[group if name is None else f"{group}.{name}"] = np.array(
                array, copy=True
            )
    return result


def unflatten_official_feature(arrays, feature_class):
    """Reconstruct upstream feature object from trusted numeric arrays only."""
    data = {}
    for key, value in arrays.items():
        if "." in key:
            group, name = key.split(".", 1)
            data.setdefault(group, {})[name] = np.array(value, copy=True)
        else:
            data[key] = np.array(value, copy=True)
    return feature_class(data=data)
