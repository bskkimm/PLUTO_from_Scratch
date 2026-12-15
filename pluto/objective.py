"""Contrastive imitation objective (paper Eq. 14) for prepared triplets."""

import torch
from .losses import contrastive_loss, imitation_loss, released_sdf_loss, sdf_loss


def _supervised_trajectory(out, batch):
    trajectory = out["trajectory"]
    valid = batch["target_mask"]
    if trajectory is None:
        return out["free"], valid
    b, r, m, t, channels = trajectory.shape
    labels = batch["mode_label"].long()
    ref_valid = batch["reference_mask"].any(-1)
    eligible = ref_valid.any(-1) & valid.any(-1)
    # imitation_loss checks label validity; fallback rows are not supervised here.
    chosen = trajectory.reshape(b, r * m, t, channels)[
        torch.arange(b, device=labels.device), labels.clamp(0, r * m - 1)
    ]
    return chosen, valid & eligible[:, None]


def _collision_loss(trajectory, sdf, resolution, valid, collision_mode):
    if collision_mode == "educational":
        return sdf_loss(trajectory, sdf, resolution=resolution, valid=valid)
    if collision_mode == "released":
        return released_sdf_loss(trajectory, sdf, resolution=resolution, valid=valid)
    raise ValueError("collision_mode must be educational or released")


def supervised_objective(
    out, batch, sdf=None, resolution=0.2, collision_mode="educational"
):
    """Imitation, agent prediction, and an optional labeled-plan SDF penalty."""
    losses = imitation_loss(out, batch)
    auxiliary = losses["total"] * 0
    if sdf is not None:
        trajectory, valid = _supervised_trajectory(out, batch)
        auxiliary = _collision_loss(trajectory, sdf, resolution, valid, collision_mode)
    return {**losses, "auxiliary": auxiliary, "total": losses["total"] + auxiliary}


def contrastive_objective(
    model,
    original,
    positive,
    negative,
    sdf=None,
    positive_sdf=None,
    resolution=0.2,
    temperature=0.1,
    contrast_valid=None,
    collision_mode="educational",
    reduction="combined",
):
    """Supervise original/positive; negative contributes only to Eq. 13.

    Views are prepared externally: augmentations must preserve the positive
    target and invalidate the negative target for the actual scene. This
    function does not assert that a proposed augmentation is causally valid.
    SDF uses positive values for safe space; masks exclude invalid target steps.
    """
    if reduction not in ("combined", "scene_mean"):
        raise ValueError("invalid contrastive reduction")
    anchor, augmented = model(original), model(positive)
    negative_memory, _ = model.encode_scene(negative)
    negative_hidden = model.projection(negative_memory[:, 0])
    # Match released normalization over the combined original + positive valid
    # points, even when augmentation changes the number of visible agents.
    from .fast_loader import collate_prepared

    # Padding helpers validate complete scene dictionaries; omit augmentation-only metadata.
    loss_excluded = {key for key in original if key.startswith("insertion_")}
    combined_batch = collate_prepared(
        [
            {key: value for key, value in original.items() if key not in loss_excluded},
            {key: value for key, value in positive.items() if key not in loss_excluded},
        ]
    )
    outputs = {}
    for name in ("trajectory", "logits", "prediction", "free"):
        values = [anchor[name], augmented[name]]
        if all(value is None for value in values):
            outputs[name] = None
            continue
        if any(value is None for value in values):
            raise ValueError(
                "contrastive views must have consistent reference availability"
            )
        target_shape = [sum(value.shape[0] for value in values)] + [
            max(value.shape[d] for value in values) for d in range(1, values[0].ndim)
        ]
        padded = values[0].new_zeros(target_shape)
        offset = 0
        for value in values:
            slices = [slice(offset, offset + value.shape[0])] + [
                slice(0, n) for n in value.shape[1:]
            ]
            padded[tuple(slices)] = value
            offset += value.shape[0]
        outputs[name] = padded
    if reduction == "scene_mean":
        count = original["target"].shape[0]
        supervised_values, contrast_values, auxiliary_values = [], [], []
        if sdf is not None:
            trajectory, mask = _supervised_trajectory(anchor, original)
            positive_trajectory, positive_mask = _supervised_trajectory(
                augmented, positive
            )
            sdf_pair = torch.cat(
                (sdf, sdf if positive_sdf is None else positive_sdf), dim=0
            )
            trajectory_pair = torch.cat((trajectory, positive_trajectory), dim=0)
            mask_pair = torch.cat((mask, positive_mask), dim=0)
        for i in range(count):
            index = torch.tensor([i, i + count], device=original["target"].device)
            output_i = {
                k: None if v is None else v.index_select(0, index)
                for k, v in outputs.items()
            }
            batch_i = {k: v.index_select(0, index) for k, v in combined_batch.items()}
            supervised_values.append(imitation_loss(output_i, batch_i)["total"])
            contrast_values.append(
                contrastive_loss(
                    anchor["hidden"][i : i + 1],
                    augmented["hidden"][i : i + 1],
                    negative_hidden[i : i + 1],
                    temperature=temperature,
                    valid=None if contrast_valid is None else contrast_valid[i : i + 1],
                )
            )
            if sdf is not None:
                auxiliary_values.append(
                    _collision_loss(
                        trajectory_pair.index_select(0, index),
                        sdf_pair.index_select(0, index),
                        resolution,
                        mask_pair.index_select(0, index),
                        collision_mode,
                    )
                )
        supervised = torch.stack(supervised_values).mean()
        contrast = torch.stack(contrast_values).mean()
        auxiliary = (
            torch.stack(auxiliary_values).mean() if auxiliary_values else supervised * 0
        )
        return {
            "total": supervised + contrast + auxiliary,
            "supervised": supervised,
            "contrastive": contrast,
            "auxiliary": auxiliary,
        }
    supervised = imitation_loss(outputs, combined_batch)["total"]
    contrast = contrastive_loss(
        anchor["hidden"],
        augmented["hidden"],
        negative_hidden,
        temperature=temperature,
        valid=contrast_valid,
    )
    auxiliary = supervised * 0
    if sdf is not None:
        traj, mask = _supervised_trajectory(anchor, original)
        plus_traj, plus_mask = _supervised_trajectory(augmented, positive)
        plus_sdf = sdf if positive_sdf is None else positive_sdf
        auxiliary = _collision_loss(
            torch.cat((traj, plus_traj), dim=0),
            torch.cat((sdf, plus_sdf), dim=0),
            resolution,
            torch.cat((mask, plus_mask), dim=0),
            collision_mode,
        )
    return {
        "total": supervised + contrast + auxiliary,
        "supervised": supervised,
        "contrastive": contrast,
        "auxiliary": auxiliary,
    }
