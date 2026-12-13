"""Training-only interaction geometry following the released PLUTO label rule.

Future trajectories are supervision, never inference inputs. Leading agents and
traffic-light relevance require separate route-occupancy annotations; this module
must not be used to guess them from distance alone.
"""

import torch


def _box_intersects(center_a, angle_a, shape_a, center_b, angle_b, shape_b):
    """Oriented [width,length] rectangles intersect, including boundary contact."""
    ca, sa = torch.cos(angle_a), torch.sin(angle_a)
    cb, sb = torch.cos(angle_b), torch.sin(angle_b)
    along_a = torch.stack((ca, sa), -1)
    across_a = torch.stack((-sa, ca), -1)
    along_b = torch.stack((cb, sb), -1)
    across_b = torch.stack((-sb, cb), -1)
    axes = torch.stack((along_a, across_a, along_b, across_b), -2)
    offset = center_b - center_a
    projection = (axes * offset.unsqueeze(-2)).sum(-1).abs()
    radius_a = (axes * along_a.unsqueeze(-2)).sum(-1).abs() * shape_a[
        ..., 1, None
    ] / 2 + (axes * across_a.unsqueeze(-2)).sum(-1).abs() * shape_a[..., 0, None] / 2
    radius_b = (axes * along_b.unsqueeze(-2)).sum(-1).abs() * shape_b[
        ..., 1, None
    ] / 2 + (axes * across_b.unsqueeze(-2)).sum(-1).abs() * shape_b[..., 0, None] / 2
    return (projection <= radius_a + radius_b).all(-1)


def interaction_labels(
    ego_position,
    ego_heading,
    agent_position,
    agent_heading,
    agent_shape,
    agent_valid,
    ego_shape,
    *,
    ego_rear_to_center=1.67,
    coarse_distance=4.0,
):
    """Compute signed pairwise-time interaction labels, with ego prepended.

    Shapes: ego positions [B,T,2] at the rear axle, ego headings [B,T],
    agents' world- or ego-frame box centers [B,A,T,2], headings [B,A,T],
    width/length [B,A,T,2], and bool validity [B,A,T]; ego_shape is [2].
    Both trajectories must share a frame. All ego future points must be valid;
    upstream filters ego futures separately. Agent future widths and lengths
    must be supplied from source boxes: reusing current dimensions is an
    approximation that the caller must document separately.

    For each agent, find the closest valid agent-future / ego-future point pair,
    test its distance and box overlap, and return ego timestep minus agent
    timestep. Same-time pairs and no collision return zero, matching released
    `_get_interaction_label` at revision b9964b6. Offsets are in 10 Hz steps
    only when the input futures use that cadence.
    """
    if ego_position.ndim != 3 or ego_position.shape[-1] != 2:
        raise ValueError("ego_position must be [B,T,2]")
    b, t, _ = ego_position.shape
    if t < 1 or ego_heading.shape != (b, t):
        raise ValueError("invalid ego heading or empty horizon")
    if (
        agent_position.ndim != 4
        or agent_position.shape[0] != b
        or agent_position.shape[2:] != (t, 2)
    ):
        raise ValueError("agent_position must be [B,A,T,2]")
    n = agent_position.shape[1]
    if (
        agent_heading.shape != (b, n, t)
        or agent_shape.shape != (b, n, t, 2)
        or agent_valid.shape != (b, n, t)
        or agent_valid.dtype != torch.bool
        or ego_shape.shape != (2,)
    ):
        raise ValueError("agent fields or ego shape do not match")
    if coarse_distance <= 0 or not torch.isfinite(torch.as_tensor(ego_rear_to_center)):
        raise ValueError("invalid collision parameters")
    fields = (
        ego_position,
        ego_heading,
        agent_position,
        agent_heading,
        agent_shape,
        ego_shape,
    )
    if any(not x.is_floating_point() or not torch.isfinite(x).all() for x in fields):
        raise ValueError("geometry must contain finite floating point tensors")
    if (ego_shape <= 0).any() or (agent_shape[agent_valid] <= 0).any():
        raise ValueError("valid boxes must have positive dimensions")
    if any(x.device != ego_position.device for x in (*fields, agent_valid)):
        raise ValueError("all tensors must share a device")
    labels = torch.zeros(b, n + 1, dtype=torch.long, device=ego_position.device)
    if n == 0:
        return labels
    pair_distance = torch.cdist(agent_position.reshape(b, n * t, 2), ego_position)
    pair_distance = pair_distance.reshape(b, n, t, t)
    pair_distance = pair_distance.masked_fill(~agent_valid.unsqueeze(-1), float("inf"))
    minimum, flat = pair_distance.reshape(b, n, t * t).min(-1)
    agent_time = torch.div(flat, t, rounding_mode="floor")
    ego_time = flat.remainder(t)
    batch_index = torch.arange(b, device=ego_position.device)[:, None].expand(b, n)
    agent_index = torch.arange(n, device=ego_position.device)[None, :].expand(b, n)
    a_pos = agent_position[batch_index, agent_index, agent_time]
    a_heading = agent_heading[batch_index, agent_index, agent_time]
    a_shape = agent_shape[batch_index, agent_index, agent_time]
    e_heading = ego_heading[batch_index, ego_time]
    e_rear = ego_position[batch_index, ego_time]
    e_center = e_rear + ego_rear_to_center * torch.stack(
        (e_heading.cos(), e_heading.sin()), -1
    )
    e_shape = ego_shape.view(1, 1, 2).expand(b, n, 2)
    overlap = _box_intersects(e_center, e_heading, e_shape, a_pos, a_heading, a_shape)
    delta = ego_time - agent_time
    labels[:, 1:] = torch.where(minimum < coarse_distance, delta * overlap.long(), 0)
    return labels


def contrastive_agent_masks(
    interaction_label, leading, present, max_interaction_horizon=40
):
    """Map precomputed labels and externally established leading status to masks.

    Uses the released strict interaction window (0 < label < 40 by default).
    Returns interactive, externally labeled leading, and agents eligible for
    positive-view removal (label <= 0, non-leading). Ego is always retained.
    Upstream's randomized removal proportions,
    occupancy, traffic light decisions, and insertion are not reproduced here.
    """
    if (
        interaction_label.ndim != 2
        or leading.shape != interaction_label.shape
        or present.shape != interaction_label.shape
        or leading.dtype != torch.bool
        or present.dtype != torch.bool
        or interaction_label.dtype not in (torch.int32, torch.int64)
        or interaction_label.shape[1] < 1
        or max_interaction_horizon < 1
    ):
        raise ValueError("invalid causal labels or masks")
    if interaction_label[:, 0].any() or leading[:, 0].any():
        raise ValueError("ego cannot be interactive or leading")
    interactive = (
        (interaction_label > 0)
        & (interaction_label < max_interaction_horizon)
        & present
    )
    removable = (interaction_label <= 0) & present & ~leading
    removable = removable.clone()
    removable[:, 0] = False
    return interactive, leading & present, removable
