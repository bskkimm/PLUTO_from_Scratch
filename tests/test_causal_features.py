import math

import pytest
import torch

from pluto.causal_features import (
    _box_intersects,
    contrastive_agent_masks,
    interaction_labels,
)


def test_oriented_box_intersection_rotation_separation_and_contact():
    a = torch.tensor([[0.0, 0.0]]).repeat(3, 1)
    b = torch.tensor([[1.0, 0.0], [4.0, 0.0], [3.0, 0.0]])
    aa = torch.zeros(3)
    bb = torch.tensor([math.pi / 2, 0.0, 0.0])
    shape = torch.tensor([[2.0, 4.0]]).repeat(3, 1)
    other = torch.tensor([[2.0, 4.0], [2.0, 2.0], [2.0, 2.0]])
    assert _box_intersects(a, aa, shape, b, bb, other).tolist() == [True, False, True]


def test_interaction_labels_find_cross_time_overlap_and_ignore_invalid():
    ego = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]])
    heading = torch.zeros(1, 4)
    agents = torch.zeros(1, 2, 4, 2)
    agents[0, 0, 0] = torch.tensor([4.0, 0.0])
    agents[0, 1, 0] = torch.tensor([4.0, 0.0])
    valid = torch.zeros(1, 2, 4, dtype=torch.bool)
    valid[0, 0, 0] = True
    shape = torch.ones(1, 2, 4, 2) * 2
    result = interaction_labels(
        ego,
        heading,
        agents,
        torch.zeros(1, 2, 4),
        shape,
        valid,
        torch.tensor([2.0, 4.0]),
    )
    assert result.tolist() == [[0, 2, 0]]


def test_same_time_overlap_and_distant_pairs_are_not_labeled():
    ego = torch.zeros(1, 2, 2)
    agent = torch.tensor([[[[0.0, 0.0], [100.0, 0.0]], [[50.0, 0.0], [50.0, 0.0]]]])
    valid = torch.tensor([[[True, False], [True, True]]])
    out = interaction_labels(
        ego,
        torch.zeros(1, 2),
        agent,
        torch.zeros(1, 2, 2),
        torch.ones(1, 2, 2, 2) * 2,
        valid,
        torch.tensor([2.0, 4.0]),
    )
    assert out.tolist() == [[0, 0, 0]]


def test_empty_agent_set_and_invalid_box():
    ego = torch.zeros(1, 2, 2)
    args = (
        ego,
        torch.zeros(1, 2),
        torch.zeros(1, 0, 2, 2),
        torch.zeros(1, 0, 2),
        torch.zeros(1, 0, 2, 2),
        torch.zeros(1, 0, 2, dtype=torch.bool),
        torch.ones(2),
    )
    assert interaction_labels(*args).tolist() == [[0]]
    with pytest.raises(ValueError, match="positive"):
        interaction_labels(
            ego,
            torch.zeros(1, 2),
            torch.zeros(1, 1, 2, 2),
            torch.zeros(1, 1, 2),
            torch.zeros(1, 1, 2, 2),
            torch.ones(1, 1, 2, dtype=torch.bool),
            torch.ones(2),
        )


def test_interaction_threshold_and_external_leader():
    labels = torch.tensor([[0, -1, 0, 1, 39, 40, 4]])
    leading = torch.tensor([[False, True, False, False, False, False, False]])
    present = torch.tensor([[True, True, True, True, True, True, False]])
    interacting, lead, removable = contrastive_agent_masks(labels, leading, present)
    assert interacting.tolist() == [[False, False, False, True, True, False, False]]
    assert torch.equal(leading, lead)
    assert removable.tolist() == [[False, False, True, False, False, False, False]]
    leading[0, 0] = True
    with pytest.raises(ValueError, match="ego"):
        contrastive_agent_masks(labels, leading, present)


def test_oriented_overlap_matches_shapely_randomized():
    geometry = pytest.importorskip("shapely.geometry")
    torch.manual_seed(314)
    n = 120
    a = torch.randn(n, 2, dtype=torch.float64) * 3
    b = torch.randn(n, 2, dtype=torch.float64) * 3
    aa = torch.rand(n, dtype=torch.float64) * (2 * math.pi)
    bb = torch.rand(n, dtype=torch.float64) * (2 * math.pi)
    sa = torch.rand(n, 2, dtype=torch.float64) * 4 + 0.2
    sb = torch.rand(n, 2, dtype=torch.float64) * 4 + 0.2

    def polygon(center, heading, shape):
        width, length = shape.tolist()
        c, s = math.cos(float(heading)), math.sin(float(heading))
        corners = (
            (length / 2, width / 2),
            (length / 2, -width / 2),
            (-length / 2, -width / 2),
            (-length / 2, width / 2),
        )
        return geometry.Polygon(
            [
                (float(center[0]) + c * x - s * y, float(center[1]) + s * x + c * y)
                for x, y in corners
            ]
        )

    expected = [
        polygon(a[i], aa[i], sa[i]).intersects(polygon(b[i], bb[i], sb[i]))
        for i in range(n)
    ]
    assert _box_intersects(a, aa, sa, b, bb, sb).tolist() == expected
