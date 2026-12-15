import torch
from pluto.synthetic import sample_batch
from pluto.official_batch import collate_official_triplets


def test_collate_preserves_views_and_pads_agents():
    one = sample_batch(1, 4)
    two = sample_batch(1, 4)
    two["agent_mask"][:, 1] = False
    inputs = []
    for batch, valid in [(one, True), (two, False)]:
        entry = {
            f"{prefix}.{k}": v.clone()
            for prefix in ("orig", "pos", "neg")
            for k, v in batch.items()
        }
        entry["orig.sdf"] = torch.ones(1, 4, 4, dtype=torch.float16)
        entry["pos.sdf"] = torch.ones(1, 4, 4, dtype=torch.float16)
        entry["contrast_valid"] = torch.tensor([valid])
        inputs.append(entry)
    result = collate_official_triplets(inputs)
    assert result["orig.target"].shape[0] == 2
    assert result["pos.sdf"].shape == (2, 4, 4)
    assert result["contrast_valid"].tolist() == [True, False]
    assert not result["neg.agent_mask"][1, 1].any()


def test_collate_normalizes_agent_category_integer_width():
    batch = sample_batch(1, 4)
    items = []
    for dtype in (torch.int8, torch.int64):
        entry = {
            f"{prefix}.{k}": v.clone()
            for prefix in ("orig", "pos", "neg")
            for k, v in batch.items()
        }
        for prefix in ("orig", "pos", "neg"):
            entry[f"{prefix}.agent_type"] = torch.zeros(
                batch["agents"].shape[:2], dtype=dtype
            )
        entry["contrast_valid"] = torch.tensor([True])
        items.append(entry)
    out = collate_official_triplets(items)
    assert out["neg.agent_type"].dtype == torch.int64


def test_ordered_shuffle_changes_per_epoch_and_is_repeatable(monkeypatch):
    from pluto.official_batch import OfficialTripletViews, make_official_batch_loader

    class Dummy:
        format = "pluto-official-base-v1"

        def __len__(self):
            return 12

    def get(self, index):
        batch = sample_batch(1, 4)
        batch["target"][:] = index
        result = {
            f"{prefix}.{k}": v
            for prefix in ("orig", "pos", "neg")
            for k, v in batch.items()
        }
        result["contrast_valid"] = torch.tensor([True])
        return result

    monkeypatch.setattr(OfficialTripletViews, "__getitem__", get)

    def order(epoch):
        loader = make_official_batch_loader(
            Dummy(),
            epoch=epoch,
            seed=123,
            modes=3,
            batch_size=3,
            workers=0,
            shuffle=True,
        )
        return [int(v) for batch in loader for v in batch["orig.target"][:, 0, 0]]

    assert order(0) == order(0)
    assert order(0) != order(1)
    assert sorted(order(0)) == list(range(12))
