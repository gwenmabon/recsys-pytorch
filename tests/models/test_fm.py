import torch

from recsys.models.fm import FactorizationMachine


def slow_pairs(vecs: torch.Tensor) -> torch.Tensor:
    # vecs: (batch, n_fields, dim)
    # Unpack the shape into 3 Python integers.
    batch, n_fields, _ = vecs.shape
    # One result for each request, start at 0. Same device as vecs.
    out = torch.zeros(batch, device=vecs.device)
    for b in range(batch):
        for i in range(n_fields):
            # j > i: each pair once, and no field paired with itself.
            for j in range(i + 1, n_fields):
                # vecs[b, i] is the vector of field i in request b: shape (dim,)
                out[b] += torch.dot(vecs[b, i], vecs[b, j])
    return out


def test_pair_shortcut_matches_double_loop() -> None:
    # Same random numbers at each run.
    torch.manual_seed(0)
    model = FactorizationMachine(n_values=20, dim=4)
    # The init gives std=0.01: all dot products are near 0, so any formula
    # would pass. Bigger vectors make a wrong formula fail.
    torch.nn.init.normal_(model.v.weight, std=1.0)
    # 5 requests, 3 fields, random row numbers between 0 and 19.
    idx = torch.randint(0, 20, (5, 3))

    fast = model.pairs(idx)
    slow = slow_pairs(model.v(idx))

    # Equal up to float rounding: the two formulas add the numbers in a different order.
    torch.testing.assert_close(fast, slow, rtol=1e-5, atol=1e-5)
