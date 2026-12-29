import torch

from recsys.models.deepfm import DeepFM, DeepFMConfig
from recsys.training.optim import build_param_groups

CONFIG = DeepFMConfig(n_values=100, n_fields=8)
WEIGHT_DECAY = 1e-2

NO_DECAY = {"fm.bias", "mlp.0.bias", "mlp.3.bias", "mlp.6.bias"}
DECAY = {"fm.w.weight", "fm.v.weight", "mlp.0.weight", "mlp.3.weight", "mlp.6.weight"}


def decay_by_name(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, float]:
    """Weight decay of the group of each parameter, keyed by parameter name.

    The optimizer groups hold tensors, not names, so id(p) links the two:
    the tensor in the model and the tensor in the group are the same object.
    """
    decay_by_id = {
        id(p): group["weight_decay"]
        for group in optimizer.param_groups
        for p in group["params"]
    }
    return {
        name: decay_by_id[id(p)]
        for name, p in model.named_parameters()
        if id(p) in decay_by_id
    }


def test_each_parameter_is_in_the_right_group() -> None:
    model = DeepFM(CONFIG)
    optimizer = torch.optim.AdamW(build_param_groups(model, WEIGHT_DECAY), lr=1e-2)

    decay = decay_by_name(model, optimizer)

    assert set(decay) == NO_DECAY | DECAY  # every parameter is accounted for
    for name in NO_DECAY:
        assert decay[name] == 0.0, name
    for name in DECAY:
        assert decay[name] == WEIGHT_DECAY, name


def test_each_parameter_is_in_exactly_one_group() -> None:
    model = DeepFM(CONFIG)
    optimizer = torch.optim.AdamW(build_param_groups(model, WEIGHT_DECAY), lr=1e-2)

    ids = [id(p) for group in optimizer.param_groups for p in group["params"]]

    assert len(ids) == len(set(ids))  # no parameter in both groups
    assert len(ids) == len(list(model.parameters()))


def test_frozen_parameters_are_left_out() -> None:
    model = DeepFM(CONFIG)
    model.fm.v.weight.requires_grad_(False)

    groups = build_param_groups(model, WEIGHT_DECAY)

    ids = {id(p) for group in groups for p in group["params"]}
    assert id(model.fm.v.weight) not in ids
    assert len(ids) == len(list(model.parameters())) - 1
