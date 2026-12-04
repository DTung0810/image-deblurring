import torch
from torch import nn

from diconat.config import resolve_recipe
from diconat.models.network import build_model
from diconat.models.stage import RestorationStage, rotate


def test_rotation_rectangular():
    x = torch.arange(2 * 3 * 5 * 9).reshape(2, 3, 5, 9)
    assert torch.equal(rotate(x, 1), x.transpose(2, 3).flip(2))
    assert torch.equal(rotate(rotate(x, 1), -1), x)
    assert rotate(x, 0) is x


class EncoderSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x)
        return x, x, 2 * x


class DecoderSpy(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, deepest, first, second):
        self.inputs.append((deepest, first, second))
        return deepest + first


def test_stage_routing():
    x = torch.arange(3 * 4 * 8, dtype=torch.float32).reshape(1, 3, 4, 8)
    for variant, k, fused, multiplier in (
        ("baseline", 1, True, 11),
        ("rotation0", 0, True, 11),
        ("no_bottleneck", 1, False, 7),
    ):
        stage = RestorationStage(resolve_recipe(variant, "formal")["model"])
        stage.encoder, stage.decoder = EncoderSpy(), DecoderSpy()
        assert torch.equal(stage(x), x * multiplier)
        first, second = stage.decoder.inputs
        assert torch.equal(first[1], x)
        assert torch.equal(second[1], rotate(x, k))
        assert torch.equal(first[0], x * (4 if fused else 2))
        assert len(stage.encoder.inputs) == 2


def test_stage_parameters_are_independent_and_initialization_is_stable():
    recipe = resolve_recipe("baseline", "formal")
    a, b = build_model(recipe), build_model(recipe)
    assert len(a.stages) == 2
    first, second = (dict(stage.named_parameters()) for stage in a.stages)
    assert not ({id(p) for p in first.values()} & {id(p) for p in second.values()})
    assert not torch.equal(
        first["encoder.stem.0.weight"], second["encoder.stem.0.weight"]
    )
    assert torch.equal(
        a.stages[0].encoder.stem[0].weight, b.stages[0].encoder.stem[0].weight
    )
