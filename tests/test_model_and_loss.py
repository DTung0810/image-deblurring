import pytest
import torch

from diconat.config import EXPERIMENTS, resolve_recipe
from diconat.losses.restoration import restoration_loss
from diconat.models.network import build_model


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_parameter_count_and_shape(experiment):
    model = build_model(resolve_recipe(experiment, "formal"))
    assert sum(p.numel() for p in model.parameters()) == (
        3_754_105 if experiment == "one_stage" else 7_508_210
    )
    assert model.to("meta")(torch.empty(1, 3, 64, 72, device="meta")).shape == (
        1,
        3,
        64,
        72,
    )


def test_loss_only_final_and_fft_complex_modulus():
    source = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4)
    target = source.roll(1, dims=-1)
    pixel, frequency, weighted, total = restoration_loss(source, target, 0.1)
    assert torch.allclose(torch.fft.fft2(source).abs(), torch.fft.fft2(target).abs())
    assert frequency.item() > 0
    torch.testing.assert_close(weighted, frequency * 0.1)
    torch.testing.assert_close(total, pixel + weighted)
    assert restoration_loss(source, target, 0)[1] is None


def test_gradients_reach_both_stages():
    recipe = resolve_recipe("baseline", "smoke")
    model = build_model(recipe)
    x = torch.rand(1, 3, 12, 16)
    prediction = model(x)
    restoration_loss(prediction, x, 0.1)[-1].backward()
    for stage in model.stages:
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in stage.parameters()
        )
