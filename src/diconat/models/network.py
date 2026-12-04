import torch
from torch import nn

from diconat.models.stage import RestorationStage


class DiCoNAT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stages = nn.ModuleList(
            RestorationStage(config) for _ in range(config["stages"])
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or any(n % 4 or n == 0 for n in x.shape[-2:]):
            raise ValueError(
                "Expected NCHW RGB with positive spatial dimensions divisible by 4"
            )
        for stage in self.stages:
            x = stage(x)
        return x


def build_model(recipe):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(recipe["training"]["seed"])
        return DiCoNAT(recipe["model"]).float()
