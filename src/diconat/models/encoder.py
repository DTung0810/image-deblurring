from torch import nn

from diconat.models.dinat import DiNATBlock
from diconat.models.resblock import ResBlock


def stack(config, level, use_attention):
    if use_attention:
        spec = config["decoder"][level]
        return nn.Sequential(
            *(
                DiNATBlock(
                    spec["channels"], spec["heads"], dilation, config["layer_norm_eps"]
                )
                for dilation in spec["dilations"]
            )
        )
    spec = config["encoder"][level]
    return nn.Sequential(
        *(ResBlock(spec["channels"]) for _ in range(spec["resblocks"]))
    )


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        swap = config["attention_swap"]
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU())
        self.level1 = stack(config, "shallow", swap)
        self.down1 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU())
        self.level2 = stack(config, "middle", swap)
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU()
        )
        self.level3 = stack(config, "deep", swap)

    def forward(self, x):
        first = self.level1(self.stem(x))
        second = self.level2(self.down1(first))
        deepest = self.level3(self.down2(second))
        return first, second, deepest
