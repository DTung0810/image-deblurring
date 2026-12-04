import torch
from torch import nn

from diconat.models.encoder import stack


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        attention = not config["attention_swap"]
        self.level3 = stack(config, "deep", attention)
        self.up3_to_2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU()
        )
        self.skip2_projection = nn.Conv2d(128, 64, 1)
        self.level2 = stack(config, "middle", attention)
        self.up2_to_1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU()
        )
        self.skip1_projection = nn.Conv2d(64, 32, 1)
        self.level1 = stack(config, "shallow", attention)
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, deepest, first, second):
        x = self.up3_to_2(self.level3(deepest))
        x = self.skip2_projection(torch.cat((x, second), dim=1))
        x = self.up2_to_1(self.level2(x))
        x = self.skip1_projection(torch.cat((x, first), dim=1))
        return self.output(self.level1(x))
