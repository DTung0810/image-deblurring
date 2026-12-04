import torch
from torch import nn

from diconat.models.decoder import Decoder
from diconat.models.encoder import Encoder


def rotate(x, quarter_turns):
    return x if quarter_turns == 0 else torch.rot90(x, quarter_turns, (-2, -1))


class RestorationStage(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.quarter_turns = config["rotation_angle"] // 90
        self.fuse = config["bottleneck_fusion"] == "sum"

    def forward(self, x):
        k = self.quarter_turns
        n1, n2, n3 = self.encoder(x)
        r1, r2, r3 = self.encoder(rotate(x, k))
        if self.fuse:
            n3 = n3 + rotate(r3, -k)
            r3 = rotate(n3, k)
        native = self.decoder(n3, n1, n2)
        companion = self.decoder(r3, r1, r2)
        return (x + native) + rotate(companion, -k)
