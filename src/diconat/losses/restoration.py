import torch
from torch.nn import functional as F


def restoration_loss(prediction, target, lambda_fft, norm="backward"):
    pixel = F.l1_loss(prediction, target)
    if lambda_fft == 0:
        return pixel, None, pixel.new_zeros(()), pixel
    predicted_fft = torch.fft.fft2(prediction, dim=(-2, -1), norm=norm)
    target_fft = torch.fft.fft2(target, dim=(-2, -1), norm=norm)
    fft = (predicted_fft - target_fft).abs().mean()
    weighted = lambda_fft * fft
    return pixel, fft, weighted, pixel + weighted
