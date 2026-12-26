"""FFT-based frequency representation (input to the frequency CNN)."""
import torch

from .config import IMAGENET_MEAN, IMAGENET_STD


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo ImageNet normalization so training and inference see identical pixel values in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def frequency_map(x_norm: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """[B,3,H,W] normalized RGB -> [B,1,H,W] standardized log-magnitude spectrum (DC centered)."""
    rgb = denormalize(x_norm)
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    spectrum = torch.fft.fft2(gray, norm="ortho")
    spectrum = torch.fft.fftshift(spectrum, dim=(-2, -1))  # zero frequency to the center
    mag = torch.log1p(torch.abs(spectrum))
    mean = mag.mean(dim=(1, 2, 3), keepdim=True)
    std = mag.std(dim=(1, 2, 3), keepdim=True)
    return (mag - mean) / (std + eps)
