import torch
import torch.nn as nn
import torchvision.transforms as TF
import torchvision.transforms.functional as transforms_F

from ahawam.datasets.dataset_utils import resize_center_crop


class ToTensor(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor):
        assert x.dtype == torch.uint8
        x = x.to(torch.float32) / 255.0
        return x


class ResizeCenterCrop(nn.Module):
    """Aspect-preserving resize followed by center crop to a fixed size."""

    def __init__(
        self,
        size: list[int],
        interpolation: str = "bicubic",
    ):
        super().__init__()
        if len(size) != 2:
            raise ValueError(f"`size` must be [height, width], got {size}")
        self.img_h, self.img_w = int(size[0]), int(size[1])
        interpolation_map = {
            "bicubic": transforms_F.InterpolationMode.BICUBIC,
            "bilinear": transforms_F.InterpolationMode.BILINEAR,
            "nearest": transforms_F.InterpolationMode.NEAREST,
        }
        if interpolation not in interpolation_map:
            raise ValueError(
                f"Unsupported interpolation {interpolation!r}; "
                f"expected one of {sorted(interpolation_map)}"
            )
        self.interpolation = interpolation_map[interpolation]

    def forward(self, x: torch.Tensor):
        return resize_center_crop(x, self.img_h, self.img_w, self.interpolation)


class Pad(nn.Module):
    def __init__(self, padding, fill=0, padding_mode='constant'):
        super().__init__()
        self.padding = padding
        self.fill = fill
        self.padding_mode = padding_mode
        self.pad = TF.Pad(padding=tuple(padding), fill=fill, padding_mode=padding_mode)
    
    def forward(self, x: torch.Tensor):
        assert x.ndim == 4, "Can only pad tensor of 4 dims."
        return self.pad(x)
