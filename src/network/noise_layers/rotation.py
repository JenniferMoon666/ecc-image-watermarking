import torch
import torch.nn as nn
import torch.nn.functional as F


class Rotation(nn.Module):
    """Differentiable random rotation noise layer.

    Rotates images by a random angle in [-angle_range, +angle_range].
    Uses affine_grid + grid_sample which are fully differentiable.
    """

    def __init__(self, angle_range):
        super(Rotation, self).__init__()
        self.angle_range = float(angle_range)

    def forward(self, image_and_cover):
        image, cover_image = image_and_cover
        B, C, H, W = image.shape
        device = image.device

        angle_rad = (torch.rand(1, device=device) * 2 - 1) * self.angle_range * 3.1415926535 / 180.0
        cos_a = torch.cos(angle_rad)
        sin_a = torch.sin(angle_rad)

        theta = torch.zeros(B, 2, 3, device=device)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a

        grid = F.affine_grid(theta, image.shape, align_corners=False)
        rotated = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return rotated
