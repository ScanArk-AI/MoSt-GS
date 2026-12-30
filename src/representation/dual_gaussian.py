"""Refine Gaussian appearance along the simulated trajectory (Sec. 4.3).

HexPlane takes the reference center and time as inputs. It predicts residuals
for log scale, rotation, opacity logit and color. The reference binding and
MPM states determine the dynamic center in Eq. (5).
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _query_plane(plane, coords):
    """Bilinearly query a [1,C,H,W] plane at N normalized 2D coordinates."""
    grid = coords.reshape(1, 1, -1, 2)
    values = F.grid_sample(plane, grid, mode="bilinear", padding_mode="border",
                           align_corners=True)
    return values[0, :, 0].transpose(0, 1)


def _quat_matrix_wxyz(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), -1,).reshape(q.shape[:-1] + (3, 3))


@dataclass
class HexPlaneOutput:
    log_scale: torch.Tensor
    rotation: torch.Tensor
    opacity_logit: torch.Tensor
    color: torch.Tensor


class HexPlaneAttributeField(nn.Module):
    """Sample six planes and decode bounded visual residuals.

    With four channels per plane, the six feature vectors and four normalized
    coordinates form the 28 inputs of the MLP in Eq. (10).
    """

    def __init__(self, config, output_dim=10):
        super().__init__()
        hp = config.get("hexplane", {})
        channels = int(hp.get("channels", 4))
        spatial_resolution = int(hp.get("spatial_resolution", 32))
        time_resolution = int(hp.get("time_resolution", 32))
        hidden = int(hp.get("hidden_dim", 64))
        self.bound = float(config["pidg"].get("bound", 1.6))
        self.channels = channels
        self.origin = tuple(config["scene"].get("coordinate_origin", [0., 0., 0.]))
        self.length_scale = float(config["scene"].get("length_scale", 1.))
        self.time_scale = float(config["scene"].get("time_scale", 1.))
        shape_spatial = (1, channels, spatial_resolution, spatial_resolution)
        shape_temporal = (1, channels, spatial_resolution, time_resolution)
        self.xy = nn.Parameter(torch.zeros(shape_spatial))
        self.xz = nn.Parameter(torch.zeros(shape_spatial))
        self.yz = nn.Parameter(torch.zeros(shape_spatial))
        self.xt = nn.Parameter(torch.zeros(shape_temporal))
        self.yt = nn.Parameter(torch.zeros(shape_temporal))
        self.zt = nn.Parameter(torch.zeros(shape_temporal))
        # The zero output layer initializes all visual residuals to zero.
        for plane in (self.xy, self.xz, self.yz, self.xt, self.yt, self.zt):
            nn.init.normal_(plane, mean=0., std=float(hp.get("init_std", 1e-3)))
        feature_dim = channels * 6 + 4
        self.head = nn.Sequential(nn.Linear(feature_dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, output_dim))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.log_scale_limit = float(hp.get("log_scale_limit", .12))
        self.rotation_limit = float(hp.get("rotation_limit", .25))
        self.opacity_limit = float(hp.get("opacity_limit", 1.0))
        self.color_limit = float(hp.get("color_limit", .15))
        self.log_scale_negative_limit = float(hp.get("log_scale_negative_limit", self.log_scale_limit))
        self.opacity_negative_limit = float(hp.get("opacity_negative_limit", self.opacity_limit))

    def _coords(self, xyz0, frame, fps):
        origin = xyz0.new_tensor(self.origin)
        xyz = (xyz0 - origin) / self.length_scale
        time = xyz0.new_full((len(xyz0), 1), frame / fps / self.time_scale)
        return torch.cat([xyz, time], -1)

    def forward(self, xyz0, frame, fps):
        xyzt = self._coords(xyz0, frame, fps)
        # Normalize space by the scene length and bound, and time by the temporal scale.
        xyz = (xyzt[:, :3] / self.bound).clamp(-1, 1)
        t = (xyzt[:, 3:4] * 2 - 1).clamp(-1, 1)
        xy = _query_plane(self.xy, torch.cat((xyz[:, 0:1], xyz[:, 1:2]), -1))
        xz = _query_plane(self.xz, torch.cat((xyz[:, 0:1], xyz[:, 2:3]), -1))
        yz = _query_plane(self.yz, torch.cat((xyz[:, 1:2], xyz[:, 2:3]), -1))
        xt = _query_plane(self.xt, torch.cat((xyz[:, 0:1], t), -1))
        yt = _query_plane(self.yt, torch.cat((xyz[:, 1:2], t), -1))
        zt = _query_plane(self.zt, torch.cat((xyz[:, 2:3], t), -1))
        feature = torch.cat((xy, xz, yz, xt, yt, zt, xyz, t), -1)
        raw = self.head(feature)
        # Banana and Carrot use lower bounds of -log(2) and -4 for the
        # log-scale and opacity-logit residuals. The other supplied
        # presets use symmetric bounds.
        scale_raw, opacity_raw = raw[:, 0:3], raw[:, 6:7]
        return HexPlaneOutput(
            log_scale=torch.where(scale_raw >= 0, self.log_scale_limit,
                                  self.log_scale_negative_limit) * torch.tanh(scale_raw),
            rotation=self.rotation_limit * torch.tanh(raw[:, 3:6]),
            opacity_logit=torch.where(opacity_raw >= 0, self.opacity_limit,
                                      self.opacity_negative_limit) * torch.tanh(opacity_raw),
            color=self.color_limit * torch.tanh(raw[:, 7:10]),
        )

    def regularization(self, output):
        return (output.log_scale.square().mean() + output.rotation.square().mean() +
                output.opacity_logit.square().mean() + output.color.square().mean())


def compose_gaussians(asset, xyz, affine, attributes, mode):
    """Apply visual residuals to the transported Gaussians (Eqs. 11–12).

    The returned center follows Eq. (5). Visual corrections leave the particle
    deformation gradients used for stress recovery unchanged.
    """
    if mode != "mpm_cov":
        raise ValueError("Expected MPM covariance transport")
    output = attributes
    q = torch.cat((torch.ones((len(xyz), 1), device=xyz.device, dtype=xyz.dtype),
                   output.rotation), -1)
    rotation = _quat_matrix_wxyz(q)
    scale = torch.diag_embed(output.log_scale.exp())
    transform = rotation @ affine @ scale
    covariance = transform @ asset.arrays["cov0"] @ transform.transpose(-1, -2)
    base_opacity = asset.arrays["opacity"].clamp(1e-5, 1 - 1e-5)
    base_logit = torch.logit(base_opacity)
    opacity = torch.sigmoid(base_logit + output.opacity_logit)
    return xyz, covariance, opacity, output.color
