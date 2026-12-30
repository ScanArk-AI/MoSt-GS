from dataclasses import dataclass

import torch

from ..representation.covariance_transport import pack_covariance


@dataclass
class RenderOutput:
    rgb: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor
    viewspace_points: torch.Tensor | None = None
    radii: torch.Tensor | None = None


class GaussianRenderer:
    """Render RGB, opacity and camera-space depth against a black background.

    The CUDA backend uses the Graphdeco rasterizer. The Torch implementation
    provides a reference compositor for small scenes. Both add 0.3 to the
    diagonal of the projected covariance in pixel units squared. Depth is
    the opacity-normalized camera Z coordinate in meters.
    """

    def __init__(self, backend="torch"):
        if backend not in ("torch", "cuda"):
            raise ValueError(f"Unknown renderer backend: {backend}")
        self.backend = backend
        if backend == "cuda":
            from diff_gaussian_rasterization import GaussianRasterizer, GaussianRasterizationSettings
            self.rasterizer = GaussianRasterizer
            self.settings = GaussianRasterizationSettings

    def __call__(self, xyz, covariance, opacity, color, camera):
        if self.backend == "cuda":
            return self._cuda(xyz, covariance, opacity, color, camera)
        return self._torch(xyz, covariance, opacity, color, camera)

    def _torch(self, xyz, covariance, opacity, color, camera):
        uv, z = camera.project(xyz)
        R = camera.w2c[:3, :3]
        cam_cov = R @ covariance @ R.T
        p = xyz @ R.T + camera.w2c[:3, 3]
        safe_z = z.clamp_min(camera.near)
        zero = torch.zeros_like(z)
        jac = torch.stack([camera.K[0, 0] / safe_z, zero,
                           -camera.K[0, 0] * p[:, 0] / safe_z.square(), zero,
                           camera.K[1, 1] / safe_z,
                           -camera.K[1, 1] * p[:, 1] / safe_z.square()], -1).reshape(-1, 2, 3)
        cov2 = jac @ cam_cov @ jac.transpose(-1, -2) + torch.eye(2, device=xyz.device, dtype=xyz.dtype) * 0.3
        yy, xx = torch.meshgrid(torch.arange(camera.height, device=xyz.device, dtype=xyz.dtype),
                                torch.arange(camera.width, device=xyz.device, dtype=xyz.dtype), indexing="ij")
        delta = torch.stack([xx, yy], -1)[None] - uv[:, None, None]
        exponent = torch.einsum("nhwi,nij,nhwj->nhw", delta, torch.linalg.inv(cov2), delta)
        alpha = (opacity[:, 0, None, None] * torch.exp(-0.5 * exponent)).clamp(max=0.99)
        visible = (z > camera.near) & (z < camera.far)
        alpha = alpha * visible[:, None, None]
        # Match the CUDA rasterizer's alpha cutoff before sorting by depth.
        alpha = torch.where(alpha >= 1 / 255, alpha, torch.zeros_like(alpha))
        order = z.argsort()
        alpha = alpha[order]
        trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), 1 - alpha], 0), 0)[:-1]
        weights = alpha * trans
        rgb = torch.einsum("nhw,nc->hwc", weights, color[order])
        coverage = weights.sum(0)[..., None]
        depth = (weights * z[order, None, None]).sum(0)[..., None] / coverage.clamp_min(1e-8)
        return RenderOutput(rgb, depth, coverage)

    def _cuda(self, xyz, covariance, opacity, color, camera):
        if xyz.device.type != "cuda" or xyz.dtype != torch.float32:
            raise ValueError("cuda renderer requires float32 CUDA tensors")
        K, w, h = camera.K, camera.width, camera.height
        projection = xyz.new_zeros(4, 4)
        projection[0, 0], projection[1, 1] = 2 * K[0, 0] / w, 2 * K[1, 1] / h
        projection[0, 2], projection[1, 2] = (2 * K[0, 2] + 1) / w - 1, (2 * K[1, 2] + 1) / h - 1
        projection[2, 2] = camera.far / (camera.far - camera.near)
        projection[2, 3] = -camera.far * camera.near / (camera.far - camera.near)
        projection[3, 2] = 1
        settings = self.settings(image_height=h, image_width=w,
                                 tanfovx=float(w / (2 * K[0, 0])), tanfovy=float(h / (2 * K[1, 1])),
                                 bg=xyz.new_zeros(3), scale_modifier=1.0,
                                 viewmatrix=camera.w2c.T.contiguous(),
                                 projmatrix=(projection @ camera.w2c).T.contiguous(),
                                 sh_degree=0, campos=torch.linalg.inv(camera.w2c)[:3, 3].contiguous(),
                                 prefiltered=False, debug=False, antialiasing=False)
        raster = self.rasterizer(settings)
        screenspace = torch.zeros_like(xyz, requires_grad=True)
        # Retain the projected center gradients used for Gaussian refinement.
        screenspace.retain_grad()
        kwargs = dict(means3D=xyz.contiguous(), means2D=screenspace,
                      opacities=opacity.contiguous(), cov3D_precomp=pack_covariance(covariance).contiguous())
        rgb, radii, *_ = raster(colors_precomp=color.contiguous(), **kwargs)
        _, z = camera.project(xyz)
        # Composite camera Z and a constant one through the same color
        # channels to recover weighted depth and accumulated opacity.
        attributes = torch.stack([z, torch.ones_like(z), torch.zeros_like(z)], -1).contiguous()
        aux = raster(colors_precomp=attributes, **kwargs)[0].permute(1, 2, 0)
        # The zero-valued term connects rasterizer outputs to the Genesis
        # backward hook without changing the rendered values.
        if getattr(xyz, 'scene', None) is not None:
            scene_anchor = 0 * xyz.sum()
            rgb = rgb + scene_anchor
            aux = aux + scene_anchor
        alpha = aux[..., 1:2]
        return RenderOutput(rgb.permute(1, 2, 0), aux[..., :1] / alpha.clamp_min(1e-8),
                            alpha, screenspace, radii)

    def render_rgb(self, *args):
        return self(*args).rgb

    def render_depth(self, *args):
        return self(*args).depth

    def render_alpha(self, *args):
        return self(*args).alpha
