"""Optimize the reference positions of material points and update Gaussian centers.

Equation (3) adds the weighted displacement of the material points to each
trainable visual coordinate. Volumes and masses stay fixed within a stage.
PBS recomputes them when a new stage begins.
"""
from scipy.spatial import cKDTree
import torch
from torch import nn

from .mpm_asset import MPMAsset


@torch.no_grad()
def project_gaussian_material_support(xyz, cluster_centers, cluster_ids, radius):
    """Limit the distance from a visual coordinate to its assigned anchor.

    When enabled, this projection changes only visual coordinates. The shared
    displacement in Eq. (3) moves the center and its anchor together.
    """
    center = cluster_centers[cluster_ids.long()]
    offset = xyz - center
    distance = offset.norm(dim=-1, keepdim=True)
    bounded = offset * (radius / distance.clamp_min(radius))
    xyz.copy_(torch.where(distance > radius, center + bounded, xyz))
    return dict(radius_m=float(radius),
                projected_gaussians=int((distance[:, 0] > radius).sum()),
                projected_fraction=float((distance[:, 0] > radius).float().mean()),
                offset_rms_before_m=float(distance.square().mean().sqrt()),
                offset_p95_before_m=float(torch.quantile(distance.flatten(), .95)),
                projection_rms_m=float((xyz-center-offset).square().sum(-1).mean().sqrt()),
                projection_max_m=float((xyz-center-offset).norm(dim=-1).max()),
                maximum_offset_before_m=float(distance.max()),
                maximum_offset_after_m=float((xyz - center).norm(dim=-1).max()))


class ParticleReferenceGeometry(nn.Module):
    def __init__(self, asset):
        super().__init__()
        reference = asset.particles.xyz0.detach().clone()
        self.register_buffer('reference', reference)
        self.positions = nn.Parameter(reference.clone())
        k = min(9, len(reference))
        neighbors = cKDTree(reference.cpu().numpy()).query(reference.cpu().numpy(), k=k)[1][:, 1:]
        self.register_buffer('neighbors', torch.as_tensor(neighbors, device=reference.device, dtype=torch.long))

    def cluster_displacement(self, asset):
        index = asset.arrays['cluster_binding_indices'].long()
        weight = asset.arrays['cluster_binding_weights']
        return ((self.positions-self.reference)[index]*weight[..., None]).sum(1)

    @torch.no_grad()
    def rebind_visual_centers(self, xyz, old_ids, new_ids, asset):
        """Preserve reference centers when assigning new clusters.

        Clones and split children inherit the parent cluster. Adjust the visual
        coordinates to compensate for the change in cluster displacement.
        """
        delta = self.cluster_displacement(asset)
        target = xyz + delta[old_ids.long()]
        xyz.copy_(target - delta[new_ids.long()])
        error = (xyz + delta[new_ids.long()] - target).norm(dim=-1)
        return dict(canonical_transfer_rms_m=float(error.square().mean().sqrt()),
                    canonical_transfer_max_m=float(error.max()),
                    changed_bindings=int((old_ids != new_ids).sum()))

    def forward(self, asset):
        a = dict(asset.arrays)
        # Measure each correction from the PBS sample at the start of this stage.
        cluster_delta = self.cluster_displacement(asset)
        a['xyz0'] = a['xyz0'] + cluster_delta[a['gaussian_cluster_id'].long()]
        a['cluster_centers'] = a['cluster_centers'] + cluster_delta
        a['particle_xyz0'] = self.positions
        return MPMAsset.from_tensors(a, self.reference.device)

    def regularization(self, length_scale, spacing):
        displacement = self.positions - self.reference
        anchor = (displacement / length_scale).square().mean()
        smoothness = ((displacement[:, None] - displacement[self.neighbors]) / spacing).square().mean()
        return anchor, smoothness

    def report(self):
        displacement = (self.positions - self.reference).detach()
        return dict(particles=len(self.positions),
                    displacement_rms_m=float(displacement.square().sum(-1).mean().sqrt()),
                    displacement_max_m=float(displacement.norm(dim=-1).max()))
