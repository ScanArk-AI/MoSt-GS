"""Bind independently sampled visual Gaussians and material points in reference space."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..data.gaussian_volume import load_gaussians, estimate_reference_domain
from ..data.pbs_sampling import sample_pbs
from ..utils import write_json


@dataclass
class MPMParticles:
    xyz0: torch.Tensor
    volume0: torch.Tensor
    mass: torch.Tensor
    persistent_id: torch.Tensor


class MPMAsset:
    def __init__(self, path, device='cpu'):
        self.path = Path(path)
        with np.load(self.path / 'asset.npz', allow_pickle=False) as f:
            self.arrays = {k: torch.as_tensor(f[k].copy(), device=device) for k in f.files}
        self._set_particles()

    @classmethod
    def from_tensors(cls, arrays, device):
        obj = cls.__new__(cls)
        obj.arrays = {k: v.to(device) for k, v in arrays.items()}
        obj._set_particles()
        return obj

    def _set_particles(self):
        a = self.arrays
        # Use the position dtype for transport and rendering. Checkpoints retain
        # the higher precision used to construct the reference volume.
        a['cov0'] = a['cov0'].to(dtype=a['xyz0'].dtype)
        self.particles = MPMParticles(a['particle_xyz0'], a['volume0'], a['mass'], a['particle_id'])

    def deform(self, positions, F):
        """Transport the Gaussian centers and base covariances (Eqs. 5–6).

        For the cluster assigned to g, A_g is the weighted sum of particle
        deformation gradients. The base covariance is A_g Sigma_g^0 A_g^T.
        """
        xyz, affine = self.positions_and_affine(positions, F)
        covariance = affine @ self.arrays['cov0'] @ affine.transpose(-1, -2)
        return xyz, covariance

    def positions_and_affine(self, positions, F):
        """Return x_g(t) and A_g(t) from the local affine maps in Eqs. (5)–(6)."""
        a = self.arrays
        # Cluster weights stay fixed within a stage. Each Gaussian uses the
        # weights of its assigned cluster and its own reference offset.
        cluster = a['gaussian_cluster_id'].long()
        idx = a['cluster_binding_indices'].long()[cluster]
        w = a['cluster_binding_weights'][cluster]
        offset = a['xyz0'][:, None] - a['particle_xyz0'][idx]
        local_F = F[idx]
        xyz = ((positions[idx] + (local_F @ offset[..., None])[..., 0]) * w[..., None]).sum(1)
        affine = (local_F * w[..., None, None]).sum(1)
        return xyz, affine


    def view_colors(self, xyz, camera):
        a = self.arrays
        if 'sh_dc' not in a:
            return a['color']
        # PIDG evaluates the spherical harmonics along the camera ray.
        # The PLY stores the higher-order coefficients by color channel.
        from external.pidg.utils.sh_utils import eval_sh
        dc = a['sh_dc'][:, :, None]
        rest = a.get('sh_rest')
        sh = torch.cat([dc, rest.reshape(len(xyz), 3, -1)], -1) if rest is not None else dc
        degree = int(np.sqrt(sh.shape[-1])) - 1
        if (degree + 1)**2 != sh.shape[-1] or not 0 <= degree <= 4:
            raise ValueError('PIDG spherical harmonics must contain complete bands of degree 0..4')
        direction = xyz - torch.linalg.inv(camera.w2c)[:3, 3]
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if 'sh_world_to_local' in a:
            direction = direction @ a['sh_world_to_local']
        return (eval_sh(degree, sh, direction) + .5).clamp_min(0)


def build_clustered_mpm_asset(gaussian_path, output, spacing, voxel_size, threshold, density,
                              iterations=200, binding_neighbors=8,
                              support_sigma=3., volume_options=None, reference_domain=None):
    """Sample the reference body with PBS and initialize the Gaussian bindings."""
    if not np.isfinite(density) or density <= 0 or binding_neighbors < 1:
        raise ValueError('Need positive material density and binding neighbor count')
    gs = load_gaussians(gaussian_path)
    volume = reference_domain if reference_domain is not None else estimate_reference_domain(
        gs, dict(spacing=spacing, voxel_size=voxel_size, threshold=threshold,
                 support_sigma=support_sigma, volume_options=volume_options or {}),
        snapshot_id=str(gaussian_path))
    points, sampling_report = sample_pbs(volume, spacing, iterations)
    if len(points) < 4:
        raise ValueError('Point-cloud occupancy produced fewer than four PBS points')
    # Each material point anchors a cluster. The default neighborhood
    # uses the anchor and up to seven neighbors in order of distance.
    # A distance floor keeps the inverse-square weight finite at the anchor.
    k = min(binding_neighbors, len(points))
    distances, indices = cKDTree(points).query(points, k=k)
    distances, indices = distances.reshape(len(points), k), indices.reshape(len(points), k)
    weights = 1 / np.maximum(distances, 1e-6 * spacing)**2
    weights /= weights.sum(1, keepdims=True)
    # Gaussians share the normalized inverse-square weights of their nearest anchor.
    cluster_id = cKDTree(points).query(gs['xyz0'])[1].astype(np.int64)
    reference_volume = volume.report['reference_volume_m3']
    # Equal reference volumes give each point mass rho * V0 / N (Sec. 4.1).
    v0 = np.full((len(points), 1), reference_volume / len(points), np.float32)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    arrays = {key: value.astype(np.float32) for key, value in gs.items()}
    np.savez_compressed(out/'asset.npz', **arrays,
        particle_xyz0=points.astype(np.float32), volume0=v0, mass=v0*density,
        particle_id=np.arange(len(points), dtype=np.int64),
        cluster_centers=points.astype(np.float32),
        cluster_binding_indices=indices.astype(np.int64),
        cluster_binding_weights=weights.astype(np.float32),
        gaussian_cluster_id=cluster_id)
    np.savez_compressed(out/'volume.npz', sdf=volume.sdf.astype(np.float32),
                        occupied=volume.occupied, origin=volume.origin, step=volume.step)
    write_json(out/'report.json', dict(gaussian_source=str(Path(gaussian_path).resolve()),
        geometry=volume.report, sampling=sampling_report, particles=len(points),
        initial_gaussians=len(cluster_id), clusters=len(points),
        binding='nearest persistent cluster in canonical coordinates; fixed cluster-to-PBS blend',
        mesh_used_for_pbs=False))
    return out
