"""Apply optional surface penalties to the reference Gaussians (Sec. 4.4).

Build local planar patches near the estimated boundary of the reference
body. Hold the neighborhood assignments and weights fixed between graph
updates. Interior Gaussians outside the surface band remain unconstrained
by these terms.
"""
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from ..data.gaussian_volume import reference_sdf_values


class ReferenceSurfaceLoss:
    def __init__(self, options):
        self.options = dict(options)
        self.graph = None
        self.dirty = True
        self.report = {}

    def invalidate(self):
        self.dirty = True

    def needs_rebuild(self, step, count):
        return (self.dirty or self.graph is None or self.report['gaussians'] != count
                or step-self.report['completed_updates'] >= self.options['refresh_every'])

    @torch.no_grad()
    def rebuild(self, xyz, opacity, domain, spacing, completed_updates):
        started = time.perf_counter()
        x = xyz.detach().cpu().numpy().astype(np.float64)
        alpha = opacity.detach().cpu().numpy().reshape(-1).astype(np.float64)
        phi, _ = reference_sdf_values(x, domain)
        eps = .5*np.linalg.norm(domain.step)
        band = self.options['surface_band_voxels']*float(domain.step.max())
        anchors = np.flatnonzero((alpha >= self.options['anchor_opacity']) & (phi >= -eps) & (phi <= band))
        k = self.options['neighbors']
        if len(anchors) < k:
            raise ValueError('Reference surface has too few supported Gaussian anchors')
        distances, local = cKDTree(x[anchors]).query(x[anchors], k=k)
        neighbors = anchors[local]
        weights = alpha[neighbors]*(distances <= spacing)
        enough = (weights > 0).sum(1) >= self.options['minimum_neighbors']
        weights /= weights.sum(1, keepdims=True)
        center = (x[neighbors]*weights[..., None]).sum(1)
        offset = x[neighbors]-center[:, None]
        covariance = np.einsum('nki,nkj,nk->nij', offset, offset, weights)
        eigenvalues, axes = np.linalg.eigh(covariance)
        valid = (enough & (eigenvalues[:, 1] > (float(domain.step.min())*.01)**2)
                 & (eigenvalues[:, 0] <= self.options['planarity_ratio']*eigenvalues[:, 1])
                 & (eigenvalues[:, 1] >= self.options['line_ratio']*eigenvalues[:, 2]))
        patches = np.flatnonzero(valid)
        if not len(patches):
            raise ValueError('Reference surface has no reliable planar patches')
        anchor_ids = anchors[patches]
        normals = axes[patches, :, 0]
        length = np.sqrt(eigenvalues[patches, 1:].sum(1)).clip(float(domain.step.min())*.1)
        target = np.flatnonzero((alpha >= self.options['target_opacity'])
                               & (phi >= -spacing) & (phi <= band+spacing))
        distance, assignment = cKDTree(x[anchor_ids]).query(x[target])
        keep = distance <= self.options['attachment_radius_spacing']*spacing
        target, assignment = target[keep], assignment[keep]
        if not len(target):
            raise ValueError('Reference surface has no supported Gaussian targets')
        confidence = 1-eigenvalues[patches, 0]/eigenvalues[patches, 1]
        target_weight = alpha[target]*confidence[assignment]
        # Connect nearby reference patches with aligned normals to measure gaps.
        inverse = np.full(len(x), -1, dtype=np.int64)
        inverse[anchor_ids] = np.arange(len(anchor_ids))
        left = np.repeat(anchor_ids, k)
        right = neighbors[patches].reshape(-1)
        right_patch = inverse[right]
        left_patch = np.repeat(np.arange(len(patches)), k)
        edge_length = np.linalg.norm(x[left]-x[right], axis=1)
        aligned = np.zeros(len(left), dtype=bool)
        exists = right_patch >= 0
        aligned[exists] = np.abs((normals[left_patch[exists]]*normals[right_patch[exists]]).sum(1)) >= self.options['normal_cosine']
        use = exists & aligned & (edge_length > 1e-6*spacing) & (edge_length <= .5*spacing)
        edges = np.unique(np.sort(np.stack((left[use], right[use]), 1), axis=1), axis=0)
        if len(edges):
            midpoint = .5*(x[edges[:, 0]]+x[edges[:, 1]])
            inside, _ = reference_sdf_values(midpoint, domain)
            edges = edges[inside >= -eps]
        edge_length = np.linalg.norm(x[edges[:, 0]]-x[edges[:, 1]], axis=1)
        edge_weight = np.sqrt(alpha[edges[:, 0]]*alpha[edges[:, 1]])
        arrays = dict(target=target, neighbors=neighbors[patches][assignment],
            neighbor_weight=weights[patches][assignment], normal=normals[assignment],
            length=length[assignment], weight=target_weight, edges=edges,
            edge_length=edge_length, edge_weight=edge_weight)
        self.graph = {key: torch.as_tensor(value, device=xyz.device,
            dtype=torch.long if key in ('target', 'neighbors', 'edges') else xyz.dtype)
            for key, value in arrays.items()}
        self.dirty = False
        self.report = dict(completed_updates=int(completed_updates), gaussians=len(x),
            anchors=len(anchor_ids), targets=len(target), edges=len(edges),
            target_fraction=len(target)/len(x), median_patch_length_m=float(np.median(length)),
            domain_snapshot_id=domain.report['snapshot_id'], rebuild_s=time.perf_counter()-started,
            supervision='current reference GS geometry/opacity and shared voxel domain; no GT geometry')

    def __call__(self, xyz, scaling, rotation):
        g, o = self.graph, self.options
        ids = g['target']
        center = (xyz[g['neighbors']]*g['neighbor_weight'][..., None]).sum(1)
        residual = ((xyz[ids]-center)*g['normal']).sum(1)/g['length']
        plane = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.25, reduction='none')
        # Compute thickness and directional radii from rotation and scale
        # to preserve precision along thin axes.
        local_normal = torch.einsum('ni,nij->nj', g['normal'], rotation[ids])
        normal_std = torch.linalg.vector_norm(local_normal*scaling[ids], dim=1)
        thick = torch.relu(normal_std/g['length']-o['normal_std_ratio'])
        extent = torch.relu(scaling[ids].amax(1)/g['length']-o['maximum_std_ratio'])
        def weighted(value, weight):
            return (value*weight).sum()/weight.sum()
        terms = dict(plane=weighted(plane, g['weight']),
            thickness=weighted(F.smooth_l1_loss(thick, torch.zeros_like(thick), reduction='none'), g['weight']),
            extent=weighted(F.smooth_l1_loss(extent, torch.zeros_like(extent), reduction='none'), g['weight']))
        edges = g['edges']
        if len(edges):
            delta = xyz[edges[:, 1]]-xyz[edges[:, 0]]
            distance = torch.linalg.vector_norm(delta, dim=1)
            direction = delta/distance.clamp_min(1e-12)[:, None]
            radii = []
            for endpoint in (0, 1):
                idx = edges[:, endpoint]
                local = torch.einsum('ni,nij->nj', direction, rotation[idx])
                radii.append(o['support_sigma']/torch.linalg.vector_norm(local/scaling[idx].clamp_min(1e-12), dim=1).clamp_min(1e-12))
            gap = torch.relu((distance-radii[0]-radii[1])/g['edge_length'])
            terms['gap'] = weighted(F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction='none'), g['edge_weight'])
        else:
            terms['gap'] = xyz.sum()*0
        return terms

    def state_dict(self):
        return dict(graph={k:v.detach().cpu().clone() for k,v in self.graph.items()} if self.graph else None,
                    dirty=self.dirty, report=self.report)

    def load_state_dict(self, state, device):
        self.graph = {k:v.to(device) for k,v in state['graph'].items()} if state['graph'] else None
        self.dirty, self.report = state['dirty'], state['report']
