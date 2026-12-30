import copy
import unittest

import numpy as np
import torch

from src.data.gaussian_volume import VolumeGrid
from src.losses.reference_surface import ReferenceSurfaceLoss


def options():
    return dict(refresh_every=25, neighbors=9, minimum_neighbors=6,
        anchor_opacity=.2, target_opacity=.05, surface_band_voxels=2.,
        planarity_ratio=.15, line_ratio=.1, attachment_radius_spacing=1.,
        normal_cosine=.8, normal_std_ratio=.2, maximum_std_ratio=2., support_sigma=3.)


class ReferenceSurfaceTests(unittest.TestCase):
    def scene(self, outlier=False):
        x, y = np.meshgrid(np.arange(-4, 5)*.005, np.arange(-4, 5)*.005)
        xyz = torch.tensor(np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), 1), dtype=torch.float64)
        alpha = torch.full((len(xyz), 1), .8, dtype=xyz.dtype)
        if outlier:
            xyz = torch.cat((xyz, torch.tensor([[0., 0., .008]], dtype=xyz.dtype)))
            alpha = torch.cat((alpha, torch.tensor([[.1]], dtype=xyz.dtype)))
        coords = np.indices((41, 41, 21))[2]*.005-.05
        sdf = .01-np.abs(coords)
        domain = VolumeGrid(sdf, sdf>0, np.array([-.1, -.1, -.05]),
            np.full(3, .005), dict(snapshot_id='test_surface'))
        return xyz, alpha, domain

    def test_planar_surface_zero_and_translation_invariant(self):
        xyz, alpha, domain = self.scene()
        loss = ReferenceSurfaceLoss(options());loss.rebuild(xyz, alpha, domain, .03, 0)
        scale = torch.tensor([.003, .003, .0002], dtype=xyz.dtype).expand(len(xyz), 3)
        rotation = torch.eye(3, dtype=xyz.dtype).expand(len(xyz), 3, 3)
        self.assertGreater(loss.report['edges'], 0)
        for positions in [xyz, xyz+torch.tensor([.3, -.2, .4])]:
            for term in loss(positions, scale, rotation).values():
                self.assertLess(float(term), 1e-12)

    def test_outlier_and_thickness_gradients_with_directional_difference(self):
        xyz, alpha, domain = self.scene(True)
        loss = ReferenceSurfaceLoss(options());loss.rebuild(xyz, alpha, domain, .03, 0)
        xyz = xyz.requires_grad_()
        scale = torch.tensor([.002, .002, .0002], dtype=xyz.dtype).repeat(len(xyz), 1)
        scale[-1, 2] = .004
        scale.requires_grad_()
        rotation = torch.eye(3, dtype=xyz.dtype).expand(len(xyz), 3, 3)
        def objective(x, s):
            terms=loss(x, s, rotation)
            return terms['plane']+terms['thickness']
        value=objective(xyz, scale);value.backward()
        self.assertGreater(xyz.grad[-1, 2], 0)
        self.assertGreater(scale.grad[-1, 2], 0)
        dx=torch.zeros_like(xyz);dx[-1, 2]=.3
        ds=torch.zeros_like(scale);ds[-1, 2]=.2
        analytic=(xyz.grad*dx).sum()+(scale.grad*ds).sum()
        eps=1e-7
        numerical=(objective(xyz.detach()+eps*dx,scale.detach()+eps*ds)-
                   objective(xyz.detach()-eps*dx,scale.detach()-eps*ds))/(2*eps)
        torch.testing.assert_close(analytic,numerical,atol=1e-7,rtol=1e-5)

    def test_cache_resume_and_no_random_draws(self):
        xyz, alpha, domain = self.scene()
        state=torch.get_rng_state().clone()
        loss=ReferenceSurfaceLoss(options());loss.rebuild(xyz,alpha,domain,.03,50)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        restored=ReferenceSurfaceLoss(options());restored.load_state_dict(copy.deepcopy(loss.state_dict()),'cpu')
        self.assertFalse(restored.needs_rebuild(74,len(xyz)))
        self.assertTrue(restored.needs_rebuild(75,len(xyz)))
        for name in loss.graph:torch.testing.assert_close(restored.graph[name],loss.graph[name],rtol=0,atol=0)
        restored.invalidate();self.assertTrue(restored.needs_rebuild(50,len(xyz)))


if __name__=='__main__':unittest.main()
