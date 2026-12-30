import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.representation.dual_gaussian import HexPlaneAttributeField, compose_gaussians
from src.representation.mpm_asset import MPMAsset


class DualGaussianTests(unittest.TestCase):
    def test_negative_capacity_preserves_zero_and_positive_outputs(self):
        config=dict(scene=dict(length_scale=1.,time_scale=1.),pidg=dict(bound=1.6))
        old=HexPlaneAttributeField(config)
        new=HexPlaneAttributeField(dict(config,hexplane=dict(log_scale_negative_limit=.7,opacity_negative_limit=4.)))
        new.load_state_dict(old.state_dict())
        xyz=torch.tensor([[.1,.2,.3]])
        torch.testing.assert_close(old(xyz,0,30).log_scale,new(xyz,0,30).log_scale,rtol=0,atol=0)
        with torch.no_grad():
            old.head[-1].bias.copy_(torch.tensor([-2.,1.,0.,.2,.3,.4,-2.,.1,.2,.3]))
        new.load_state_dict(old.state_dict())
        a,b=old(xyz,0,30),new(xyz,0,30)
        torch.testing.assert_close(b.log_scale[:,1:],a.log_scale[:,1:],rtol=0,atol=0)
        torch.testing.assert_close(b.log_scale[:,0],a.log_scale[:,0]*(.7/.12))
        torch.testing.assert_close(b.opacity_logit,a.opacity_logit*4)
        torch.testing.assert_close(b.color,a.color,rtol=0,atol=0)
        torch.testing.assert_close(b.rotation,a.rotation,rtol=0,atol=0)

    def test_double_covariance_checkpoint_loads_in_render_precision(self):
        arrays = dict(xyz0=np.zeros((1, 3), np.float32), cov0=np.eye(3)[None]*.01,
            particle_xyz0=np.zeros((1, 3), np.float32), volume0=np.ones((1, 1), np.float32),
            mass=np.ones((1, 1), np.float32), particle_id=np.zeros(1, np.int64),
            gaussian_cluster_id=np.zeros(1, np.int64), cluster_binding_indices=np.zeros((1, 1), np.int64),
            cluster_binding_weights=np.ones((1, 1), np.float32))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'asset.npz'
            np.savez_compressed(path, **arrays)
            asset = MPMAsset(directory)
            self.assertEqual(asset.arrays['cov0'].dtype, torch.float32)
            xyz, covariance = asset.deform(asset.particles.xyz0, torch.eye(3)[None])
            torch.testing.assert_close(covariance, torch.from_numpy(arrays['cov0']).float())
            self.assertEqual(xyz.dtype, covariance.dtype)
            with np.load(path) as stored:
                self.assertEqual(stored['cov0'].dtype, np.float64)

    def test_transport_canonical_and_attribute_gradients(self):
        config = dict(scene=dict(length_scale=1., time_scale=1.), pidg=dict(bound=1.6))
        field = HexPlaneAttributeField(config)
        canonical = torch.tensor([[.1, 0., 0.], [0., .1, 0.]], requires_grad=True)
        arrays = dict(xyz0=canonical, cov0=torch.eye(3).repeat(2, 1, 1) * .01,
            opacity=torch.full((2, 1), .7), color=torch.full((2, 3), .3),
            particle_xyz0=torch.zeros(1, 3), volume0=torch.ones(1, 1), mass=torch.ones(1, 1),
            particle_id=torch.zeros(1, dtype=torch.long), cluster_centers=torch.zeros(1, 3),
            cluster_binding_indices=torch.zeros(1, 1, dtype=torch.long),
            cluster_binding_weights=torch.ones(1, 1), gaussian_cluster_id=torch.zeros(2, dtype=torch.long))
        asset = MPMAsset.from_tensors(arrays, 'cpu')
        position = torch.tensor([[.02, .03, .04]], requires_grad=True)
        F = torch.diag(torch.tensor([1.2, .9, 1.1]))[None].requires_grad_()
        xyz, affine = asset.positions_and_affine(position, F)
        attrs = field(canonical, 3, 30)
        xyz, cov, opacity, color = compose_gaussians(asset, xyz, affine, attrs, 'mpm_cov')
        torch.testing.assert_close(xyz, position + canonical @ F[0].T)
        torch.testing.assert_close(cov, F @ arrays['cov0'] @ F.transpose(-1, -2))
        torch.testing.assert_close(opacity, arrays['opacity'])
        torch.testing.assert_close(color, torch.zeros_like(color))
        objective = xyz.square().sum() + cov.square().sum() + opacity.sum() + color.sum()
        objective.backward()
        for gradient in [canonical.grad, position.grad, F.grad, field.head[-1].weight.grad]:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.norm().item(), 0.)
        direction = torch.tensor([[.2, -.1, .4], [-.1, .2, .1]])
        analytic = (canonical.grad * direction).sum()
        def score(points):
            return (position.detach() + points @ F.detach()[0].T).square().sum()
        eps = 1e-3
        numeric = (score(canonical.detach() + eps * direction) -
                   score(canonical.detach() - eps * direction)) / (2 * eps)
        torch.testing.assert_close(analytic, numeric, atol=2e-5, rtol=2e-4)


if __name__ == '__main__':
    unittest.main()
