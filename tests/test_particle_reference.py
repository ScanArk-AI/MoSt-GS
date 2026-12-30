import unittest

import torch

from src.data.schema import look_at, Camera
from src.rendering.gaussian_renderer import GaussianRenderer
from src.representation.mpm_asset import MPMAsset
from src.representation.particle_reference import ParticleReferenceGeometry, project_gaussian_material_support


class ParticleReferenceTests(unittest.TestCase):
    def test_material_support_changes_centers_without_pruning_or_changing_physics(self):
        p = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        visual = torch.nn.Parameter(p + torch.tensor([[.03, .04, 0.], [.2, 0., 0.],
                                                      [0., 0., 0.], [0., 0., -.3]]))
        arrays = dict(xyz0=visual, cov0=torch.eye(3).repeat(4, 1, 1) * .01,
            opacity=torch.full((4, 1), .8), particle_xyz0=p.clone(),
            volume0=torch.full((4, 1), .001), mass=torch.ones(4, 1), particle_id=torch.arange(4),
            cluster_centers=p.clone(), cluster_binding_indices=torch.arange(4)[:, None],
            cluster_binding_weights=torch.ones(4, 1), gaussian_cluster_id=torch.arange(4))
        before = {k: v.detach().clone() for k, v in arrays.items()}
        report = project_gaussian_material_support(visual, p, arrays['gaussian_cluster_id'], .06)
        self.assertEqual(report['projected_gaussians'], 2)
        self.assertTrue(torch.equal(visual[[0, 2]], before['xyz0'][[0, 2]]))
        self.assertLessEqual((visual - p).norm(dim=-1).max().item(), .060001)
        for key in arrays.keys() - {'xyz0'}:
            torch.testing.assert_close(arrays[key], before[key])
        self.assertTrue(visual.is_leaf and visual.requires_grad)
        self.assertEqual(len(visual), 4)

    def test_material_support_co_moves_with_reference_and_preserves_rigid_transport_and_rgb_gradients(self):
        p = torch.tensor([[-.04, 0., .02], [.04, 0., .02], [0., .03, -.02], [0., -.03, -.02]])
        visual = torch.nn.Parameter(p + torch.tensor([.09, .01, 0.]))
        a = dict(xyz0=visual, cov0=torch.eye(3).repeat(4, 1, 1) * .02**2,
            color=torch.tensor([[.9, .2, .1], [.2, .8, .3], [.1, .2, .9], [.8, .7, .2]]),
            opacity=torch.full((4, 1), .8), particle_xyz0=p,
            volume0=torch.full((4, 1), .001), mass=torch.ones(4, 1), particle_id=torch.arange(4),
            cluster_centers=p.clone(), cluster_binding_indices=torch.arange(4)[:, None],
            cluster_binding_weights=torch.ones(4, 1), gaussian_cluster_id=torch.arange(4))
        project_gaussian_material_support(visual, p, a['gaussian_cluster_id'], .06)
        base = MPMAsset.from_tensors(a, 'cpu')
        geometry = ParticleReferenceGeometry(base)
        with torch.no_grad():
            geometry.positions[0] += torch.tensor([.02, -.01, .01])
        asset = geometry(base)
        torch.testing.assert_close(asset.arrays['xyz0'] - asset.arrays['cluster_centers'], visual - p)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        translation = torch.tensor([.01, .01, 0.])
        xyz, cov = asset.deform(asset.particles.xyz0 @ rotation.T + translation,
                               rotation.expand(4, -1, -1))
        torch.testing.assert_close(xyz, asset.arrays['xyz0'] @ rotation.T + translation)
        camera = Camera.from_dict(look_at([.3, .2, .4], [0., 0., 0.], 24, 24, 40., 'test').as_dict())
        image = GaussianRenderer('torch')(xyz, cov, asset.arrays['opacity'], asset.arrays['color'], camera)
        image.rgb.square().mean().backward()
        for grad in (visual.grad, geometry.positions.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

    def test_projected_adam_keeps_centers_trainable_after_reaching_support_boundary(self):
        centers = torch.zeros(1, 3)
        xyz = torch.nn.Parameter(torch.zeros(1, 3))
        ids = torch.zeros(1, dtype=torch.long)
        optimizer = torch.optim.Adam([xyz], lr=.02)
        for target, count in [(torch.tensor([[.2, 0., 0.]]), 10), (torch.zeros(1, 3), 80)]:
            for _ in range(count):
                optimizer.zero_grad()
                (xyz - target).square().sum().backward()
                optimizer.step()
                project_gaussian_material_support(xyz, centers, ids, .06)
                self.assertLessEqual(xyz.norm().item(), .060001)
        self.assertLess(xyz.norm().item(), .01)

    def test_local_reference_motion_co_transports_visual_geometry_and_receives_rgb_gradient(self):
        p=torch.tensor([[-.04,0.,.02],[.04,0.,.02],[0.,.03,-.02],[0.,-.03,-.02]])
        a=dict(xyz0=p.clone(),cov0=torch.eye(3).repeat(4,1,1)*.02**2,
            color=torch.tensor([[.9,.2,.1],[.2,.8,.3],[.1,.2,.9],[.8,.7,.2]]),opacity=torch.full((4,1),.8),
            particle_xyz0=p,volume0=torch.full((4,1),.001),mass=torch.ones(4,1),particle_id=torch.arange(4),
            cluster_centers=p.clone(),cluster_binding_indices=torch.arange(4)[:,None],
            cluster_binding_weights=torch.ones(4,1),gaussian_cluster_id=torch.arange(4))
        base=MPMAsset.from_tensors(a,'cpu')
        geometry=ParticleReferenceGeometry(base)
        with torch.no_grad():geometry.positions[0,0] -= .01
        asset=geometry(base)
        xyz,cov=asset.deform(asset.particles.xyz0,torch.eye(3).repeat(4,1,1))
        torch.testing.assert_close(xyz,geometry.positions)
        torch.testing.assert_close(cov,a['cov0'])
        for key in ['volume0','mass','particle_id']:torch.testing.assert_close(asset.arrays[key],a[key])
        camera=Camera.from_dict(look_at([.3,.2,.4],[0.,0.,0.],24,24,40.,'test').as_dict())
        image=GaussianRenderer('torch')(xyz,cov,asset.arrays['opacity'],asset.arrays['color'],camera)
        image.rgb.square().mean().backward()
        self.assertTrue(torch.isfinite(geometry.positions.grad).all())
        self.assertGreater(geometry.positions.grad.norm().item(),0)
