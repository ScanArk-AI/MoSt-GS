import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.gaussian_volume import gaussian_volume, load_gaussians, VolumeGrid, covariance_from_gaussian_factors
from src.data.pbs_sampling import sample_pbs, interpolate_sdf, cubic_kernel, corrections
from src.representation.mpm_asset import build_clustered_mpm_asset, MPMAsset
from src.data.schema import look_at, Camera


def gaussian_fixture():
    return dict(xyz0=np.zeros((1, 3)), cov0=np.eye(3)[None] * .06**2,
                opacity=np.array([[.8]]), color=np.array([[.2, .5, .8]]))


class GaussianVolumeTests(unittest.TestCase):
    def test_physical_footprint_closes_subvoxel_shell_without_changing_visuals(self):
        axis=np.linspace(-.08,.08,17)
        points=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
        points=points[np.max(np.abs(points),axis=1)>.079]
        cov=np.repeat((np.eye(3)*.0002**2)[None],len(points),0)
        g=dict(xyz0=points,cov0=cov.copy(),opacity=np.full((len(points),1),.8),color=np.ones((len(points),3)))
        physical=gaussian_volume(g,.008,.2,minimum_std=.005,closing_radius=.008,largest_component=True)
        center=np.rint((np.zeros(3)-physical.origin)/physical.step).astype(int)
        self.assertTrue(physical.occupied[tuple(center)])
        self.assertEqual(physical.report['connected_components'],1)
        np.testing.assert_array_equal(g['cov0'],cov)

    def test_thin_covariance_preserves_positive_variance_before_export_rounding(self):
        log_scaling = np.array([[-3., -4., -16.]], dtype=np.float32)
        quaternion = np.array([[1., .3, .5, .2]], dtype=np.float32)
        covariance = covariance_from_gaussian_factors(log_scaling, quaternion)
        self.assertEqual(covariance.dtype, np.float64)
        expected = np.sort(np.exp(2 * log_scaling.astype(np.float64)), axis=-1)
        eigenvalues = np.linalg.eigvalsh(covariance)
        np.testing.assert_allclose(eigenvalues, expected, rtol=1e-5, atol=1e-18)
        self.assertTrue((eigenvalues > 0).all())
        fixture = gaussian_fixture()
        fixture['cov0'] = covariance
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'thin.npz'
            np.savez_compressed(path, **fixture)
            loaded = load_gaussians(path)
            np.testing.assert_array_equal(loaded['cov0'], covariance)

    def test_analytic_sphere_and_overlapping_volume(self):
        g = gaussian_fixture()
        grid = gaussian_volume(g, .004, .2)
        r = .06 * np.sqrt(2 * np.log(4))
        exact = 4 / 3 * np.pi * r**3
        self.assertLess(abs(grid.report['reference_volume_m3'] / exact - 1), .015)
        duplicated = {k: np.repeat(a, 2, axis=0) for k, a in g.items()}
        overlapping = gaussian_volume(duplicated, .004, .2)
        self.assertLess(overlapping.report['reference_volume_m3'], 2 * grid.report['reference_volume_m3'])
        self.assertEqual(grid.report['filled_interior_voxels'], 0)

    def test_pbs_sdf_gradient_and_pair_symmetry(self):
        origin, step = np.array([-2., 1., 3.]), np.array([.3, .5, .7])
        grid = np.indices((5, 6, 7)).transpose(1, 2, 3, 0) * step + origin
        normal = np.array([2., -3., 4.])
        points = origin + np.array([[1.3, 2.4, 3.6], [.1, .2, .3]]) * step
        phi, grad = interpolate_sdf(points, grid @ normal + 5, origin, step)
        np.testing.assert_allclose(phi, points @ normal + 5, atol=1e-12)
        np.testing.assert_allclose(grad, np.broadcast_to(normal, grad.shape), atol=1e-12)
        d = np.array([.1, .4, .7, .9])
        fd = (cubic_kernel(d + 1e-6, 1)[0] - cubic_kernel(d - 1e-6, 1)[0]) / 2e-6
        np.testing.assert_allclose(cubic_kernel(d, 1)[1], fd, atol=1e-8)
        p = np.array([[0., 0., 0.], [.15, 0., 0.], [.9, .1, 0.]])
        parts = corrections(p, np.ones(3), np.tile([0., 1., 0.], (3, 1)), .1)
        self.assertLess(parts[0][0, 0], 0)
        np.testing.assert_allclose(parts[0][0], -parts[0][1])
        np.testing.assert_allclose(parts[2][0], -parts[2][1])

    def test_solid_prior_fills_closed_shell_but_not_open_shell(self):
        # Tile a closed shell with Gaussians to test voxel filling.
        axis = np.linspace(-.08, .08, 9)
        xyz = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        xyz = xyz[np.max(np.abs(xyz), axis=1) > .079]
        g = dict(xyz0=xyz, cov0=np.repeat((np.eye(3) * .012**2)[None], len(xyz), 0),
                 opacity=np.full((len(xyz), 1), .8), color=np.ones((len(xyz), 3)))
        closed = gaussian_volume(g, .008, .2)
        self.assertGreater(closed.report['filled_interior_voxels'], 0)
        keep = xyz[:, 0] < .079  # Open one face of the shell.
        opened = gaussian_volume({k: a[keep] for k, a in g.items()}, .008, .2)
        self.assertEqual(opened.report['filled_interior_voxels'], 0)

    def test_asset_mass_binding_affine_exactness_and_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'gaussians.npz', Path(tmp) / 'asset'
            np.savez(source, **gaussian_fixture())
            build_clustered_mpm_asset(source, output, .035, .006, .2, 870., iterations=20)
            report = json.loads((output / 'report.json').read_text())
            self.assertEqual(report['sampling']['outside_voxel_solid_count'], 0)
            asset = MPMAsset(output)
            torch.testing.assert_close(asset.particles.mass, asset.particles.volume0 * 870.)
            self.assertAlmostEqual(float(asset.particles.volume0.sum()), report['geometry']['reference_volume_m3'])
            self.assertNotAlmostEqual(float(asset.particles.volume0[0, 0]), report['sampling']['auxiliary_particle_volume_m3'])
            ref = asset.particles.xyz0
            A = torch.tensor([[1.1, .1, 0], [0, .9, .05], [0, 0, 1.02]])
            x = (ref @ A.T + torch.tensor([.03, -.01, .04])).requires_grad_()
            F = A.expand(len(ref), 3, 3).clone().requires_grad_()
            xyz, cov = asset.deform(x, F)
            expected = asset.arrays['xyz0'] @ A.T + torch.tensor([.03, -.01, .04])
            torch.testing.assert_close(xyz, expected, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(cov, A @ asset.arrays['cov0'] @ A.T, atol=1e-8, rtol=1e-6)
            (xyz.square().sum() + 100 * cov.square().sum()).backward()
            self.assertGreater(x.grad.norm().item(), 0)
            self.assertGreater(F.grad.norm().item(), 0)
            self.assertLessEqual(max(h['preprojection_max_displacement_m'] for h in report['sampling']['iteration_history']),
                                 .2 * report['sampling']['target_distance_m'] + 1e-12)

    def test_pidg_ply_activation_and_wxyz_convention(self):
        from plyfile import PlyData, PlyElement
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'canonical.ply'
            names = ['x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'scale_2',
                     'rot_0', 'rot_1', 'rot_2', 'rot_3', 'f_dc_0', 'f_dc_1', 'f_dc_2']
            v = np.zeros(1, dtype=[(k, 'f4') for k in names])
            for k, value in dict(opacity=np.log(4), scale_0=np.log(.1), scale_1=np.log(.2),
                                 scale_2=np.log(.3), rot_0=np.sqrt(.5), rot_3=np.sqrt(.5)).items():
                v[k] = value
            PlyData([PlyElement.describe(v, 'vertex')]).write(p)
            g = load_gaussians(p)
            np.testing.assert_allclose(g['opacity'], .8, rtol=1e-6)
            np.testing.assert_allclose(g['cov0'][0], np.diag([.04, .01, .09]), atol=1e-8)

    def test_pidg_sh_appearance_and_view_gradient(self):
        arrays = {k: torch.as_tensor(a, dtype=torch.float32) for k, a in gaussian_fixture().items()}
        arrays.update(particle_xyz0=arrays['xyz0'], volume0=torch.ones(1, 1), mass=torch.ones(1, 1),
                      particle_id=torch.zeros(1, dtype=torch.long), sh_dc=torch.zeros(1, 3), sh_rest=torch.zeros(1, 9))
        arrays['sh_rest'][0, 0] = 1  # The red-channel harmonic with l=1 and m=-1 evaluates to -C1*y.
        asset = MPMAsset.from_tensors(arrays, 'cpu')
        xyz = torch.tensor([[.03, .01, .02]], requires_grad=True)
        cam = look_at([.4, .2, .5], [0, 0, 0], 24, 24, 40, 'test')
        cam = Camera.from_dict(cam.as_dict(), dtype=torch.float32)
        color = asset.view_colors(xyz, cam)
        d = xyz - torch.linalg.inv(cam.w2c)[:3, 3]
        d = d / d.norm(dim=-1, keepdim=True)
        torch.testing.assert_close(color[0, 0], .5 - .4886025119029199 * d[0, 1])
        color.sum().backward()
        self.assertGreater(xyz.grad.norm().item(), 0)


if __name__ == '__main__':
    unittest.main()
