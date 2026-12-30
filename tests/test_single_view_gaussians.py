import unittest

import numpy as np
import torch

from src.data.schema import Camera
from src.data.single_view_gaussians import object_similarity_to_world


class SingleViewTests(unittest.TestCase):
    def test_complete_prior_similarity_axes_covariance_and_zero_rotation_gradient(self):
        camera = Camera('initial', torch.eye(3), torch.eye(4), 4, 4)
        camera.w2c[:3, 3] = torch.tensor([-1., -2., -3.])
        xyz = torch.tensor([[.1, .2, .3], [-.3, .2, -.1]])
        cov = torch.diag(torch.tensor([.01, .02, .03])).repeat(2, 1, 1)
        log_scale = torch.tensor(np.log(2.), dtype=torch.float32, requires_grad=True)
        rotation = torch.zeros(3, requires_grad=True)
        translation = torch.tensor([.1, .2, 4.], requires_grad=True)
        result, covariance = object_similarity_to_world(xyz, cov, camera, log_scale, rotation, translation)
        expected = xyz * torch.tensor([2., -2., -2.]) + translation + torch.tensor([1., 2., 3.])
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(covariance, cov * 4)
        objective = result.square().sum() + covariance.square().sum()
        objective.backward()
        for value in [log_scale.grad, rotation.grad, translation.grad]:
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.norm().item(), 0)


if __name__ == '__main__':
    unittest.main()
