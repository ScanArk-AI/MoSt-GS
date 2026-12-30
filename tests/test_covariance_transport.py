import unittest

import torch

from src.representation.covariance_transport import transport_covariance


class CovarianceTests(unittest.TestCase):
    def test_symmetry_positive_and_rotation(self):
        torch.manual_seed(2)
        base = torch.randn(9, 3, 3, dtype=torch.float64)
        cov = base @ base.transpose(-1, -2) + torch.eye(3, dtype=torch.float64) * .01
        F = torch.eye(3, dtype=torch.float64) + torch.randn_like(cov) * .1
        moved = transport_covariance(cov, F)
        torch.testing.assert_close(moved, moved.transpose(-1, -2))
        self.assertTrue((torch.linalg.eigvalsh(moved) > 0).all())
        R = torch.matrix_exp(torch.tensor([[0., -.5, 0.], [.5, 0., 0.], [0., 0., 0.]], dtype=torch.float64))
        torch.testing.assert_close(transport_covariance(cov, R).det(), cov.det())
