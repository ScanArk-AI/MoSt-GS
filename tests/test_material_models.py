import unittest

import torch

from src.physics.material_models import fixed_corotated


class MaterialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.I = torch.eye(3, dtype=torch.float64)

    def test_rest_and_rotation(self):
        R = torch.matrix_exp(torch.tensor([[0., -.4, .2], [.4, 0., -.1], [-.2, .1, 0.]], dtype=torch.float64))
        for F in (self.I, R):
            out = fixed_corotated(F, 15., 25.)
            torch.testing.assert_close(out.W, F.new_tensor(0.), atol=1e-12, rtol=0)
            torch.testing.assert_close(out.P, torch.zeros_like(F), atol=1e-12, rtol=0)

    def test_energy_stress_autograd_and_finite_difference(self):
        F = (self.I + torch.randn(3, 3, dtype=torch.float64) * .05).requires_grad_()
        out = fixed_corotated(F, 15., 25.)
        P = torch.autograd.grad(out.W, F)[0]
        torch.testing.assert_close(P, out.P)
        eps = 1e-6
        numerical = torch.zeros_like(F)
        for i in range(3):
            for j in range(3):
                step = torch.zeros_like(F)
                step[i, j] = eps
                numerical[i, j] = (fixed_corotated(F + step, 15., 25.).W - fixed_corotated(F - step, 15., 25.).W) / (2 * eps)
        torch.testing.assert_close(P, numerical, atol=1e-8, rtol=1e-7)

    def test_objectivity_and_cauchy_symmetry(self):
        R = torch.matrix_exp(torch.tensor([[0., -.7, 0.], [.7, 0., 0.], [0., 0., 0.]], dtype=torch.float64))
        F = self.I + torch.randn(3, 3, dtype=torch.float64) * .1
        a, b = fixed_corotated(F, 15., 25.), fixed_corotated(R @ F, 15., 25.)
        torch.testing.assert_close(a.W, b.W)
        torch.testing.assert_close(b.P, R @ a.P)
        torch.testing.assert_close(b.sigma, R @ a.sigma @ R.T)
        torch.testing.assert_close(a.sigma, a.sigma.T)

    def test_nonpositive_and_small_J_raise(self):
        for scale in (-1., 0., .01):
            with self.assertRaisesRegex(ValueError, "J <="):
                fixed_corotated(self.I * self.I.new_tensor([scale, 1, 1]), 15., 25.)
