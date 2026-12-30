import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_reconstructed_bread import mean_scores, score
from recover_stress import compare_curves, von_mises


class TestEvaluation(unittest.TestCase):
    def test_depth_only_at_release_and_separate_foreground(self):
        image = SimpleNamespace(rgb=torch.tensor([[[0.5]*3, [1.0]*3]]),
                                alpha=torch.ones(1, 2, 1), depth=torch.ones(1, 2, 1))
        target = dict(rgb=torch.zeros(1, 2, 3), mask=torch.tensor([[[1.0], [0.0]]]))
        later = score(image, target)
        self.assertIsNone(later['depth_rmse_m'])
        self.assertAlmostEqual(later['foreground_psnr_db'], 10*np.log10(4))
        self.assertLess(later['union_psnr_db'], later['foreground_psnr_db'])
        first = score(image, dict(target, depth=2 * image.depth))
        summary = mean_scores([first, later])
        self.assertEqual(summary['depth_frames_scored'], 1)
        self.assertEqual(summary['depth_rmse_m'], 1.0)

    def test_hydrostatic_and_uniaxial(self):
        stress = torch.stack([torch.eye(3) * 30, torch.diag(torch.tensor([-12., 0., 0.]))])
        torch.testing.assert_close(von_mises(stress), torch.tensor([0., 12.]))

    def test_only_one_scale_per_sequence_and_exclude_release(self):
        result = compare_curves(np.array([20., 1., 3., 2.]), np.array([0., 2., 6., 4.]))
        self.assertEqual(result['scale'], 2.)
        self.assertEqual(result['aligned_relative_l2'], 0.)
        self.assertEqual(result['unscaled_relative_l2'], 0.5)
        self.assertAlmostEqual(result['pearson_r'], 1.)
