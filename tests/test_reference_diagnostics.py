import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data.gaussian_volume import estimate_reference_domain
from src.data.pbs_sampling import kernel_number_density, cubic_kernel
from src.representation.mpm_asset import MPMAsset, build_clustered_mpm_asset
from src.representation.particle_reference import ParticleReferenceGeometry
from src.representation.reference_diagnostics import ReferenceDiagnostics
from src.training_state import frame_schedule


class ReferenceDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.gs = dict(xyz0=np.array([[0., 0., 0.]]), cov0=np.eye(3)[None]*.04**2,
                       opacity=np.array([[.9]]), color=np.ones((1, 3))*.5)
        self.options = dict(spacing=.02, voxel_size=.01, threshold=.2)
        self.domain = estimate_reference_domain(self.gs, self.options, 'test')
        self.points = np.array([[x, y, z] for x in [-.025, .025]
                                for y in [-.025, .025] for z in [-.025, .025]])
        self.ids = np.arange(len(self.points))
        self.volumes = np.full(len(self.points), self.domain.report['reference_volume_m3']/len(self.points))

    def tracker(self, **options):
        return ReferenceDiagnostics(self.points, self.ids, self.volumes, .02, options, self.domain)

    def test_kernel_self_once_and_pair_contribution(self):
        points = np.array([[0., 0., 0.], [.01, 0., 0.]])
        expected = cubic_kernel(0., .04)[0] + cubic_kernel(.01, .04)[0]
        np.testing.assert_allclose(kernel_number_density(points, .04), [expected, expected])

    def test_rigid_motion_no_shape_or_number_density_event_and_no_rng_consumption(self):
        tracker = self.tracker()
        angle = .3
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        np_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        row = tracker.probe(self.points@rotation.T + [.2, -.1, .03], self.ids, 20)
        self.assertLess(row['D'], 1e-12)
        self.assertLess(row['G'], 1e-12)
        self.assertLess(row['En'], 1e-12)
        self.assertFalse(row['request'])
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        current = np.random.get_state()
        np.testing.assert_array_equal(np_state[1], current[1])
        self.assertEqual(np_state[2:], current[2:])

    def test_fresh_independent_confirmation(self):
        tracker = self.tracker()
        bigger = copy.deepcopy(self.domain)
        bigger.report['reference_volume_m3'] *= 2
        row = tracker.probe(self.points*.3, self.ids, 80, bigger)
        self.assertEqual((row['En_count'], row['EV_count']), (1, 1))
        repeated = tracker.probe(self.points*.3, self.ids, 80, bigger)
        self.assertFalse(repeated['EV_fresh'])
        self.assertEqual(repeated['EV_count'], 1)
        row = tracker.probe(self.points, self.ids, 100)
        self.assertEqual((row['En_count'], row['EV_count']), (0, 1))
        self.assertFalse(row['request'])
        row = tracker.probe(self.points, self.ids, 160, bigger)
        self.assertEqual(row['request_reasons'], ['EV'])
        self.assertTrue(row['eligible'])
        self.assertAlmostEqual(row['EV'], .5)

    def test_new_stage_resets_identity_density_and_history_and_roundtrips_state(self):
        old = self.tracker()
        old.probe(self.points*.3, self.ids, 20)
        old.probe(self.points*.3, self.ids, 40)
        self.assertEqual(old.counts['En'], 2)
        new = ReferenceDiagnostics(self.points*.3, self.ids+100, self.volumes, .02, {}, self.domain,
                                   1, 80, 1, old.coverage_distance)
        with self.assertRaises(ValueError):
            new.probe(self.points, self.ids, 100)
        row = new.probe(self.points*.3, self.ids+100, 80, self.domain, True)
        self.assertEqual(row['En_count'], 0)
        restored = ReferenceDiagnostics.from_state_dict(new.state_dict())
        a = new.probe(self.points*.5, self.ids+100, 100)
        b = restored.probe(self.points*.5, self.ids+100, 100)
        self.assertEqual(a, b)

    def test_late_events_keep_confirmation_and_cooldown(self):
        tracker = ReferenceDiagnostics(self.points, self.ids, self.volumes, .02,
            {}, self.domain,
            stage_id=5, completed_updates=800, events_used=5)
        row = tracker.probe(self.points*.3, self.ids, 820)
        self.assertFalse(row['request'])
        row = tracker.probe(self.points*.3, self.ids, 840)
        self.assertTrue(row['request'])
        self.assertFalse(row['eligible'])
        self.assertEqual(row['blocked_reasons'], ['min_interval'])
        row = tracker.probe(self.points*.3, self.ids, 880)
        self.assertTrue(row['eligible'])
        self.assertEqual(row['events_used'], 5)
        restored = ReferenceDiagnostics.from_state_dict(tracker.state_dict())
        self.assertEqual(restored.counts, tracker.counts)
        self.assertEqual(restored.events_used, 5)

    def test_number_density_requires_two_consecutive_probes(self):
        tracker = self.tracker()
        for step, scale, trigger in [(80, .3, False), (100, 1., False),
                                     (120, .3, False), (140, .3, True)]:
            row = tracker.probe(self.points * scale, self.ids, step)
            self.assertEqual(row['eligible'], trigger)
        self.assertEqual(row['request_reasons'], ['En'])

    def test_shared_domain_preserves_original_sampling_and_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root/'gs.npz', **self.gs)
            for name, domain in [('fresh', None), ('shared', self.domain)]:
                build_clustered_mpm_asset(root/'gs.npz', root/name, .02, .01, .2, 980.,
                                          iterations=2, reference_domain=domain)
            with np.load(root/'fresh/asset.npz') as a, np.load(root/'shared/asset.npz') as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])

    def test_frame_batches_are_precomputed_and_independent_of_other_rng_draws(self):
        config = dict(scene=dict(train_frames=list(range(25))),
                      training=dict(seed=0, steps=1000, batch_frames=5, save_every=250))
        before = frame_schedule(config)
        np.random.randn(100)
        torch.randn(100)
        self.assertEqual(before, frame_schedule(config))
        self.assertEqual(len(before['frames'][250]), 25)
        self.assertEqual(len(before['frames'][251]), 5)

    def test_large_D_G_do_not_trigger_when_number_density_and_volume_agree(self):
        tracker=self.tracker()
        permuted=self.points.copy()
        permuted[[0,7]]=permuted[[7,0]]
        row=tracker.probe(permuted,self.ids,80,self.domain)
        self.assertGreater(row['D'],.5)
        self.assertGreater(row['G'],.005)
        self.assertLess(row['En'],1e-12)
        row=tracker.probe(permuted,self.ids,160,self.domain)
        self.assertFalse(row['request'])

    def test_outside_and_coverage_are_diagnostic_only(self):
        tracker=self.tracker()
        for step in [80,160]:
            row=tracker.probe(self.points+[10.,0.,0.],self.ids,step,self.domain)
        self.assertAlmostEqual(row['outside_volume_fraction'],1.)
        self.assertAlmostEqual(row['uncovered_domain_volume_fraction'],1.)
        self.assertFalse(row['request'])


class ReferenceTransferTests(unittest.TestCase):
    def test_rebinding_preserves_canonical_centers_for_survivors_and_inherited_children(self):
        p = torch.tensor([[0.,0.,0.], [.1,0.,0.], [0.,.1,0.], [0.,0.,.1]])
        arrays = dict(xyz0=p.clone(), cov0=torch.eye(3).repeat(4,1,1),
                      particle_xyz0=p, volume0=torch.ones(4,1), mass=torch.ones(4,1),
                      particle_id=torch.arange(4), cluster_centers=p.clone(),
                      cluster_binding_indices=torch.arange(4)[:,None],
                      cluster_binding_weights=torch.ones(4,1), gaussian_cluster_id=torch.arange(4))
        base = MPMAsset.from_tensors(arrays, 'cpu')
        geometry = ParticleReferenceGeometry(base)
        with torch.no_grad():
            geometry.positions += torch.tensor([[.01, .02, 0.], [-.03,0.,.01], [0.,.02,0.], [.01,0.,-.01]])
        # The clone and split child both inherit cluster 0 before reassignment.
        old = torch.tensor([0, 1, 2, 3, 0, 0])
        new = torch.tensor([1, 0, 3, 2, 1, 2])
        xyz = torch.nn.Parameter(torch.cat([p, p[:1], p[:1]+.005]))
        delta = geometry.cluster_displacement(base).detach()
        expected = xyz.detach().clone() + delta[old]
        # Changing only the cluster IDs shifts the reference centers in Eq. (3).
        self.assertGreater((xyz.detach()+delta[new]-expected).norm(dim=-1).max().item(), .01)
        report = geometry.rebind_visual_centers(xyz, old, new, base)
        torch.testing.assert_close(xyz+delta[new], expected)
        self.assertLess(report['canonical_transfer_max_m'], 1e-7)
        self.assertTrue(xyz.requires_grad and xyz.is_leaf)
