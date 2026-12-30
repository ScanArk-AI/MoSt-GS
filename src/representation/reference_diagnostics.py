"""Monitor local number density and total reference volume for adaptive PBS (Sec. 4.5)."""
import copy

import numpy as np
from scipy.spatial import cKDTree

from ..data.gaussian_volume import reference_sdf_values, solid_voxel_centers
from ..data.pbs_sampling import kernel_number_density


def aligned_reference_positions(reference, current):
    a, b = reference.mean(0), current.mean(0)
    u, _, vt = np.linalg.svd((current-b).T @ (reference-a))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    return (current-b) @ (u @ correction @ vt) + a


class ReferenceDiagnostics:
    """Track separate consecutive exceedances for density and volume.

    En measures the 90th percentile of absolute relative changes in kernel
    sums since the start of the stage. EV compares occupied volume with the
    sum of particle reference volumes. Other measurements are diagnostic only.
    The paper checks En every 20 updates and EV every 80. Two consecutive
    values above the corresponding threshold request resampling.
    """
    def __init__(self, reference, ids, volumes, spacing, options, domain,
                 stage_id=0, completed_updates=0, events_used=0, coverage_distance=None):
        self.options = dict(en_every=20, domain_every=80, tau_n=.20, tau_v=.10,
                            confirm_checks=2, warmup=50, min_interval=80,
                            update_ema_beta=.5,
                            epsilon_sdf_voxel_diagonal=.5, coverage_quantile=.999,
                            coverage_voxel_diagonal=.5, severe_density_change=1.,
                            severe_sparse_ratio=.5, severe_crowded_ratio=2.)
        self.options.update(options)
        self.reference = np.asarray(reference, dtype=np.float64).copy()
        self.ids = np.asarray(ids).copy()
        self.volumes = np.asarray(volumes, dtype=np.float64).reshape(-1).copy()
        if (not np.isfinite(self.volumes).all() or np.any(self.volumes <= 0)
                or not np.isfinite(self.reference).all()):
            raise ValueError('Invalid stage reference quadrature')
        self.spacing = float(spacing)
        self.support = 2.208 * self.spacing
        self.reference_density = kernel_number_density(self.reference, self.support)
        self.stage_id, self.stage_start, self.events_used = stage_id, completed_updates, events_used
        self.last_aligned = self.reference.copy()
        self.last_geometry_step = completed_updates
        self.update_ema = np.zeros_like(self.reference)
        self.counts = dict(En=0, EV=0)
        self.measurements = dict(En=None, EV=None)
        self.latest = {}
        distances = cKDTree(self.reference).query(solid_voxel_centers(domain))[0]
        self.initial_coverage = dict(
            p90_m=float(np.quantile(distances, .9)), p99_m=float(np.quantile(distances, .99)),
            p999_m=float(np.quantile(distances, .999)), max_m=float(distances.max()))
        self.coverage_distance = (float(coverage_distance) if coverage_distance is not None else
            float(np.quantile(distances, self.options['coverage_quantile'])
                  + self.options['coverage_voxel_diagonal']*np.linalg.norm(domain.step)))
        self.epsilon_sdf = self.options['epsilon_sdf_voxel_diagonal'] * float(np.linalg.norm(domain.step))

    def state_dict(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def from_state_dict(cls, state):
        obj = cls.__new__(cls)
        obj.__dict__.update(copy.deepcopy(state))
        return obj

    def _confirm(self, metric, value, step, threshold):
        previous = self.measurements[metric]
        if previous is not None and step <= previous:
            raise ValueError(f'Duplicate/nonmonotonic {metric} probe at {step}')
        self.measurements[metric] = step
        self.counts[metric] = self.counts[metric]+1 if value > threshold else 0
        self.latest[metric] = value

    def probe(self, positions, ids, step, domain=None, force=False):
        positions = np.asarray(positions, dtype=np.float64)
        if not np.array_equal(ids, self.ids) or positions.shape != self.reference.shape:
            raise ValueError('Diagnostics cannot compare different stage particle identities')
        if not np.isfinite(positions).all():
            raise ValueError('Nonfinite reference positions in diagnostics')
        fresh_en = ((force or step % self.options['en_every'] == 0)
                    and self.measurements['En'] != step)
        row = dict(stage_id=self.stage_id, completed_updates=step, particles=len(positions),
                   En_fresh=fresh_en, EV_fresh=False)
        if fresh_en:
            ratio = kernel_number_density(positions, self.support)/self.reference_density
            errors = np.abs(ratio-1)
            value = float(np.quantile(errors, .9))
            if step > self.stage_start:
                self._confirm('En', value, step, self.options['tau_n'])
            else:
                self.measurements['En'], self.latest['En'] = step, value
            aligned = aligned_reference_positions(self.reference, positions)
            if step > self.last_geometry_step:
                update = (aligned-self.last_aligned)/(step-self.last_geometry_step)
                beta = self.options['update_ema_beta']
                self.update_ema = beta*self.update_ema + (1-beta)*update
            self.last_aligned, self.last_geometry_step = aligned.copy(), step
            self.latest.update(
                D=float(np.quantile(np.linalg.norm(aligned-self.reference, axis=1)/self.spacing, .9)),
                G=float(np.quantile(np.linalg.norm(self.update_ema, axis=1)/self.spacing, .9)),
                density_error_p95=float(np.quantile(errors, .95)),
                density_error_p99=float(np.quantile(errors, .99)),
                density_error_max=float(errors.max()),
                density_ratio_min=float(ratio.min()), density_ratio_max=float(ratio.max()),
                severe_density_fraction=float(np.mean(errors > self.options['severe_density_change'])),
                severe_sparse_fraction=float(np.mean(ratio < self.options.get('severe_sparse_ratio', .5))),
                severe_crowded_fraction=float(np.mean(ratio > self.options.get('severe_crowded_ratio', 2.))),
                worst_density_particle_ids=self.ids[np.argsort(errors, kind='stable')[-8:][::-1]].tolist())
        if domain is not None and self.measurements['EV'] != step:
            vd, vi = float(domain.report['reference_volume_m3']), float(self.volumes.sum())
            if not np.isfinite(vd) or vd <= 0:
                raise ValueError('Nonpositive/nonfinite diagnostic reference-domain volume')
            value = abs(vd-vi)/max(vd, vi)
            if step > self.stage_start:
                self._confirm('EV', value, step, self.options['tau_v'])
            else:
                self.measurements['EV'], self.latest['EV'] = step, value
            phi, extended = reference_sdf_values(positions, domain)
            coverage = cKDTree(positions).query(solid_voxel_centers(domain))[0]
            self.latest.update(
                V_domain_m3=vd, V_disc_m3=vi,
                outside_volume_fraction=float(self.volumes[phi < -self.epsilon_sdf].sum()/vi),
                clearance_deficit_volume_fraction=float(self.volumes[phi < .552*self.spacing].sum()/vi),
                sdf_exterior_extension_points=extended, phi_min_m=float(phi.min()),
                uncovered_domain_volume_fraction=float(np.mean(coverage > self.coverage_distance)),
                coverage_p99_m=float(np.quantile(coverage, .99)), coverage_max_m=float(coverage.max()),
                domain_snapshot_id=domain.report['snapshot_id'])
            row['EV_fresh'] = True
        # Either counter can request resampling. The global warm-up and the
        # minimum number of updates in this stage must both have elapsed.
        reasons = [name for name in ('En', 'EV') if self.counts[name] >= self.options['confirm_checks']]
        blocked = []
        if step < self.options['warmup']:
            blocked.append('warmup')
        if step-self.stage_start < self.options['min_interval']:
            blocked.append('min_interval')
        row.update(self.latest, En_count=self.counts['En'], EV_count=self.counts['EV'],
                   En_measured_at=self.measurements['En'], EV_measured_at=self.measurements['EV'],
                   request=bool(reasons), request_reasons=reasons, blocked_reasons=blocked,
                   eligible=bool(reasons) and not blocked, events_used=self.events_used,
                   epsilon_sdf_m=self.epsilon_sdf, d_cov_m=self.coverage_distance,
                   clearance_radius_m=.552*self.spacing)
        return row
