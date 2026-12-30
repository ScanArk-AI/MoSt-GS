"""Relax volumetric material points on the signed distance field of the reference body.

Each PBS iteration evaluates all corrections at the same positions. The kernel
uses auxiliary masses for sampling. The reference volume and material density
determine the physical masses used by MPM (Sec. 4.1).
"""
import numpy as np
from scipy.spatial import cKDTree


def interpolate_sdf(points, values, origin, step):
    """Interpolate the signed distance and differentiate the trilinear interpolant."""
    u = (np.asarray(points) - origin) / step
    last = np.asarray(values.shape) - 1
    if np.any(u < 0) or np.any(u > last):
        raise ValueError('PBS particles left the padded SDF domain.')
    cell = np.minimum(np.floor(u).astype(int), last - 1)
    f = u - cell
    phi = np.zeros(len(u))
    gradient = np.zeros((len(u), 3))
    for corner in np.ndindex(2, 2, 2):
        corner = np.asarray(corner)
        index = cell + corner
        v = values[index[:, 0], index[:, 1], index[:, 2]]
        w = np.where(corner, f, 1 - f)
        phi += v * w.prod(axis=1)
        for axis in range(3):
            other = [a for a in range(3) if a != axis]
            gradient[:, axis] += v * (2 * corner[axis] - 1) * w[:, other].prod(axis=1) / step[axis]
    return phi, gradient


def cubic_kernel(distance, h):
    q = np.asarray(distance) / h
    w = np.where(q <= .5, 6*q**3 - 6*q**2 + 1, 2*(1-q)**3)
    derivative = np.where(q <= .5, q*(3*q-2), -(1-q)**2)
    return (np.where(q <= 1, w, 0) * (8 / (np.pi*h**3)),
            np.where(q <= 1, derivative, 0) * (48 / (np.pi*h**4)))


def kernel_number_density(points, support):
    """Compute the kernel sum at each point, counting the point itself once."""
    points = np.asarray(points, dtype=np.float64)
    if not np.isfinite(points).all() or len(points) == 0 or support <= 0:
        raise ValueError('Number density needs finite nonempty points and positive support')
    pairs = cKDTree(points).query_pairs(support, output_type='ndarray')
    result = np.full(len(points), float(cubic_kernel(0., support)[0]))
    values = cubic_kernel(np.linalg.norm(points[pairs[:, 0]]-points[pairs[:, 1]], axis=1), support)[0]
    np.add.at(result, pairs[:, 0], values)
    np.add.at(result, pairs[:, 1], values)
    return result


def corrections(points, phi, gradient, r):
    """Compute spacing, boundary and pressure corrections before moving any point."""
    diameter, h = 2*r, 4*r
    volume, rho0 = diameter**3, 1000.
    mass = rho0 * volume
    pairs = cKDTree(points).query_pairs(h, output_type='ndarray')
    i = np.concatenate((pairs[:, 0], pairs[:, 1]))
    j = np.concatenate((pairs[:, 1], pairs[:, 0]))
    delta = points[i] - points[j]
    distance = np.linalg.norm(delta, axis=1)
    within = distance < h
    i, j, delta, distance = i[within], j[within], delta[within], distance[within]
    w, derivative = cubic_kernel(distance, h)
    rho = np.full(len(points), mass * float(cubic_kernel(0., h)[0]))
    np.add.at(rho, i, mass*w)
    valid = distance > 1e-6*r
    i, j, distance, w, derivative = (a[valid] for a in (i, j, distance, w, derivative))
    direction = delta[valid] / distance[:, None]
    spacing = np.zeros_like(points)
    np.add.at(spacing, i, (-4*mass/rho[j]*(distance-diameter)*w)[:, None]*direction)
    norm = np.linalg.norm(gradient, axis=1)
    normal = np.divide(gradient, norm[:, None], out=np.zeros_like(gradient), where=norm[:, None] > 0)
    boundary = (-2*mass/rho*phi*cubic_kernel(np.abs(phi), h)[0])[:, None]*normal
    boundary[phi >= h] = 0
    g = volume * derivative[:, None] * direction
    sum_g, sum_g2 = np.zeros_like(points), np.zeros(len(points))
    np.add.at(sum_g, i, g)
    np.add.at(sum_g2, i, np.sum(g*g, axis=1))
    denominator = sum_g2 + np.sum(sum_g*sum_g, axis=1)
    a = np.divide(-1., denominator, out=np.zeros_like(denominator), where=denominator > 1e-5)
    k = a * (rho/rho0 - 1)
    pressure = np.zeros_like(points)
    pair_k = k[i] + k[j]
    active = np.abs(pair_k) > 1e-5
    np.add.at(pressure, i[active], pair_k[active, None]*g[active])
    return spacing, boundary, pressure, rho


def distribution_metrics(points):
    if len(points) < 2:
        return {'particle_count': len(points), 'nearest_neighbor': None}
    distances = cKDTree(points).query(points, k=2)[0][:, 1]
    return {'particle_count': len(points), 'nearest_neighbor': {
        'min_m': float(distances.min()), 'mean_m': float(distances.mean()),
        'max_m': float(distances.max()), 'std_m': float(distances.std()),
        'coefficient_of_variation': float(distances.std()/distances.mean())}}


def sample_pbs(volume, spacing, iterations=100):
    """Relax samples in a fixed reference domain at initialization or between rollouts."""
    if not np.isfinite(spacing) or spacing <= 0 or iterations < 0:
        raise ValueError('PBS needs positive spacing and nonnegative iterations')
    r = 1.104 * spacing / 2
    diameter, seed_r = 2 * r, .95 * r
    occupied_indices = np.argwhere(volume.occupied)
    minimum = volume.origin + (occupied_indices.min(0) - .5) * volume.step
    maximum = volume.origin + (occupied_indices.max(0) + .5) * volume.step
    lattice_step = np.array([2 * seed_r, np.sqrt(3) * seed_r, 2 * seed_r])
    axes = [np.arange(int(np.floor((maximum[a] - minimum[a]) / lattice_step[a])) + 1) for a in range(3)]
    indices = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    candidates = minimum + indices * lattice_step
    parity = indices[:, 1] % 2
    candidates += np.column_stack((parity * seed_r, np.full(len(indices), seed_r), (1 - parity) * seed_r))
    phi, _ = interpolate_sdf(candidates, volume.sdf, volume.origin, volume.step)
    points = candidates[phi > 0].copy()
    if not len(points):
        raise ValueError('Gaussian volume contains no PBS lattice particles at the requested spacing')
    initial = distribution_metrics(points)
    history = []
    for iteration in range(iterations):
        phi, gradient = interpolate_sdf(points, volume.sdf, volume.origin, volume.step)
        spacing_c, boundary_c, pressure_c, rho = corrections(points, phi, gradient, r)
        correction = spacing_c + boundary_c + pressure_c
        max_c = float(np.linalg.norm(correction, axis=1).max())
        factor = min(1., .2 * diameter / max_c) if max_c > 0 else 1.
        moved = points + factor * correction
        phi, gradient = interpolate_sdf(moved, volume.sdf, volume.origin, volume.step)
        norm = np.linalg.norm(gradient, axis=1)
        normal = np.divide(gradient, norm[:, None], out=np.zeros_like(gradient), where=norm[:, None] > 0)
        projection = np.maximum(r - phi, 0)[:, None] * normal
        points = moved + projection
        if not np.isfinite(points).all():
            raise ValueError(f'PBS generated nonfinite positions at iteration {iteration}')
        history.append(dict(iteration=iteration + 1, global_scale=factor,
                            preprojection_max_displacement_m=factor * max_c,
                            projection_max_displacement_m=float(np.linalg.norm(projection, axis=1).max()),
                            zero_gradient_projection_count=int(np.sum((phi < r) & (norm == 0))),
                            density_relative_rms_before_update=float(np.sqrt(np.mean((rho / 1000. - 1)**2)))))
    points = points.astype(np.float32)
    final_phi, _ = interpolate_sdf(points, volume.sdf, volume.origin, volume.step)
    return points, dict(method='PBS on fixed Gaussian-derived voxel SDF; no Mesh',
                        source='src/data/pbs_sampling.py',
                        particle_count=len(points), candidate_count=len(candidates), iterations=iterations,
                        requested_spacing_m=float(spacing), radius_m=r, support_radius_m=4*r,
                        target_distance_m=diameter, auxiliary_density=1000.,
                        auxiliary_particle_volume_m3=diameter**3,
                        initial_distribution=initial, final_distribution=distribution_metrics(points),
                        sdf_min_m=float(final_phi.min()), outside_voxel_solid_count=int(np.sum(final_phi < 0)),
                        radius_clearance_deficit_max_m=float(np.maximum(r - final_phi, 0).max()),
                        iteration_history=history,
                        limitations='Single projection, no guarantee of convergence or radius clearance. '
                                    'Distances and interior classification use voxel SDF, not true object geometry. '
                                    'PBS auxiliary density/volume/mass are not MPM material quantities.')
