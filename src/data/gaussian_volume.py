"""Estimate the solid reference domain from Gaussian opacity (Sec. 4.1).

Use centers and covariances in metric world coordinates. Opacity defines
the occupied region. The material density determines mass per unit volume.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, label
from scipy.special import expit
from scipy.spatial.transform import Rotation


def covariance_from_gaussian_factors(log_scaling, quaternion_wxyz):
    """Compute the base covariance in double precision to preserve thin Gaussians."""
    scaling = np.exp(np.asarray(log_scaling, dtype=np.float64))
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]]).as_matrix()
    affine = rotation * scaling[:, None, :]
    return affine @ affine.transpose(0, 2, 1)


def load_gaussians(path):
    """Read reference Gaussians from a PIDG PLY or an activated NPZ.

    PLY stores log scales, opacity logits and wxyz quaternions. NPZ stores
    xyz0, cov0, opacity and color. Align the prior to the release frame
    before using it to initialize the material points.
    """
    path = Path(path)
    if path.suffix.lower() == ".ply":
        from plyfile import PlyData
        v = PlyData.read(path)["vertex"]
        xyz = np.column_stack([v[a] for a in ("x", "y", "z")]).astype(np.float64)
        scales = np.exp(np.column_stack([v[f"scale_{i}"] for i in range(3)]).astype(np.float64))
        q = np.column_stack([v[f"rot_{i}"] for i in range(4)]).astype(np.float64)
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        if np.any(norm == 0):
            raise ValueError("PIDG PLY contains a zero quaternion")
        w, x, y, z = (q / norm).T
        R = np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                      2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                      2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(-1, 3, 3)
        cov = (R * scales[:, None, :]**2) @ R.transpose(0, 2, 1)
        dc = np.column_stack([v[f"f_dc_{i}"] for i in range(3)])
        result = dict(xyz0=xyz, cov0=cov, opacity=expit(np.asarray(v["opacity"]))[:, None],
                      color=np.clip(.5 + .28209479177387814 * dc, 0, 1))
        # Keep all SH coefficients for rendering. The color array uses the DC term alone.
        rest = sorted((p.name for p in v.properties if p.name.startswith("f_rest_")),
                      key=lambda name: int(name.rsplit("_", 1)[1]))
        result["sh_dc"] = dc
        if rest:
            result["sh_rest"] = np.column_stack([v[name] for name in rest])
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as f:
            result = {k: f[k].copy() for k in ("xyz0", "cov0", "opacity", "color")}
            result.update({k: f[k].copy() for k in ("sh_dc", "sh_rest", "sh_world_to_local") if k in f})
    else:
        raise ValueError("Expected a PIDG PLY or activated Gaussian NPZ")
    n = len(result["xyz0"])
    for key, shape in dict(xyz0=(n, 3), cov0=(n, 3, 3), opacity=(n, 1), color=(n, 3)).items():
        a = np.asarray(result[key], np.float64)
        if a.shape != shape or not np.isfinite(a).all() or n == 0:
            raise ValueError(f"Invalid Gaussian {key}; expected finite {shape}")
        result[key] = a
    if not np.allclose(result["cov0"], result["cov0"].transpose(0, 2, 1)) or np.any(
            np.linalg.eigvalsh(result["cov0"]) <= 0):
        raise ValueError("Gaussian covariances must be symmetric positive definite")
    if np.any((result["opacity"] < 0) | (result["opacity"] > 1)):
        raise ValueError("Activated Gaussian opacity must lie in [0,1]")
    return result


@dataclass
class VolumeGrid:
    sdf: np.ndarray  # positive inside, sampled at voxel centers
    occupied: np.ndarray
    origin: np.ndarray  # position of first voxel center
    step: np.ndarray
    report: dict


def centered_voxel_sdf(solid, step):
    """Signed EDT in meters with the interface halfway between voxel centers."""
    inside = distance_transform_edt(solid, sampling=step)
    outside = distance_transform_edt(~solid, sampling=step)
    return np.where(solid, inside - step[0] / 2, -outside + step[0] / 2)


def estimate_reference_domain(gaussians, options, snapshot_id):
    """Estimate the same reference domain for the volume check and PBS.

    Use the reference centers X_g, base covariances and opacities before
    applying the time-dependent HexPlane residuals (Sec. 4.5).
    """
    volume = gaussian_volume(gaussians, options['voxel_size'], options['threshold'],
                             options.get('support_sigma', 3.), padding=4 * options['spacing'],
                             **options.get('volume_options', {}))
    value = volume.report['reference_volume_m3']
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Reference material domain has nonpositive/nonfinite volume')
    volume.report.update(snapshot_id=str(snapshot_id), construction_parameters={
        k: options[k] for k in ('spacing', 'voxel_size', 'threshold', 'volume_options') if k in options})
    return volume


def solid_voxel_centers(volume):
    return volume.origin + np.argwhere(volume.occupied) * volume.step


def reference_sdf_values(points, volume):
    """Interpolate the SDF and extend its negative values beyond the padded grid."""
    from .pbs_sampling import interpolate_sdf
    points = np.asarray(points, dtype=np.float64)
    upper = volume.origin + (np.asarray(volume.sdf.shape) - 1) * volume.step
    clamped = np.clip(points, volume.origin, upper)
    phi, _ = interpolate_sdf(clamped, volume.sdf, volume.origin, volume.step)
    distance = np.linalg.norm(points - clamped, axis=1)
    # The padded boundary must lie outside the reference body.
    if np.any((distance > 0) & (phi >= 0)):
        raise ValueError('Reference SDF padding does not provide an exterior boundary')
    return phi - distance, int(np.count_nonzero(distance))


def compare_reference_domains(before, after):
    """Compare volumes and the fraction of voxel centers outside the other domain."""
    vb, va = before.report['reference_volume_m3'], after.report['reference_volume_m3']
    pb, _ = reference_sdf_values(solid_voxel_centers(before), after)
    pa, _ = reference_sdf_values(solid_voxel_centers(after), before)
    return dict(volume_before_m3=vb, volume_after_m3=va,
                relative_volume_change=abs(va-vb)/max(va,vb),
                before_centers_outside_after_fraction=float(np.mean(pb < 0)),
                after_centers_outside_before_fraction=float(np.mean(pa < 0)))


def gaussian_volume(gaussians, voxel_size, threshold, support_sigma=3., padding=0.,
                    minimum_std=0., closing_radius=0., largest_component=False):
    """Voxelize Gaussian opacity, threshold the result and fill enclosed regions.

    Each Gaussian contributes within the configured support radius. Optional
    morphological closing can seal small gaps before filling. Enclosed cavities
    are treated as solid. The voxel grid supplies the signed distance field for PBS.
    """
    if not np.isfinite(voxel_size) or voxel_size <= 0 or not 0 < threshold < 1 or support_sigma <= 0:
        raise ValueError("Need positive voxel_size/support_sigma and 0 < threshold < 1")
    xyz, cov = gaussians["xyz0"], gaussians["cov0"]
    if minimum_std < 0 or closing_radius < 0:
        raise ValueError('Physical support and closing radius must be nonnegative')
    if minimum_std:
        # Widen thin Gaussians for voxelization only. A narrow surface can
        # otherwise fall between voxel centers and leave gaps in the solid.
        eigenvalues, basis = np.linalg.eigh(cov.astype(np.float64))
        eigenvalues = np.maximum(eigenvalues, minimum_std**2)
        cov = (basis * eigenvalues[:, None, :]) @ basis.transpose(0, 2, 1)
    extent = support_sigma * np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    # At least two exterior voxels are necessary for flood fill and an exterior SDF.
    pad = max(float(padding), 2 * voxel_size)
    lower = (xyz - extent).min(0) - pad
    upper = (xyz + extent).max(0) + pad
    shape = np.ceil((upper - lower) / voxel_size).astype(int)
    step = np.full(3, voxel_size)
    origin = lower + step / 2
    log_transmittance = np.zeros(tuple(shape), np.float64)
    inv = np.linalg.inv(cov)
    for center, radius, precision, opacity in zip(xyz, extent, inv, gaussians["opacity"][:, 0]):
        start = np.maximum(np.ceil((center - radius - origin) / step).astype(int), 0)
        end = np.minimum(np.floor((center + radius - origin) / step).astype(int) + 1, shape)
        if np.any(end <= start):
            continue
        axes = [np.arange(start[a], end[a]) for a in range(3)]
        indices = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        delta = origin + indices * step - center
        q = np.einsum("...i,ij,...j->...", delta, precision, delta)
        a = np.where(q <= support_sigma**2, opacity * np.exp(-.5 * q), 0.)
        region = tuple(slice(int(start[a]), int(end[a])) for a in range(3))
        log_transmittance[region] += np.log1p(-np.minimum(a, 1 - 1e-15))
    occupancy = -np.expm1(log_transmittance)
    shell = occupancy >= threshold
    closed = shell
    if closing_radius:
        n = int(np.ceil(closing_radius/voxel_size))
        offsets = np.indices((2*n+1,)*3).transpose(1, 2, 3, 0)-n
        footprint = np.square(offsets).sum(-1)*voxel_size**2 <= closing_radius**2+1e-15
        closed = binary_closing(shell, structure=footprint)
    solid = binary_fill_holes(closed)
    component_labels, components_before = label(solid)
    removed_voxels = 0
    if largest_component and components_before > 1:
        sizes = np.bincount(component_labels.ravel())[1:]
        selected = component_labels == int(sizes.argmax()+1)
        removed_voxels = int(solid.sum()-selected.sum())
        solid = selected
    if not solid.any():
        raise ValueError("Gaussian occupancy is empty at the configured threshold/resolution")
    sdf = centered_voxel_sdf(solid, step)
    cell_volume = float(np.prod(step))
    report = dict(method="truncated Gaussian opacity union + threshold + solid cavity fill + voxel EDT",
                  gaussians=len(xyz), voxel_size_m=voxel_size, grid_shape=shape.tolist(),
                  occupancy_threshold=threshold, support_sigma=support_sigma,
                  shell_voxels=int(shell.sum()), filled_interior_voxels=int((solid & ~closed).sum()),
                  occupied_voxels=int(solid.sum()), connected_components=int(label(solid)[1]),
                  physical_support_minimum_std_m=float(minimum_std), closing_radius_m=float(closing_radius),
                  closing_added_voxels=int((closed & ~shell).sum()),
                  components_before_selection=int(components_before),
                  largest_component_prior=bool(largest_component), disconnected_voxels_removed=removed_voxels,
                  shell_volume_m3=float(shell.sum() * cell_volume),
                  reference_volume_m3=float(solid.sum() * cell_volume), solid_prior=True,
                  limitations="Opacity is not mass density. Volume depends on threshold, support truncation, "
                              "resolution and solid prior. Open shells are not automatically closed; "
                              "enclosed physical cavities would be filled. Not a ground-truth volume.")
    return VolumeGrid(sdf, solid, origin, step, report)
