"""Export release-frame Gaussians and a closed surface for downstream asset preparation.

The PLY and OBJ share a centered metric coordinate frame. USD assembly and
robot interaction in Isaac Sim are separate steps (Sec. 5.4).
"""
import argparse
from pathlib import Path

import _path
import numpy as np
import torch
import trimesh
import yaml
from plyfile import PlyData, PlyElement
from scipy.ndimage import label, binary_fill_holes, gaussian_filter
from scipy.special import logit
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from src.data.gaussian_volume import estimate_reference_domain
from src.representation.dual_gaussian import HexPlaneAttributeField, compose_gaussians
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((args.training / 'config.yaml').read_text())
    with np.load(args.training / 'final_asset/asset.npz') as data:
        gs = {k: data[k].astype(np.float64) for k in ('xyz0', 'cov0', 'opacity', 'sh_dc', 'sh_rest')}
    domain = estimate_reference_domain(gs, config['particle_refinement'], 'final')
    # Smooth the largest connected solid before extracting its surface
    # to reduce diagonal contacts between voxels.
    labels, count = label(domain.occupied)
    solid = binary_fill_holes(labels == (1 + np.bincount(labels.ravel())[1:].argmax()))
    field = gaussian_filter(solid.astype('f'), sigma=.8)
    verts, faces, _, _ = marching_cubes(field, .5, spacing=domain.step, allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices=verts + domain.origin, faces=faces)
    mesh.fix_normals()
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError('Open or inverted cooking mesh')

    # Bake the HexPlane appearance at release before exporting the Gaussians.
    checkpoint = torch.load(args.training / 'final.pt', map_location='cpu', weights_only=False)
    model = HexPlaneAttributeField(config).double().eval()
    model.load_state_dict(checkpoint['hexplane_state_dict'])
    arrays = {key: torch.from_numpy(x) for key, x in gs.items()}
    if gs['sh_rest'].size:
        raise ValueError('Reference color bake expects fitted degree-zero appearance')
    with torch.no_grad():
        xyz = arrays['xyz0']
        residual = model(xyz, 0, config['scene']['fps'])
        _, cov, alpha, delta = compose_gaussians(SimpleNamespace(arrays=arrays), xyz,
            torch.eye(3, dtype=xyz.dtype).expand(len(xyz), -1, -1), residual, checkpoint['dual_mode'])
        c0 = .28209479177387814
        color = ((.5 + c0*arrays['sh_dc']).clamp_min(0) + delta).clamp(0, 1)
        gs['sh_dc'] = ((color-.5)/c0).numpy()
        gs['opacity'] = alpha.numpy()
    values, axes = np.linalg.eigh(cov.numpy())
    if np.any(values <= 0):
        raise ValueError("Export requires positive covariance eigenvalues")
    axes[:, :, 0] *= np.sign(np.linalg.det(axes))[:, None]
    quaternion = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-center)
    xyz = gs['xyz0'] - center
    # Finite logits for saturated float32 activations.
    alpha = np.clip(gs['opacity'], 1e-8, 1-1e-8)
    cols = [xyz, gs['sh_dc'], gs['sh_rest'], logit(alpha), .5*np.log(values), quaternion]
    names = ['x','y','z'] + [f'f_dc_{i}' for i in range(3)]
    names += [f'f_rest_{i}' for i in range(gs['sh_rest'].shape[1])] + ['opacity']
    names += [f'scale_{i}' for i in range(3)] + [f'rot_{i}' for i in range(4)]
    points = np.empty(len(xyz), dtype=[(name,'f4') for name in names])
    for name, col in zip(names, np.column_stack(cols).T):
        points[name] = col
    args.output.mkdir(parents=True, exist_ok=False)
    PlyData([PlyElement.describe(points,'vertex')]).write(args.output / 'visual.ply')
    mesh.export(args.output / 'surface.obj')
    print('components', count, 'extent (m)', mesh.extents, 'gaussians', len(xyz))


if __name__ == '__main__':
    main()
