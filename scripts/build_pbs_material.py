"""Sample the Gaussian reference domain with PBS and bind Gaussians to material points."""
import argparse
import json

import _path
from src.representation.mpm_asset import build_clustered_mpm_asset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gaussians', required=True, help='Metric object Gaussians in PIDG PLY or activated NPZ format')
    p.add_argument('--output', required=True)
    p.add_argument('--particle-spacing', type=float, required=True)
    p.add_argument('--voxel-size', type=float, required=True)
    p.add_argument('--occupancy-threshold', type=float, required=True)
    p.add_argument('--density', type=float, required=True)
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--support-sigma', type=float, default=3.)
    p.add_argument('--binding-neighbors', type=int, default=8)
    p.add_argument('--physical-support-std', type=float, default=0.,
                   help='Minimum standard deviation in meters for voxelization only')
    p.add_argument('--closing-radius', type=float, default=0., help='Morphological closing radius in meters for the occupancy grid')
    p.add_argument('--largest-component', action='store_true', help='Retain only the largest connected component of the solid')
    a = p.parse_args()
    output = build_clustered_mpm_asset(a.gaussians, a.output, a.particle_spacing, a.voxel_size,
        a.occupancy_threshold, a.density, a.iterations, a.binding_neighbors,
        support_sigma=a.support_sigma, volume_options=dict(minimum_std=a.physical_support_std,
            closing_radius=a.closing_radius, largest_component=a.largest_component))
    report = json.loads((output / 'report.json').read_text())
    print(json.dumps({key: value for key, value in report.items() if key != 'sampling'}, indent=2))


if __name__ == '__main__':
    main()
