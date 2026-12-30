"""Recover stress from a fitted MPM trajectory without stress supervision.

Compute von Mises stress per particle before averaging with reference
volumes. An optional reference curve is used only for evaluation.
"""
import argparse
from pathlib import Path

import _path
import numpy as np
import torch

from src.physics.material_models import mpm_elastic_response
from src.utils import read_config, write_json


def von_mises(sigma):
    """Compute von Mises stress from the deviatoric Cauchy tensor (Eq. 9)."""
    eye = torch.eye(3, device=sigma.device, dtype=sigma.dtype)
    trace = sigma.diagonal(dim1=-2, dim2=-1).sum(-1)
    dev = sigma - trace[..., None, None] * eye / 3
    return (1.5 * dev.square().sum((-2, -1))).sqrt()


def compare_curves(prediction, reference):
    """Compare post-release curves using one nonnegative scale per sequence.

    Exclude frame zero. Compute Pearson correlation on the original curves
    and report relative L2 errors with and without scale alignment.
    """
    if reference.shape != prediction.shape or not np.isfinite(reference).all():
        raise ValueError("Expected one finite reference value per frame, including frame zero")
    x, y = prediction[1:], reference[1:]
    if not np.linalg.norm(y) or not np.linalg.norm(x):
        raise ValueError("Stress alignment requires nonzero post-release curves")
    scale = max(0., float((x @ y) / (x @ x)))
    return {
        "first_frame": 1,
        "last_frame": len(prediction) - 1,
        "pearson_r": float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None,
        "scale": scale,
        "aligned_relative_l2": float(np.linalg.norm(scale * x - y) / np.linalg.norm(y)),
        "unscaled_relative_l2": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True, help="native_mpm.npz from replay")
    parser.add_argument("--config", type=Path, required=True, help="Saved fit configuration")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional volume-mean von Mises reference in Pa, one value per frame including release")
    args = parser.parse_args()
    config = read_config(args.config)
    with np.load(args.states) as states:
        F = torch.from_numpy(states["F"]).double()
        volumes = states["volume0"].reshape(-1).astype(float)
        time, ids = states["time"], states["particle_id"]
        np.testing.assert_allclose(states["mass"].ravel(), volumes * config["material"]["rho"], rtol=1e-5)
    sigma = torch.stack([mpm_elastic_response(grad, config).sigma for grad in F])
    vm = von_mises(sigma).numpy()
    mean = np.average(vm, axis=1, weights=volumes)
    if args.reference:
        scores = compare_curves(mean, np.load(args.reference).astype(float))
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "stress.npz", time=time, particle_id=ids,
                        cauchy_pa=sigma.numpy(), von_mises_pa=vm, mean_pa=mean)
    if args.reference:
        write_json(args.output / "metrics.json", scores)


if __name__ == "__main__":
    main()
