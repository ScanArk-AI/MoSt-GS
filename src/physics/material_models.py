from dataclasses import dataclass

import torch


@dataclass
class MaterialOutput:
    W: torch.Tensor
    S: torch.Tensor
    P: torch.Tensor
    sigma: torch.Tensor
    J: torch.Tensor


def fixed_corotated(F, mu, lam, j_min=0.05):
    """Compute fixed-corotated energy and stresses from F (Eqs. 7–8).

    Use the polar rotation of F in the shear term. Convert the first
    Piola–Kirchhoff stress P to Cauchy stress as P F^T / det(F).
    """
    J = torch.linalg.det(F)
    bad = (~torch.isfinite(J)) | (J <= j_min)
    if bad.any():
        indices = bad.nonzero().detach().cpu().tolist()[:8]
        raise ValueError(f"Fixed-corotated: J <= {j_min} or nonfinite at indices {indices}; min J={J.min().item():.6g}")
    U, _, Vh = torch.linalg.svd(F)
    correction = torch.ones(F.shape[:-2] + (3,), device=F.device, dtype=F.dtype)
    correction[..., -1] = torch.linalg.det(U @ Vh)
    R = (U * correction[..., None, :]) @ Vh
    finvt = torch.linalg.inv(F).transpose(-1, -2)
    W = mu * (F - R).square().sum((-2, -1)) + lam / 2 * (J - 1).square()
    P = 2 * mu * (F - R) + lam * ((J - 1) * J)[..., None, None] * finvt
    S = torch.linalg.solve(F, P)
    sigma = (P @ F.transpose(-1, -2)) / J[..., None, None]
    return MaterialOutput(W, S, P, sigma, J)


def mpm_elastic_response(F, config):
    material = config['material']
    if material['model'] != 'corotation':
        raise ValueError("Expected the fixed-corotated material used by MoSt-GS")
    return fixed_corotated(F, material['mu'], material['lambda'], config['physics']['j_min'])
