import torch


def transport_covariance(cov0, F):
    cov = F @ cov0 @ F.transpose(-1, -2)
    return (cov + cov.transpose(-1, -2)) * 0.5


def pack_covariance(cov):
    return torch.stack([cov[..., 0, 0], cov[..., 0, 1], cov[..., 0, 2],
                        cov[..., 1, 1], cov[..., 1, 2], cov[..., 2, 2]], -1)
