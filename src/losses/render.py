import torch
from torch.nn import functional as fn


def ssim_loss(pred, target):
    x, y = pred.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
    pool = lambda a: fn.avg_pool2d(a, 3, stride=1, padding=1)
    mx, my = pool(x), pool(y)
    vx, vy, cov = pool(x * x) - mx * mx, pool(y * y) - my * my, pool(x * y) - mx * my
    score = ((2 * mx * my + 0.01 ** 2) * (2 * cov + 0.03 ** 2)) / (
        (mx.square() + my.square() + 0.01 ** 2) * (vx + vy + 0.03 ** 2))
    return 1 - score.mean()


def render_loss(pred, target, weights, length_scale):
    """Compute the weighted image, silhouette and depth terms of Eq. (13)."""
    terms = {"rgb": (pred.rgb - target["rgb"]).abs().mean()}
    if weights.get("ssim", 0):
        terms["ssim"] = ssim_loss(pred.rgb, target["rgb"])
    if weights.get("mask", 0):
        if "mask" not in target:
            raise ValueError("mask loss enabled but no mask observation")
        terms["mask"] = fn.binary_cross_entropy(pred.alpha.clamp(1e-6, 1 - 1e-6), target["mask"])
    if weights.get("depth", 0):
        if "depth" not in target:
            raise ValueError("depth loss enabled but no depth observation")
        valid = target["depth"] > 0
        if not valid.any():
            raise ValueError("depth observation has no positive Z-depth")
        terms["depth"] = ((pred.depth - target["depth"]).abs()[valid] / length_scale).mean()
    if weights.get("depth_visible", 0):
        if "depth" not in target:
            raise ValueError("visible depth loss enabled but no depth observation")
        valid = target["depth"] > 0
        if not valid.any():
            raise ValueError("depth observation has no positive Z-depth")
        # The paper uses depth at release. Weight valid camera-space depths
        # by detached rendered visibility so the weight itself contributes
        # no opacity gradient.
        visibility = pred.alpha.detach()[valid].clamp(0, 1)
        error = (pred.depth - target["depth"]).abs()[valid] / length_scale
        terms["depth_visible"] = (error * visibility).sum() / visibility.sum().clamp_min(1e-8)
    return sum(weights.get(k, 0) * v for k, v in terms.items()), terms
