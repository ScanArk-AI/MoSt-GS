"""Align the first-frame Gaussian prior to metric world coordinates."""
import torch


def object_similarity_to_world(xyz, covariance, camera, log_scale, rotation_vector, translation):
    """Map the LGM prior to world coordinates through the calibrated camera.

    The same similarity transform applies to the visible and hidden surfaces.
    The axis conversion maps LGM coordinates to the OpenCV camera convention.
    """
    x, y, z = rotation_vector.unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    rotation = torch.matrix_exp(skew) @ torch.diag(xyz.new_tensor([1., -1., -1.]))
    scale = log_scale.exp()
    c2w = torch.linalg.inv(camera.w2c)
    affine = c2w[:3, :3] @ rotation * scale
    offset = c2w[:3, :3] @ translation + c2w[:3, 3]
    return xyz @ affine.T + offset, affine @ covariance @ affine.T
