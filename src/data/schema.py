from dataclasses import dataclass

import torch


@dataclass
class Camera:
    camera_id: str
    K: torch.Tensor
    w2c: torch.Tensor
    width: int
    height: int
    near: float = 0.01
    far: float = 100.0

    @classmethod
    def from_dict(cls, d, device="cpu", dtype=torch.float32):
        return cls(d["camera_id"], torch.tensor(d["K"], device=device, dtype=dtype),
                   torch.tensor(d["w2c"], device=device, dtype=dtype),
                   d["width"], d["height"], d.get("near", 0.01), d.get("far", 100.0))

    def as_dict(self):
        return dict(camera_id=self.camera_id, K=self.K.tolist(), w2c=self.w2c.tolist(),
                    width=self.width, height=self.height, near=self.near, far=self.far)

    def project(self, xyz):
        camera = xyz @ self.w2c[:3, :3].T + self.w2c[:3, 3]
        homogeneous = camera @ self.K.T
        uv = homogeneous[..., :2] / homogeneous[..., 2:].clamp_min(self.near * 0.01)
        return uv, camera[..., 2]


def look_at(position, target, width, height, focal, camera_id):
    position = torch.as_tensor(position, dtype=torch.float64)
    target = torch.as_tensor(target, dtype=torch.float64)
    forward = torch.nn.functional.normalize(target - position, dim=-1)
    right = torch.nn.functional.normalize(torch.linalg.cross(forward, position.new_tensor([0., 1., 0.])), dim=-1)
    down = torch.linalg.cross(forward, right)
    rotation = torch.stack([right, down, forward])
    w2c = torch.eye(4, dtype=position.dtype)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = -rotation @ position
    K = position.new_tensor([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    return Camera(camera_id, K, w2c, width, height)
