import json
from pathlib import Path

import numpy as np
import torch

from .schema import Camera
from ..utils import image_tensor


class ObservationSequence:
    """Load calibrated monocular frames, masks and available camera-space depth maps."""
    def __init__(self, path, device="cpu", dtype=torch.float32):
        self.path = Path(path)
        self.device, self.dtype = device, dtype
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        cameras = json.loads((self.path / "cameras.json").read_text())
        self.cameras = {c["camera_id"]: Camera.from_dict(c, device, dtype) for c in cameras}

    def observation(self, camera_id, frame, load_depth=True):
        name = f"{frame:06d}"
        obs = {"rgb": image_tensor(self.path / "rgb" / camera_id / (name + ".png"), self.device)}
        mask = self.path / "masks" / camera_id / (name + ".png")
        if mask.exists():
            obs["mask"] = image_tensor(mask, self.device)[..., None]
        depth = self.path / "depth" / camera_id / (name + ".npy")
        if load_depth and depth.exists():
            obs["depth"] = torch.as_tensor(np.load(depth, allow_pickle=False), device=self.device, dtype=self.dtype)[..., None]
        return obs
