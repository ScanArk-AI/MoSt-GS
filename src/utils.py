import json
import random
import shlex
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image


def read_config(path):
    with Path(path).open() as f:
        return yaml.safe_load(f)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def begin_run(path, config, seed):
    out = Path(path)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out / "command.txt").write_text(shlex.join(sys.argv) + "\n")
    (out / "seed.txt").write_text(f"{seed}\n")
    return out


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def image_tensor(path, device="cpu"):
    return torch.as_tensor(np.asarray(Image.open(path)).copy(), device=device, dtype=torch.float32) / 255


def save_image(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().numpy()
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    Image.fromarray(np.uint8(np.clip(array, 0, 1) * 255 + 0.5)).save(path)
