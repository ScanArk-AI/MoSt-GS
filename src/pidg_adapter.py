"""Load the PIDG Gaussian model for visual optimization and refinement."""
import importlib.util
import os
from pathlib import Path
import sys


def official_gaussian_model(upstream, build):
    upstream = upstream.resolve()
    sys.path.insert(0, str(upstream))
    # Resolve the VelocityNet import required by the pinned PIDG model.
    # MoSt-GS optimizes a uniform release velocity separately.
    from motion_utils import pidg
    sys.modules['motion_utils.time_evolving_material_field'] = pidg
    cwd = Path.cwd()
    build.mkdir(parents=True, exist_ok=True)
    try:
        os.chdir(build)
        # Load the Gaussian model directly to keep observation loading independent of PIDG.
        spec = importlib.util.spec_from_file_location(
            'pidg_canonical_gaussian_model', upstream / 'scene_PIDG/gaussian_model.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        GaussianModel = module.GaussianModel
        from utils.graphics_utils import BasicPointCloud
        from utils.general_utils import build_rotation
        from utils.sh_utils import eval_sh
    finally:
        os.chdir(cwd)
    return GaussianModel, BasicPointCloud, build_rotation, eval_sh
