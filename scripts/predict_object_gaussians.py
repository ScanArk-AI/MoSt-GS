"""Generate a Gaussian prior with ImageDream and LGM from the first RGB frame and mask.

ImageDream synthesizes views for LGM from a single observation. The output
uses normalized object coordinates. Align it to the first mask and metric
depth before sampling material points.
"""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import subprocess
import sys

import _path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from src.data.loader import ObservationSequence
from src.utils import begin_run, seed_all, save_image, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--camera-id', required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--imagedream', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--diffusion-steps', type=int, default=30)
    p.add_argument('--prompt', default='')
    p.add_argument('--negative-prompt', default='')
    a = p.parse_args()
    seed_all(a.seed)
    torch.set_num_threads(4)
    out = begin_run(a.output, {k:str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}, a.seed)
    sys.path.insert(0, str(a.upstream.resolve()))
    from diffusers import AutoencoderKL, DDIMScheduler
    from safetensors.torch import load_file
    from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModel, CLIPImageProcessor
    from kiui.op import recenter
    from mvdream.mv_unet import MultiViewUNetModel
    from mvdream.pipeline_mvdream import MVDreamPipeline
    from core.models import LGM
    from core.options import config_defaults

    sequence = ObservationSequence(a.scene)
    observation = sequence.observation(a.camera_id, 0)
    rgb, mask = observation['rgb'].numpy(), observation['mask'].numpy()
    rgba = np.concatenate((rgb, mask), -1)
    cropped = recenter(rgba, mask[..., 0] > .5, border_ratio=.2)
    image = cropped[..., :3] * cropped[..., 3:] + 1 - cropped[..., 3:]
    save_image(out / 'conditioning_image.png', image)
    dtype = torch.float16
    # Use the local ImageDream components with the LGM multiview pipeline.
    pipe = MVDreamPipeline(
        vae=AutoencoderKL.from_pretrained(a.imagedream / 'vae', torch_dtype=dtype),
        unet=MultiViewUNetModel.from_pretrained(a.imagedream / 'unet', torch_dtype=dtype),
        tokenizer=CLIPTokenizer.from_pretrained(a.imagedream / 'tokenizer'),
        text_encoder=CLIPTextModel.from_pretrained(a.imagedream / 'text_encoder', torch_dtype=dtype),
        scheduler=DDIMScheduler.from_pretrained(a.imagedream / 'scheduler'),
        feature_extractor=CLIPImageProcessor.from_pretrained(a.imagedream / 'feature_extractor'),
        image_encoder=CLIPVisionModel.from_pretrained(a.imagedream / 'image_encoder', torch_dtype=dtype),
    ).to('cuda')
    generated = pipe(a.prompt, image.astype(np.float32), guidance_scale=5.,
                     num_inference_steps=a.diffusion_steps, elevation=0,
                     negative_prompt=a.negative_prompt,
                     generator=torch.Generator(device='cuda').manual_seed(a.seed))
    views = np.stack([generated[i] for i in (1, 2, 3, 0)])
    for index, view in enumerate(views):
        save_image(out / f'generated_prior_{index}.png', view)
    np.save(out / 'generated_prior_views.npy', views)
    del pipe, generated
    gc.collect()
    torch.cuda.empty_cache()
    options = replace(config_defaults['big'], lambda_lpips=0.)
    model = LGM(options)
    model.load_state_dict(load_file(str(a.checkpoint)), strict=True)
    model.half().cuda().eval()
    inputs = torch.from_numpy(views).permute(0, 3, 1, 2).float().cuda()
    inputs = F.interpolate(inputs, (options.input_size, options.input_size), mode='bilinear', align_corners=False)
    mean = inputs.new_tensor([.485, .456, .406])[None, :, None, None]
    std = inputs.new_tensor([.229, .224, .225])[None, :, None, None]
    inputs = torch.cat(((inputs - mean) / std, model.prepare_default_rays('cuda')), 1)[None]
    with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
        gaussians = model.forward_gaussians(inputs)[0].float().cpu().numpy()
    # Apply the opacity threshold used by the LGM PLY exporter.
    keep = gaussians[:, 3] >= .005
    gaussians = gaussians[keep]
    rotation = Rotation.from_quat(gaussians[:, [8, 9, 10, 7]]).as_matrix()
    affine = rotation * gaussians[:, None, 4:7]
    covariance = affine @ affine.transpose(0, 2, 1)
    np.savez_compressed(out / 'normalized_gaussians.npz', xyz0=gaussians[:, :3],
                        cov0=covariance.astype(np.float32), opacity=gaussians[:, 3:4],
                        color=gaussians[:, 11:14])
    report = dict(model='ImageDream + LGM big fixrot', seed=a.seed,
        source_commit=subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'], text=True).strip(),
        imagedream_directory=str(a.imagedream.resolve()), checkpoint=str(a.checkpoint.resolve()),
        initial_camera=a.camera_id, initial_frame=0, gaussians=len(gaussians),
        source_rgb_read=True, source_mask_read=True, source_depth_read_by_network=False,
        extra_observations=False, source_mesh_read=False, source_canonical_read=False,
        generated_views='4 synthesized prior views, not measured observations',
        prompt=a.prompt, negative_prompt=a.negative_prompt,
        coordinates='normalized object, Y up; NOT metric and NOT ready for MPM',
        camera_radius=options.cam_radius, fovy_deg=options.fovy)
    write_json(out / 'report.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
