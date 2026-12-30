"""Align the Gaussian prior to the first foreground mask and metric depth.

Fit one similarity transform to the visible surface at release. Apply the
same transform to the full prior, including its unobserved surface.
"""
import argparse
import json
from pathlib import Path

import _path
import numpy as np
import torch

from src.data.gaussian_volume import load_gaussians
from src.data.loader import ObservationSequence
from src.data.schema import Camera
from src.data.single_view_gaussians import object_similarity_to_world
from src.losses.render import render_loss
from src.rendering.gaussian_renderer import GaussianRenderer
from src.utils import begin_run, save_image, write_json


def backproject(depth, camera, valid):
    yy, xx = torch.meshgrid(torch.arange(camera.height, device=depth.device),
                            torch.arange(camera.width, device=depth.device), indexing='ij')
    pixel = torch.stack((xx, yy, torch.ones_like(xx)), -1).to(depth)
    rays = pixel @ torch.linalg.inv(camera.K).T
    return (rays * depth)[valid]


def image_score(image, target):
    pred, mask = image.alpha[..., 0] > .5, target['mask'][..., 0] > .5
    union = pred | mask
    covered = pred & mask & (target['depth'][..., 0] > 0)
    return dict(mask_iou=float((pred & mask).sum() / union.sum().clamp_min(1)),
        union_psnr_db=float(-10 * torch.log10((image.rgb - target['rgb']).square()[union].mean().clamp_min(1e-12))),
        covered_depth_rmse_m=float((image.depth[..., 0] - target['depth'][..., 0])[covered].square().mean().sqrt())
            if covered.any() else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gaussians', type=Path, required=True)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--camera-id', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=150)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--prior-yaw-degrees', type=float, default=0.,
                   help='Rotate the generated Y-up object before first-frame similarity alignment')
    a = p.parse_args()
    torch.set_num_threads(4)
    out = begin_run(a.output, {k:str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}, a.seed)
    source = {k:torch.as_tensor(v, dtype=torch.float32, device='cuda')
              for k,v in load_gaussians(a.gaussians).items()}
    angle = np.deg2rad(a.prior_yaw_degrees)
    yaw = source['xyz0'].new_tensor([[np.cos(angle), 0, np.sin(angle)],
                                    [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    source['xyz0'] = source['xyz0'] @ yaw.T
    source['cov0'] = yaw @ source['cov0'] @ yaw.T
    sequence = ObservationSequence(a.scene, 'cuda')
    camera = sequence.cameras[a.camera_id]
    target = sequence.observation(a.camera_id, 0)
    target['rgb'] *= target['mask']
    renderer = GaussianRenderer('cuda')
    # Initialize scale from the visible surfaces in the LGM front view
    # and the calibrated release frame.
    prior_report = json.loads((a.gaussians.parent / 'report.json').read_text())
    radius, fovy = prior_report['camera_radius'], prior_report['fovy_deg']
    size = 256
    focal = .5 * size / np.tan(np.deg2rad(fovy) / 2)
    K = source['xyz0'].new_tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    w2c = torch.eye(4, device='cuda')
    w2c[:3, :3] = torch.diag(source['xyz0'].new_tensor([1., -1., -1.]))
    w2c[2, 3] = radius
    prior_camera = Camera('generated_front', K, w2c, size, size)
    with torch.no_grad():
        prior_image = renderer(source['xyz0'], source['cov0'], source['opacity'], source['color'], prior_camera)
        prior_valid = (prior_image.alpha[..., 0] > .5) & (prior_image.depth[..., 0] > 0)
        target_valid = (target['mask'][..., 0] > .5) & (target['depth'][..., 0] > 0)
        if not prior_valid.any() or not target_valid.any():
            raise ValueError('Need visible prior foreground and observed initial metric Z depth')
        prior_surface = backproject(prior_image.depth, prior_camera, prior_valid)
        prior_surface[:, 2] -= radius
        observed_surface = backproject(target['depth'], camera, target_valid)
        scale = (observed_surface[:, :2].var(0).sum() / prior_surface[:, :2].var(0).sum()).sqrt()
        translation = observed_surface.mean(0) - scale * prior_surface.mean(0)
    log_scale = torch.nn.Parameter(scale.log())
    rotation = torch.nn.Parameter(torch.zeros(3, device='cuda'))
    translation = torch.nn.Parameter(translation)
    optimizer = torch.optim.Adam([
        dict(params=[log_scale], lr=.01), dict(params=[rotation], lr=.005),
        dict(params=[translation], lr=.01)])
    best, records = float('inf'), []
    for step in range(a.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        xyz, cov = object_similarity_to_world(source['xyz0'], source['cov0'], camera,
                                               log_scale, rotation, translation)
        image = renderer(xyz, cov, source['opacity'], source['color'], camera)
        observed_mask = target['mask']
        intersection = (image.alpha * observed_mask).sum()
        soft_iou = intersection / (image.alpha + observed_mask - image.alpha * observed_mask).sum().clamp_min(1e-8)
        loss, terms = render_loss(image, target, dict(rgb=0., mask=.1, depth_visible=1.), 1.)
        loss = loss + 1 - soft_iou
        value = float(loss.detach())
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite initial prior registration objective')
        if value < best:
            best = value
            best_step = step
            best_xyz, best_cov = xyz.detach().clone(), cov.detach().clone()
            best_transform = dict(scale=float(log_scale.exp().detach()),
                camera_rotation_vector=rotation.detach().cpu().tolist(),
                camera_translation_m=translation.detach().cpu().tolist())
        record = dict(step=step, objective=value, scale=float(log_scale.exp().detach()))
        records.append(record)
        if step % 25 == 0 or step == a.steps:
            print(json.dumps(record), flush=True)
        if step == 0:
            save_image(out / 'initial_alignment.png', image.rgb)
        if step < a.steps:
            loss.backward()
            for parameter in (log_scale, rotation, translation):
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError('Invalid similarity registration gradients')
            optimizer.step()
    with torch.no_grad():
        best_image = renderer(best_xyz, best_cov, source['opacity'], source['color'], camera)
    np.savez_compressed(out / 'gaussians.npz', xyz0=best_xyz.cpu().numpy(), cov0=best_cov.cpu().numpy(),
                        opacity=source['opacity'].cpu().numpy(), color=source['color'].cpu().numpy())
    for name, image in [('registered_pred', best_image.rgb), ('registered_alpha', best_image.alpha),
                         ('initial_target', target['rgb']), ('initial_mask', target['mask'])]:
        save_image(out / (name + '.png'), image)
    report = dict(gaussians=len(best_xyz), coordinates='metric world, OpenCV c2w',
        prior_yaw_degrees=a.prior_yaw_degrees,
        source=str(a.gaussians.resolve()), initial_camera=a.camera_id, initial_frame=0,
        best_step=best_step, transform=best_transform, objective=best, scores=image_score(best_image, target),
        preserves_generated_back=True, source_mesh_read=False, source_orbit_read=False,
        source_motion_read=False, future_frames_read=False,
        supervision='Initial measured Mask and camera Z depth; RGB reported only',
        limitation='Unobserved back and volume remain a generative category prior, not measured geometry')
    write_json(out / 'report.json', report)
    write_json(out / 'metrics.json', dict(per_step=records))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
