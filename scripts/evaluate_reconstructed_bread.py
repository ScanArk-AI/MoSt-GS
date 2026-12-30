"""Replay a fitted MoSt-GS trajectory and export rendered frames and MPM states.

Use the fitted release state with fixed model parameters. Export deformation
gradients, reference volumes and particle identities for stress recovery.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from src.data.loader import ObservationSequence
from src.losses.render import render_loss
from src.physics.genesis_bridge import GenesisMPMBridge
from src.rendering.gaussian_renderer import GaussianRenderer
from src.representation.mpm_asset import MPMAsset
from src.representation.dual_gaussian import HexPlaneAttributeField, compose_gaussians
from src.utils import save_image
from src.observations import bread_observation, bread_render_weights


def score(image, target):
    """Measure PSNR on the target foreground and the silhouette union.

    Compute depth RMSE on valid foreground pixels. The covered variant
    also requires predicted foreground. Multiply the IoU fraction and
    depth RMSE in meters by 100 for the percentage and cm used in Table 1.
    """
    mask = target['mask'][..., 0] > .5
    pred = image.alpha[..., 0] > .5
    union = mask | pred
    mse = (image.rgb-target['rgb']).square()[union].mean().item()
    fg_mse = (image.rgb - target['rgb']).square()[mask].mean().item() if mask.any() else None
    depth_rmse = covered_depth_rmse = None
    if 'depth' in target:
        valid = mask & (target['depth'][..., 0] > 0)
        error = (image.depth[..., 0] - target['depth'][..., 0]).square()
        if valid.any():
            depth_rmse = error[valid].mean().sqrt().item()
        if (valid & pred).any():
            covered_depth_rmse = error[valid & pred].mean().sqrt().item()
    return dict(foreground_psnr_db=float(-10*np.log10(max(fg_mse, 1e-12))) if fg_mse is not None else None,
                union_psnr_db=float(-10*np.log10(max(mse, 1e-12))) if union.any() else None,
                mask_iou=float((mask & pred).sum().item()/max(union.sum().item(), 1)),
                target_mask_recall=float((mask & pred).sum().item()/max(mask.sum().item(), 1)),
                depth_rmse_m=depth_rmse,
                covered_depth_rmse_m=covered_depth_rmse)


def mean_scores(records):
    """Average each metric over the frames for which it is available."""
    keys = ('foreground_psnr_db', 'union_psnr_db', 'mask_iou', 'target_mask_recall', 'depth_rmse_m',
            'covered_depth_rmse_m')
    result = {'depth_frames_scored': sum(r['depth_rmse_m'] is not None for r in records)}
    for key in keys:
        values = [r[key] for r in records if r[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--last-frame', type=int, help='Inclusive, defaults to the last training frame')
    p.add_argument('--check-render-objective', action='store_true',
                   help='Compare the replayed rendering loss with the saved training value')
    p.add_argument('--record-render-objective', action='store_true',
                   help='Record rendering losses without comparing against a training log')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    if ckpt['method'] != 'ours_dual_cov':
        raise ValueError('Expected a MoSt-GS reconstruction checkpoint')
    if a.last_frame is None:
        a.last_frame = max(ckpt['config']['scene']['train_frames'])
    asset = MPMAsset(ckpt['asset_path'], 'cuda')
    # Use the same Genesis integration and contact model as during fitting.
    bridge = GenesisMPMBridge(asset.particles, ckpt['config'], requires_grad=True)
    try:
        with torch.no_grad():
            states = bridge.forward(ckpt['initial_velocity'].cuda(), a.last_frame)
        dual_mode = ckpt['dual_mode']
        dual_field = HexPlaneAttributeField(ckpt['config']).cuda()
        dual_field.load_state_dict(ckpt['hexplane_state_dict'])
        dual_field.eval()
        dynamic = ObservationSequence(ckpt['scene_path'], 'cuda')
        renderer = GaussianRenderer('cuda')
        dynamic_records = []
        with torch.no_grad():
            for frame in range(a.last_frame+1):
                camera, target = bread_observation(dynamic, frame)
                xyz, affine = asset.positions_and_affine(states[frame].pos[0], states[frame].F[0])
                attrs = dual_field(asset.arrays['xyz0'], frame, ckpt['config']['scene']['fps'])
                xyz, cov, opacity, color_delta = compose_gaussians(asset, xyz, affine, attrs, dual_mode)
                color = (asset.view_colors(xyz, camera) + color_delta).clamp(0, 1)
                image = renderer(xyz, cov, opacity, color, camera)
                save_image(a.output/f'dynamic_{frame:06d}_pred.png', image.rgb)
                save_image(a.output/f'dynamic_{frame:06d}_target.png', target['rgb'])
                save_image(a.output/f'dynamic_{frame:06d}_pred_alpha.png', image.alpha)
                save_image(a.output/f'dynamic_{frame:06d}_target_mask.png', target['mask'])
                split = 'train' if frame in ckpt['config']['scene']['train_frames'] else (
                    'interpolation' if frame <= max(ckpt['config']['scene']['train_frames']) else 'future')
                if ckpt.get('evaluation_only_action'):
                    split = 'heldout'
                dynamic_records.append(dict(frame=frame, time_s=frame/ckpt['config']['scene']['fps'],
                                            split=split, **score(image, target)))
                if a.check_render_objective or a.record_render_objective:
                    objective, _ = render_loss(image, target, bread_render_weights(ckpt['config'], frame),
                                               ckpt['config']['scene']['length_scale'])
                    dynamic_records[-1]['render_objective'] = float(objective)
        np.savez_compressed(a.output/'native_mpm.npz',
            x=np.stack([s.pos[0].detach().cpu().numpy() for s in states]),
            v=np.stack([s.vel[0].detach().cpu().numpy() for s in states]),
            F=np.stack([s.F[0].detach().cpu().numpy() for s in states]),
            time=np.arange(len(states))/ckpt['config']['scene']['fps'],
            particle_id=asset.particles.persistent_id.cpu().numpy(),
            volume0=asset.particles.volume0.cpu().numpy(), mass=asset.particles.mass.cpu().numpy())
    finally:
        bridge.close()
    summary = dict(checkpoint_step=ckpt['step'], asset_path=ckpt['asset_path'],
                   initial_gaussians=len(asset.arrays['xyz0']),
                   fixed_particles=len(asset.particles.xyz0),
                   dynamic_split_mean={split:mean_scores([r for r in dynamic_records if r['split']==split])
                                       for split in ('train','interpolation','future','heldout')
                                       if any(r['split']==split for r in dynamic_records)},
                   dynamic_per_frame=dynamic_records,
                   method=ckpt['method'],geometry_oracle_used=False,source_stress_used=False)
    summary['native_integration_reference_path'] = True
    summary['evaluation_updates_parameters'] = False
    if a.check_render_objective or a.record_render_objective:
        summary['frozen_training_render_objective'] = float(np.mean(
            [r['render_objective'] for r in dynamic_records if r['split'] == 'train']))
    if a.check_render_objective:
        measured = float(np.mean([r['render_objective'] for r in dynamic_records if r['split'] == 'train']))
        training_log = json.loads((a.checkpoint.parent/'metrics.json').read_text())
        recorded = next(r['render_objective'] for r in training_log['per_step'] if r['step'] == ckpt['step'])
        summary['render_objective_check'] = dict(frozen_mean=measured,
            saved=float(recorded), reference='training metrics render_objective at the checkpoint step',
            absolute_difference=abs(measured-float(recorded)))
    (a.output/'evaluation.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({key:summary[key] for key in ('initial_gaussians','fixed_particles','dynamic_split_mean')}))


if __name__ == '__main__':
    main()
