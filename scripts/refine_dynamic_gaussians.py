"""Jointly optimize reference geometry, uniform release velocity and appearance.

Each rollout starts at release with fixed material parameters, particle
identities, masses and reference volumes. Between rollouts, image gradients
guide Gaussian refinement. Persistent density or volume discrepancies
can trigger PBS and rebinding (Secs. 4.4–4.5).
"""
import argparse
import json
import csv
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import _path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from torch.utils.checkpoint import checkpoint

from src.pidg_adapter import official_gaussian_model
from src.data.loader import ObservationSequence
from src.data.gaussian_volume import (covariance_from_gaussian_factors, estimate_reference_domain,
                                     compare_reference_domains)
from src.losses.render import render_loss
from src.losses.reference_surface import ReferenceSurfaceLoss
from src.physics.genesis_bridge import GenesisMPMBridge
from src.rendering.gaussian_renderer import GaussianRenderer
from src.representation.dual_gaussian import HexPlaneAttributeField, compose_gaussians
from src.representation.mpm_asset import MPMAsset, build_clustered_mpm_asset
from src.representation.particle_reference import ParticleReferenceGeometry, project_gaussian_material_support
from src.representation.reference_diagnostics import ReferenceDiagnostics
from src.training_state import (cpu_tree, random_state, restore_random_state, frame_schedule,
                                gaussian_state, restore_gaussian_parameters, restore_gaussian_optimizer)
from src.utils import begin_run, read_config, seed_all, write_json
from src.observations import bread_observation, bread_render_weights


def live_asset(initial, model, rotation_fn):
    """Combine current visual parameters with the material samples of this stage."""
    arrays = dict(initial.arrays)
    affine = rotation_fn(model.get_rotation) * model.get_scaling[:, None, :]
    arrays.update(xyz0=model.get_xyz, cov0=affine @ affine.transpose(-1, -2),
                  opacity=model.get_opacity,
                  color=(.5 + .28209479177387814 * model._features_dc[:, 0]).clamp(0, 1),
                  sh_dc=model._features_dc[:, 0],
                  sh_rest=model._features_rest.transpose(1, 2).flatten(1),
                  gaussian_cluster_id=model.particle_indices)
    return MPMAsset.from_tensors(arrays, model.get_xyz.device)


def frame_render_loss(asset, state, field, frame, camera, target, renderer, config):
    """Render the transported Gaussians and evaluate the image terms of Eq. (13)."""
    xyz, affine = asset.positions_and_affine(state.pos[0], state.F[0])
    attributes = field(asset.arrays['xyz0'], frame, config['scene']['fps'])
    xyz, covariance, opacity, delta = compose_gaussians(asset, xyz, affine, attributes, 'mpm_cov')
    image = renderer(xyz, covariance, opacity, (asset.view_colors(xyz, camera) + delta).clamp(0, 1), camera)
    loss, terms = render_loss(image, target, bread_render_weights(config, frame), config['scene']['length_scale'])
    return loss, terms, image.viewspace_points, image.radii


def reference_gaussians(asset, model):
    """Collect reference centers, base covariances and opacities for domain estimation."""
    visual = {k:v.detach().cpu().numpy().copy() for k,v in asset.arrays.items()
              if k in ('xyz0','cov0','opacity','color','sh_dc','sh_rest','sh_world_to_local')}
    visual['cov0'] = covariance_from_gaussian_factors(
        model._scaling.detach().cpu().numpy(), model._rotation.detach().cpu().numpy())
    return visual


@torch.no_grad()
def diagnostic_reference_domain(initial, model, geometry, rotation_fn, options, snapshot_id):
    domain = estimate_reference_domain(reference_gaussians(
        geometry(live_asset(initial, model, rotation_fn)), model), options, snapshot_id)
    return domain


def append_event(path, record):
    with path.open('a') as f:
        f.write(json.dumps(record, allow_nan=False) + '\n')


def resample_reference(asset, model, output, options, density, id_start, support_radius=None):
    """Rebuild the material domain, resample its interior and rebind the Gaussians."""
    output.mkdir(parents=True, exist_ok=False)
    # Reconstruct base covariances from rotation and scale in double
    # precision to retain thin axes during domain estimation.
    visual = reference_gaussians(asset, model)
    domain_started = time.perf_counter()
    domain = estimate_reference_domain(visual, options, snapshot_id=str(output / 'gaussians.npz'))
    domain_s = time.perf_counter()-domain_started
    source = output / 'gaussians.npz'
    np.savez_compressed(source, **visual)
    pbs_started = time.perf_counter()
    build_clustered_mpm_asset(source, output / 'asset', options['spacing'], options['voxel_size'],
        options['threshold'], density, iterations=options['iterations'],
        volume_options=options.get('volume_options'), reference_domain=domain)
    result = MPMAsset(output / 'asset')
    result.arrays['particle_id'] += id_start
    preprojection = result.arrays['xyz0'].numpy().copy()
    error = np.linalg.norm(preprojection - visual['xyz0'], axis=1)
    transfer = dict(domain_build_s=domain_s, pbs_asset_build_s=time.perf_counter()-pbs_started,
                    canonical_transfer_rms_m=float(np.sqrt(np.mean(error**2))),
                    canonical_transfer_max_m=float(error.max()))
    np.savez_compressed(output / 'reference_transfer.npz',
                        Z_before=visual['xyz0'], Z_after_before_projection=preprojection)
    if support_radius is not None:
        projection = project_gaussian_material_support(
            result.arrays['xyz0'], result.arrays['cluster_centers'],
            result.arrays['gaussian_cluster_id'], support_radius)
        write_json(output / 'gaussian_support_projection.json', projection)
        transfer['support_projection'] = projection
    post_visual = dict(visual, xyz0=result.arrays['xyz0'].numpy())
    audit_started = time.perf_counter()
    post_domain = estimate_reference_domain(post_visual, options,
                                            snapshot_id=str(output / 'asset/asset.npz'))
    transfer['domain_after_new_chart_projection'] = compare_reference_domains(domain, post_domain)
    transfer['post_projection_domain_audit_s'] = time.perf_counter()-audit_started
    write_json(output / 'reference_transfer.json', transfer)
    np.savez_compressed(output / 'asset' / 'asset.npz',
                        **{k:v.numpy() for k,v in result.arrays.items()})
    return MPMAsset(output / 'asset', asset.particles.xyz0.device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--asset', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--upstream', type=Path, default=Path('external/pidg'))
    p.add_argument('--build-directory', type=Path, required=True)
    p.add_argument('--resume', type=Path, help='Resume from an iteration boundary in a new output directory')
    p.add_argument('--stop-after-updates', type=int, help='Save the state after this many updates and stop before the next rollout')
    a = p.parse_args()
    config = read_config(a.config)
    resume = torch.load(a.resume, map_location='cpu', weights_only=False) if a.resume else None
    if resume and (resume.get('format') != 'dynamic_gaussians_boundary_v1' or resume['config'] != config):
        raise ValueError('Resume requires a full boundary checkpoint and the same training configuration')
    seed_all(config['training']['seed'])
    torch.set_num_threads(config['training']['threads'])
    out = begin_run(a.output, config, config['training']['seed'])
    initial = MPMAsset(a.asset, 'cuda')
    if resume:
        initial = MPMAsset.from_tensors(resume['stage_asset'], 'cuda')
        initial.path = Path(resume['stage_asset_path'])
    if 'cluster_centers' not in initial.arrays:
        raise ValueError('Dynamic growth requires a clustered PBS asset')
    options = config['gaussian_refinement']
    frames = config['scene']['train_frames']
    depth_frames = config['scene'].get('depth_frames', frames)
    if not set(depth_frames).issubset(frames):
        raise ValueError('Depth supervision frames must belong to training frames')
    steps = config['training']['steps']
    freeze = int(options['freeze_topology_step'])
    if not 0 < freeze <= steps:
        raise ValueError('Need 0 < freeze_topology_step <= training.steps')
    particle_options = config['particle_refinement']
    support_radius = None
    if 'material_support_radius_factor' in options:
        factor = float(options['material_support_radius_factor'])
        if not particle_options or not np.isfinite(factor) or factor <= 0:
            raise ValueError('Material support needs particle_refinement.spacing and a positive finite radius factor')
        support_radius = factor * float(particle_options['spacing'])
        if not np.isfinite(support_radius) or support_radius <= 0:
            raise ValueError('Material support radius must be finite and positive')
    resampling = particle_options['resampling']
    if resampling['mode'] != 'event':
        raise ValueError('MoSt-GS requires adaptive PBS resampling')
    # Initialize Genesis before allocating the Gaussian model and CUDA renderer.
    bridge = GenesisMPMBridge(initial.particles, config, requires_grad=True)
    try:
        GaussianModel, BasicPointCloud, rotation_fn, _ = official_gaussian_model(a.upstream, a.build_directory)
        rest = initial.arrays.get('sh_rest')
        degree = int(np.sqrt(1 + (rest.shape[1] // 3 if rest is not None else 0))) - 1
        model = GaussianModel(sh_degree=degree)
        model.create_from_pcd(BasicPointCloud(points=initial.arrays['xyz0'].cpu().numpy(),
            colors=initial.arrays['color'].cpu().numpy(), normals=np.zeros_like(initial.arrays['color'].cpu().numpy())), 1.)
        eigenvalues, axes = np.linalg.eigh(initial.arrays['cov0'].cpu().numpy())
        axes[np.linalg.det(axes) < 0, :, 0] *= -1
        quaternions = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
        with torch.no_grad():
            model._scaling.copy_(torch.as_tensor(.5 * np.log(eigenvalues), device='cuda'))
            model._rotation.copy_(torch.as_tensor(quaternions, device='cuda'))
            model._opacity.copy_(torch.logit(initial.arrays['opacity'].clamp(1e-5, 1 - 1e-5)))
            if 'sh_dc' in initial.arrays:
                model._features_dc.copy_(initial.arrays['sh_dc'][:, None])
            if rest is not None:
                model._features_rest.copy_(rest.reshape(len(rest), 3, -1).transpose(1, 2))
        model.active_sh_degree = degree
        model.particle_indices = initial.arrays['gaussian_cluster_id'].clone()
        if resume:
            restore_gaussian_parameters(model, resume['gaussian'], 'cuda')
        gaussian_training_args = SimpleNamespace(percent_dense=options['percent_dense'],
            position_lr_init=options['position_lr'], position_lr_final=options['position_lr'],
            position_lr_delay_mult=1., position_lr_max_steps=steps,
            feature_lr=options['feature_lr'], opacity_lr=options['opacity_lr'],
            scaling_lr=options['scaling_lr'], rotation_lr=options['rotation_lr'],
            velocity_net_lr=0., force_sigma_lr=0.)
        model.training_setup(gaussian_training_args)
        if resume:
            restore_gaussian_optimizer(model, resume['gaussian'], 'cuda')
        v0 = torch.nn.Parameter(initial.particles.xyz0.new_tensor(config['training']['initial_velocity'])[None])
        field = HexPlaneAttributeField(config).cuda()
        geometry = ParticleReferenceGeometry(initial)
        parameter_groups = [dict(params=[v0], lr=config['training'].get('velocity_lr', config['training']['lr'])),
                            dict(params=field.parameters(), lr=config['training'].get('field_lr', config['training']['lr']))]
        particle_group = dict(params=[geometry.positions], lr=particle_options['position_lr'])
        parameter_groups.append(particle_group)
        optimizer = torch.optim.Adam(parameter_groups)
        sequence = ObservationSequence(a.scene, 'cuda')
        # The paper presets supervise depth only at release, even if later maps exist.
        targets = {f: bread_observation(sequence, f, load_depth=f in depth_frames) for f in frames}
        renderer = GaussianRenderer('cuda')
        tree = cKDTree(initial.arrays['cluster_centers'].cpu().numpy())
        extent = float(torch.linalg.vector_norm(initial.arrays['xyz0'].amax(0) - initial.arrays['xyz0'].amin(0)))
        records, topology, particle_topology, support_projections = [], [], [], []
        if support_radius is not None and not resume:
            support_projections.append(dict(step=0, phase='initial',
                **project_gaussian_material_support(model._xyz, initial.arrays['cluster_centers'],
                                                    model.particle_indices, support_radius)))
            write_json(out / 'gaussian_support_protocol.json', dict(
                radius_factor=options['material_support_radius_factor'], radius_m=support_radius,
                frame='reference material chart, before shared PBS reference displacement',
                policy='project visual centers after optimizer updates, growth and PBS resampling',
                binding='retain assigned charts between existing growth/resampling boundaries',
                physical_particles_or_mass_modified_by_projection=False,
                gaussian_count_modified_by_projection=False, opacity_or_covariance_modified=False))
        next_particle_id = int(initial.particles.persistent_id.max()) + 1
        schedule = frame_schedule(config)
        start_step, pending, stage_id = 0, None, 0
        diagnostic_rows = []
        transfer_records = []
        baseline_row = None
        surface_options = config.get('reference_surface')
        surface = ReferenceSurfaceLoss(surface_options) if surface_options else None
        if resume:
            geometry.load_state_dict(resume['geometry'])
            v0.data.copy_(resume['v0'].to(v0.device))
            field.load_state_dict(resume['field'])
            optimizer.load_state_dict(resume['optimizer'])
            particle_group = next(group for group in optimizer.param_groups
                                  if any(p is geometry.positions for p in group['params']))
            start_step, pending, stage_id = resume['completed_updates'], resume['pending'], resume['stage_id']
            next_particle_id = resume['next_particle_id']
            schedule = resume['frame_schedule']
            records, topology, particle_topology = resume['records'], resume['topology'], resume['particle_topology']
            support_projections, transfer_records = resume['support_projections'], resume['transfer_records']
            diagnostic_rows = resume['diagnostic_rows']
            diagnostics = ReferenceDiagnostics.from_state_dict(resume['diagnostics'])
            extent = resume['extent']
            restore_random_state(resume['random_state'])
            if surface is not None:
                surface.load_state_dict(resume['reference_surface'], 'cuda')
            if a.stop_after_updates is not None and a.stop_after_updates <= start_step:
                raise ValueError('Stop boundary must be later than the restored boundary')
        else:
            baseline_started = time.perf_counter()
            domain = diagnostic_reference_domain(initial, model, geometry, rotation_fn,
                                                  particle_options, snapshot_id='initial_after_support')
            diagnostics = ReferenceDiagnostics(geometry.reference.detach().cpu().numpy(),
                initial.particles.persistent_id.cpu().numpy(), initial.particles.volume0.cpu().numpy(),
                particle_options['spacing'], resampling, domain)
            write_json(out / 'diagnostic_baseline.json', dict(
                initial_coverage=diagnostics.initial_coverage, d_cov_m=diagnostics.coverage_distance,
                epsilon_sdf_m=diagnostics.epsilon_sdf, construction=domain.report,
                options=diagnostics.options, sdf_exterior='trilinear padded grid with negative distance extension'))
            baseline_row = diagnostics.probe(geometry.positions.detach().cpu().numpy(),
                initial.particles.persistent_id.cpu().numpy(), 0, domain, force=True)
            baseline_row['diagnostic_s'] = time.perf_counter()-baseline_started
            del domain
        write_json(out / 'frame_schedule.json', schedule)
        save_every = config['training'].get('save_every', steps)
        batch_size = config['training'].get('batch_frames', len(frames))
        best = float('inf')
        if resume:
            best = resume['best']
        root = Path(__file__).resolve().parents[1]
        code_version = dict(commit=None, worktree=None, source_root=str(root),
                            entrypoint=str(Path(__file__).resolve()))
        if (root / '.git').exists():
            code_version.update(
                commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                worktree=subprocess.check_output(['git', 'diff', '--stat'], cwd=root, text=True))
        write_json(out / 'code_version.json', code_version)

        def save_boundary(completed, label=None):
            schedule['cursor'] = completed
            write_json(out / 'frame_schedule.json', schedule)
            data = dict(format='dynamic_gaussians_boundary_v1', completed_updates=completed,
                scene_path=str(a.scene.resolve()), initial_asset_path=str(a.asset.resolve()),
                config_path=str(a.config.resolve()),
                stage_id=stage_id, stage_asset=cpu_tree(initial.arrays), stage_asset_path=str(initial.path.resolve()),
                geometry=cpu_tree(geometry.state_dict()),
                v0=cpu_tree(v0), field=cpu_tree(field.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
                gaussian=gaussian_state(model), config=config, code_version=code_version,
                pending=pending, next_particle_id=next_particle_id, frame_schedule=schedule,
                random_state=random_state(), diagnostics=diagnostics.state_dict(),
                records=records, topology=topology, particle_topology=particle_topology,
                support_projections=support_projections, transfer_records=transfer_records,
                diagnostic_rows=diagnostic_rows, extent=extent, best=best,
                reference_surface=surface.state_dict() if surface is not None else None)
            path = out / (f'{label}.pt' if label else f'boundary_{completed:06d}.pt')
            torch.save(data, path)
            write_json(out / 'boundary_status.json', dict(completed_updates=completed, checkpoint=str(path.resolve()),
                pending=pending, stage_id=stage_id, events_used=len(particle_topology)))

        def log_diagnostic(row):
            diagnostic_rows.append(row)
            append_event(out / 'events.jsonl', dict(kind='probe', **row,
                         automatic_mode=resampling['mode'], pending=pending))
            with (out / 'diagnostics.csv').open('w', newline='') as f:
                keys = list(dict.fromkeys(k for item in diagnostic_rows for k in item))
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(diagnostic_rows)
        write_json(out / 'protocol.json', dict(training_pairs=[[f, f'frame_{f:06d}'] for f in frames],
            initial_asset=str(a.asset.resolve()), material_fixed=True,
            particle_count_and_ids_fixed=False,
            particle_count_ids_mass_fixed_within_rollout=True,
            particle_reference_positions_fixed=False,
            depth_supervision_frames=depth_frames,
            source_motion_labels_read=False, reference_orbit_read=False,
            topology_freeze_step=freeze, canonical_position_freeze_step=freeze if freeze < steps else None,
            gradient='view-space centers after native MPM x/F transport; mean loss over declared frames',
            binding='nearest fixed canonical PBS cluster after growth and at freeze',
            visual_appearance=f'degree-{degree} SH canonical optimization plus HexPlane residuals'))
        write_json(out / 'particle_refinement_protocol.json', dict(
            position='individual reference positions; image gradient through shared reference warp and native MPM',
            gaussian_reference='cluster-interpolated particle displacement, plus trainable Gaussian centers',
            covariance='independently optimized visual covariance, dynamically transported by native F',
            quadrature=particle_options,
            volume_policy='offline Gaussian occupancy and equal V/N at resampling; lumped V/m fixed within stage',
            density_fixed=True, topology_gradient=False,
            optimize_initial_geometry=True, enable_pbs_resampling=True,
            resampling_mode=resampling['mode'],
            state='always replay from t0; no intermediate-state particle injection',
            particle_ids='fresh ID range for every resampled quadrature stage',
            limitation='continuous position updates do not have a differentiable volume/quadrature update'))
        if not resume:
            if baseline_row is not None:
                log_diagnostic(baseline_row)
            save_boundary(0)
        else:
            # Save the restored state before applying any pending PBS event.
            save_boundary(start_step)
        for step in range(start_step, steps + 1):
            if pending is not None:
                if pending['completed_updates'] != step:
                    raise ValueError('Pending PBS event does not match iteration boundary')
                event_started = time.perf_counter()
                current = geometry(live_asset(initial, model, rotation_fn))
                previous_count = len(initial.particles.xyz0)
                previous_volume = float(initial.particles.volume0.sum())
                old_positions = geometry.positions
                learning_rates_before = [group['lr'] for group in optimizer.param_groups]
                updated = resample_reference(current, model, out / 'particle_stages' / f'{step:06d}',
                                             particle_options, config['material']['rho'], next_particle_id,
                                             support_radius=support_radius)
                del current
                if surface is not None:
                    surface.invalidate()
                if support_radius is not None:
                    support_projections.append(dict(step=step, phase='resampling', **json.loads(
                        (out / 'particle_stages' / f'{step:06d}' / 'gaussian_support_projection.json').read_text())))
                with torch.no_grad():
                    model._xyz.copy_(updated.arrays['xyz0'])
                # Keep the appearance and velocity moments and reset Adam
                # for the new material positions.
                optimizer.zero_grad(set_to_none=True)
                model.optimizer.zero_grad(set_to_none=True)
                optimizer.state.pop(geometry.positions, None)
                bridge.close()
                bridge = None
                initial = updated
                geometry = ParticleReferenceGeometry(initial)
                particle_group['params'] = [geometry.positions]
                if not any(p is geometry.positions for group in optimizer.param_groups for p in group['params']):
                    raise RuntimeError('New reference positions are absent from the optimizer')
                if any(p is old_positions for group in optimizer.param_groups for p in group['params']):
                    raise RuntimeError('Old reference positions remain in the optimizer')
                if old_positions in optimizer.state or geometry.positions in optimizer.state:
                    raise RuntimeError('Reference optimizer state was not reset at new particle identities')
                if learning_rates_before != [group['lr'] for group in optimizer.param_groups]:
                    raise RuntimeError('PBS rebuild unexpectedly changed global learning rates')
                for active_optimizer in (optimizer, model.optimizer):
                    for group in active_optimizer.param_groups:
                        for parameter in group['params']:
                            for name in ('exp_avg', 'exp_avg_sq'):
                                value = active_optimizer.state.get(parameter, {}).get(name)
                                if value is not None and (value.shape != parameter.shape or value.device != parameter.device):
                                    raise RuntimeError(f'PBS rebuild left an incompatible Adam {name}')
                next_particle_id += len(initial.particles.xyz0)
                model.particle_indices = initial.arrays['gaussian_cluster_id'].clone()
                tree = cKDTree(initial.arrays['cluster_centers'].cpu().numpy())
                training_rng = random_state()
                bridge_started = time.perf_counter()
                bridge = GenesisMPMBridge(initial.particles, config, requires_grad=True)
                build_s = time.perf_counter()-bridge_started
                restore_random_state(training_rng)
                event = dict(step=step, before=previous_count, after=len(initial.particles.xyz0),
                    stage_before=stage_id, stage_after=stage_id+1,
                    volume_before_m3=previous_volume, volume_after_m3=float(initial.particles.volume0.sum()),
                    mass_after_kg=float(initial.particles.mass.sum()),
                    asset=str(initial.path.resolve()), reset='new quadrature and position Adam state; retain visual/velocity state',
                    reason=pending, genesis_build_s=build_s,
                    total_rebuild_s=time.perf_counter()-event_started,
                    new_Q_is_leaf=geometry.positions.is_leaf,
                    new_Q_in_optimizer=any(p is geometry.positions for group in optimizer.param_groups for p in group['params']),
                    old_Q_in_optimizer=any(p is old_positions for group in optimizer.param_groups for p in group['params']),
                    learning_rates=learning_rates_before,
                    transfer=json.loads((out/'particle_stages'/f'{step:06d}'/'reference_transfer.json').read_text()))
                domain_volume = event['transfer']['domain_after_new_chart_projection']['volume_before_m3']
                event['rebuild_input_domain_volume_m3'] = domain_volume
                event['EV_at_rebuild_audit_only'] = abs(domain_volume-previous_volume)/max(domain_volume,previous_volume)
                particle_topology.append(event)
                pending = None
                stage_id += 1
                stage_diagnostic_started = time.perf_counter()
                init_domain = diagnostic_reference_domain(initial, model, geometry, rotation_fn, particle_options,
                                                           snapshot_id=f'stage_{stage_id}_post_projection')
                diagnostics = ReferenceDiagnostics(geometry.reference.detach().cpu().numpy(),
                    initial.particles.persistent_id.cpu().numpy(), initial.particles.volume0.cpu().numpy(),
                    particle_options['spacing'], resampling, init_domain, stage_id, step,
                    len(particle_topology), diagnostics.coverage_distance)
                stage_row = diagnostics.probe(geometry.positions.detach().cpu().numpy(),
                    initial.particles.persistent_id.cpu().numpy(), step, init_domain, force=True)
                stage_row['diagnostic_s'] = time.perf_counter()-stage_diagnostic_started
                log_diagnostic(stage_row)
                del init_domain
                append_event(out/'events.jsonl', dict(kind='executed', stage_id=stage_id,
                             completed_updates=step, **event))
                print(json.dumps(dict(particle_resampling=event)), flush=True)
                # Start a new objective comparison after the material discretization changes.
                best = float('inf')
                save_boundary(step, label=f'event_{step:06d}_after')
            if step == freeze and step < steps:
                new_ids = torch.as_tensor(tree.query(model.get_xyz.detach().cpu().numpy())[1], device='cuda', dtype=torch.long)
                transfer_records.append(dict(completed_updates=step, phase='freeze',
                    **geometry.rebind_visual_centers(model._xyz, model.particle_indices, new_ids, initial)))
                model.particle_indices = new_ids
                model._xyz.requires_grad_(False)
            optimizer.zero_grad(set_to_none=True)
            model.optimizer.zero_grad(set_to_none=True)
            asset = live_asset(initial, model, rotation_fn)
            asset = geometry(asset)
            surface_terms, surface_penalty = None, None
            if surface is not None:
                if surface.needs_rebuild(step, len(model.get_xyz)):
                    surface_started = time.perf_counter()
                    surface_domain = estimate_reference_domain(reference_gaussians(asset, model),
                        particle_options, snapshot_id=f'surface_stage_{stage_id}_update_{step}')
                    surface.rebuild(asset.arrays['xyz0'], model.get_opacity, surface_domain,
                                    particle_options['spacing'], step)
                    surface.report['total_rebuild_s'] = time.perf_counter()-surface_started
                    append_event(out/'surface_graph.jsonl', surface.report)
                    del surface_domain
                surface_terms = surface(asset.arrays['xyz0'], model.get_scaling, rotation_fn(model.get_rotation))
                ramp = min(1., (step+1)/surface_options['warmup_updates'])
                surface_penalty = ramp*sum(surface_options['weights'][name]*value
                                          for name, value in surface_terms.items())
            full_evaluation = batch_size >= len(frames) or step % save_every == 0 or step == steps
            active_frames = schedule['frames'][step]
            try:
                states = bridge.forward(v0.expand_as(initial.particles.xyz0), max(active_frames),
                                        initial_positions=asset.particles.xyz0)
                with torch.no_grad():
                    minimum_native_detF = min(float(torch.linalg.det(s.F[0]).min()) for s in states)
                    if not np.isfinite(minimum_native_detF) or minimum_native_detF <= 0:
                        raise FloatingPointError('Nonfinite/nonpositive native detF in training rollout')
                    if any(not torch.isfinite(s.pos).all() or not torch.isfinite(s.vel).all() for s in states):
                        raise FloatingPointError('Nonfinite native position/velocity in training rollout')
            except FloatingPointError as error:
                # Save the release state that produced this rollout before any optimizer update.
                label = f'failed_rollout_{step:06d}'
                save_boundary(step, label=label)
                write_json(out/'failed_rollout.json', dict(completed_updates=step, stage_id=stage_id,
                    active_frames=active_frames, error=str(error), checkpoint=str((out/(label+'.pt')).resolve())))
                raise
            total, screens, render_terms = 0., [], {}
            weighted_terms = {}
            for frame in active_frames:
                camera, target = targets[frame]
                inputs = (asset, states[frame], field, frame, camera, target, renderer, config)
                if config['training'].get('checkpoint_render_loss', False):
                    loss, terms, screen, radii = checkpoint(frame_render_loss, *inputs, use_reentrant=False)
                else:
                    loss, terms, screen, radii = frame_render_loss(*inputs)
                weights = bread_render_weights(config, frame)
                total = total + loss / len(active_frames)
                for key, value in terms.items():
                    count = len(depth_frames) if key in ('depth', 'depth_visible') else len(active_frames)
                    render_terms[key] = render_terms.get(key, 0.) + float(value.detach()) / count
                    weighted_terms[key] = weighted_terms.get(key, 0.) + weights.get(key, 0.) * float(value.detach()) / len(active_frames)
                if step < freeze and options['densify_interval'] > 0:
                    screens.append((screen, radii))
            render_score = float(total.detach())
            position_anchor, position_smoothness = geometry.regularization(
                config['scene']['length_scale'], particle_options['spacing'])
            total = total + particle_options['anchor'] * position_anchor + particle_options['smoothness'] * position_smoothness
            if surface_penalty is not None and any(surface_options['weights'].values()):
                total = total + surface_penalty
            score = float(total.detach())
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite dynamic Gaussian refinement objective')
            if step < steps:
                # Equation (14) combines two gradients with respect to Q0. Retain
                # the shared graph for the direct reference path and the backward
                # pass through the MPM initial positions.
                total.backward(retain_graph=True)
                if v0.grad is None or not torch.isfinite(v0.grad).all():
                    raise RuntimeError('Missing or nonfinite native MPM velocity gradients')
                if geometry.positions.grad is None or not torch.isfinite(geometry.positions.grad).all():
                    raise FloatingPointError('Missing or nonfinite per-particle reference gradients')
                for group in model.optimizer.param_groups:
                    for parameter in group['params']:
                        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                            raise FloatingPointError('Nonfinite canonical Gaussian gradients')
            records.append(dict(step=step, objective=score, gaussians=len(model.get_xyz),
                                 particles=len(initial.particles.xyz0), render_objective=render_score,
                                 render_terms=render_terms,
                                 weighted_render_terms=weighted_terms, active_frames=active_frames,
                                 full_training_evaluation=full_evaluation,
                                 initial_velocity=v0.detach().cpu().tolist()[0]))
            if config['genesis'].get('check_grid_boundary', False):
                records[-1]['minimum_native_grid_boundary_clearance_m'] = bridge.info[
                    'last_rollout_minimum_grid_boundary_clearance_m']
            records[-1]['minimum_native_detF'] = minimum_native_detF
            if step < steps:
                records[-1]['velocity_gradient_norm'] = float(v0.grad.norm())
                records[-1]['visual_center_gradient_norm'] = float(model._xyz.grad.norm()) if model._xyz.grad is not None else None
            records[-1].update(particle_reference=geometry.report(),
                position_anchor=float(position_anchor.detach()), position_smoothness=float(position_smoothness.detach()))
            if step < steps:
                records[-1]['particle_gradient_norm'] = float(geometry.positions.grad.norm())
            if surface_terms is not None:
                records[-1]['reference_surface'] = dict(
                    **{name: float(value.detach()) for name, value in surface_terms.items()},
                    weighted=float(surface_penalty.detach()), ramp=ramp,
                    graph_completed_updates=surface.report['completed_updates'],
                    targets=surface.report['targets'], edges=surface.report['edges'])
            # Evaluate scheduled snapshots on all training frames and save
            # the parameters that produced those measurements.
            eligible = step >= freeze and full_evaluation
            scheduled = ((step > 0 and step % save_every == 0)
                         or (step == 0 and config['training'].get('save_initial', False)))
            if (eligible and score < best) or step == steps or scheduled:
                arrays = {k: v.detach().cpu().clone() for k, v in asset.arrays.items()}
                arrays['cov0'] = torch.from_numpy(covariance_from_gaussian_factors(
                    model._scaling.detach().cpu().numpy(), model._rotation.detach().cpu().numpy()))
                ckpt = dict(format='virtual_bread_v1', method='ours_dual_cov', config=config,
                    scene_path=str(a.scene.resolve()), material_fixed=True, step=step,
                    objective=score, render_objective=render_score,
                    initial_velocity=v0.expand_as(initial.particles.xyz0).detach().cpu().clone(),
                    dual_mode='mpm_cov', hexplane_state_dict={k:v.detach().cpu().clone() for k,v in field.state_dict().items()})
                ckpt['particle_reference'] = geometry.report()
                ckpt['particle_stage_asset'] = str(initial.path.resolve())
                labels = (['best'] if eligible and score < best else []) + (['final'] if step == steps else [])
                if scheduled and step != steps:
                    labels.append(f'step_{step:06d}')
                for label in labels:
                    asset_dir = out / (label + '_asset')
                    asset_dir.mkdir(exist_ok=True)
                    np.savez_compressed(asset_dir / 'asset.npz', **{k:v.numpy() for k,v in arrays.items()})
                    ckpt['asset_path'] = str(asset_dir.resolve())
                    torch.save(ckpt, out / (label + '.pt'))
                if eligible:
                    best = min(best, score)
            if step % config['training']['log_every'] == 0 or step == steps:
                print(json.dumps(records[-1]), flush=True)
                metrics = dict(per_step=records, topology=topology, particle_topology=particle_topology)
                if support_radius is not None:
                    metrics['gaussian_support_projections'] = support_projections
                write_json(out / 'metrics.json', metrics)
            if step == steps:
                break
            if step < freeze and options['densify_interval'] > 0:
                for screen, radii in screens:
                    if screen.grad is None:
                        raise RuntimeError('Missing transported view-space gradient for Gaussian growth')
                    visible = radii > 0
                    model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], radii[visible])
                    if config['training'].get('normalize_screen_gradients', False):
                        screen.grad.mul_(len(active_frames))
                    model.add_densification_stats(screen, visible)
            del total, loss, asset, states, screens, inputs
            optimizer.step()
            model.optimizer.step()
            if support_radius is not None:
                support_projections.append(dict(step=step + 1, phase='optimizer',
                    **project_gaussian_material_support(model._xyz, initial.arrays['cluster_centers'],
                                                        model.particle_indices, support_radius)))
            if (options['densify_interval'] > 0 and step + 1 < freeze
                    and (step + 1) % options['densify_interval'] == 0):
                before = len(model.get_xyz)
                if 'max_gaussians' in options:
                    # Prioritize large image gradients within the Gaussian budget.
                    # Each clone or binary split adds at most one Gaussian overall.
                    budget = max(0, options['max_gaussians'] - before)
                    gradients = (model.xyz_gradient_accum / model.denom).nan_to_num(0)[:, 0]
                    selected = torch.zeros(before, device=gradients.device, dtype=torch.bool)
                    if budget:
                        selected[gradients.topk(min(budget, before)).indices] = True
                    model.xyz_gradient_accum[~selected] = 0
                model.densify_and_prune(options['gradient_threshold'], options['min_opacity'],
                    extent, options['max_screen_size'])
                if not len(model.get_xyz):
                    raise RuntimeError('Dynamic pruning removed every Gaussian')
                # Reassign clusters in reference space and preserve the centers in Eq. (3).
                new_ids = torch.as_tensor(tree.query(model.get_xyz.detach().cpu().numpy())[1], device='cuda', dtype=torch.long)
                transfer_records.append(dict(completed_updates=step+1, phase='densification',
                    **geometry.rebind_visual_centers(model._xyz, model.particle_indices, new_ids, initial)))
                model.particle_indices = new_ids
                if support_radius is not None:
                    support_projections.append(dict(step=step + 1, phase='densification',
                        **project_gaussian_material_support(model._xyz, initial.arrays['cluster_centers'],
                                                            model.particle_indices, support_radius)))
                topology.append(dict(step=step + 1, before=before, after=len(model.get_xyz)))
                if surface is not None:
                    surface.invalidate()
            completed = step + 1
            if (completed % diagnostics.options['en_every'] == 0
                    or completed % diagnostics.options['domain_every'] == 0 or completed == steps):
                probe_started = time.perf_counter()
                domain = None
                if completed % diagnostics.options['domain_every'] == 0 or completed == steps:
                    domain = diagnostic_reference_domain(initial, model, geometry, rotation_fn, particle_options,
                                                          snapshot_id=f'stage_{stage_id}_completed_{completed}')
                row = diagnostics.probe(geometry.positions.detach().cpu().numpy(),
                    initial.particles.persistent_id.cpu().numpy(), completed, domain,
                    force=completed == steps)
                offset = (model._xyz.detach()-initial.arrays['cluster_centers'][model.particle_indices]).norm(dim=-1)
                row.update(gs_offset_rms_m=float(offset.square().mean().sqrt()),
                           gs_offset_p95_m=float(torch.quantile(offset, .95)), gs_offset_max_m=float(offset.max()))
                row['diagnostic_s'] = time.perf_counter()-probe_started
                if row['eligible'] and completed < steps:
                    pending = dict(completed_updates=completed, reasons=row['request_reasons'],
                                   En_measured_at=row['En_measured_at'], EV_measured_at=row['EV_measured_at'],
                                   En=row.get('En'), EV=row.get('EV'))
                log_diagnostic(row)
                del domain
            full_save_every = config['training'].get('full_checkpoint_every', save_every)
            stop = a.stop_after_updates is not None and completed >= a.stop_after_updates
            if completed % full_save_every == 0 or completed == steps or stop or pending is not None:
                save_boundary(completed)
            if stop and completed < steps:
                print(json.dumps(dict(stopped_at_boundary=completed, pending=pending)), flush=True)
                break
    finally:
        if bridge is not None:
            bridge.close()


if __name__ == '__main__':
    main()
