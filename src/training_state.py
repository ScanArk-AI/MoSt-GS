"""Save and restore optimization state between MoSt-GS rollouts."""
import random

import numpy as np
import torch


GAUSSIAN_PARAMETERS = ('_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity')
GAUSSIAN_BUFFERS = ('particle_indices', 'dynamic_mask', 'xyz_gradient_accum', 'denom', 'max_radii2D')


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def random_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_random_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def frame_schedule(config):
    """Sample frame batches independently of the simulator and Gaussian refinement."""
    frames = config['scene']['train_frames']
    training = config['training']
    count, steps, save = training.get('batch_frames', len(frames)), training['steps'], training.get('save_every', training['steps'])
    rng = np.random.default_rng(training['seed'])
    sequence = []
    for step in range(steps+1):
        sequence.append(list(frames) if count >= len(frames) or step % save == 0 or step == steps else
                        sorted(rng.choice(frames, size=count, replace=False).tolist()))
    return dict(frames=sequence, generator_state=rng.bit_generator.state, cursor=0,
                policy='private generator; full frames at original save/final evaluation steps')


def gaussian_state(model):
    return dict(parameters={name: cpu_tree(getattr(model, name)) for name in GAUSSIAN_PARAMETERS},
                requires_grad={name: getattr(model, name).requires_grad for name in GAUSSIAN_PARAMETERS},
                buffers={name: cpu_tree(getattr(model, name)) for name in GAUSSIAN_BUFFERS},
                active_sh_degree=model.active_sh_degree,
                velocity_net=cpu_tree(model.velocity_net.state_dict()),
                force_sigma=cpu_tree(model.force_sigma), optimizer=cpu_tree(model.optimizer.state_dict()))


def restore_gaussian_parameters(model, state, device):
    for name, value in state['parameters'].items():
        setattr(model, name, torch.nn.Parameter(value.to(device), requires_grad=state['requires_grad'][name]))
    model.velocity_net.load_state_dict(state['velocity_net'])
    with torch.no_grad():
        model.force_sigma.copy_(state['force_sigma'].to(device))
    model.active_sh_degree = state['active_sh_degree']


def restore_gaussian_optimizer(model, state, device):
    model.optimizer.load_state_dict(state['optimizer'])
    for name, value in state['buffers'].items():
        setattr(model, name, value.to(device))
