"""Pair each frame with its camera and select the supervision terms in Eq. (13)."""


def bread_observation(sequence, frame, load_depth=True):
    cid = f'frame_{frame:06d}'
    obs = sequence.observation(cid, frame, load_depth=load_depth)
    # Apply the foreground mask once to match the black rendering background.
    obs['rgb'] = obs['rgb'] * obs['mask']
    return sequence.cameras[cid], obs


def bread_render_weights(config, frame):
    """Normalize depth over the selected frames and image losses over the sequence.

    The paper presets use metric depth only at release. Scaling the depth
    weight compensates for averaging losses across sampled frames.
    """
    weights = dict(config['loss'])
    frames = config['scene']['train_frames']
    depth_frames = config['scene'].get('depth_frames', frames)
    for key in ('depth', 'depth_visible'):
        weights[key] = (weights.get(key, 0.) * (len(frames) / len(depth_frames))
                        if frame in depth_frames else 0.)
    return weights
