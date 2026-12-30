"""Export the fitted state at an iteration boundary for evaluation without further updates."""
import argparse
from pathlib import Path

import _path
import numpy as np
import torch

from src.data.gaussian_volume import covariance_from_gaussian_factors
from src.representation.mpm_asset import MPMAsset
from src.representation.particle_reference import ParticleReferenceGeometry


def boundary_asset(state, device='cpu'):
    arrays = {k:v.to(device) for k,v in state['stage_asset'].items()}
    params = {k:v.to(device) for k,v in state['gaussian']['parameters'].items()}
    arrays.update(xyz0=params['_xyz'],
        cov0=torch.from_numpy(covariance_from_gaussian_factors(
            params['_scaling'].cpu().numpy(),params['_rotation'].cpu().numpy())).to(device),
        opacity=params['_opacity'].sigmoid(), sh_dc=params['_features_dc'][:,0],
        sh_rest=params['_features_rest'].transpose(1,2).flatten(1),
        color=(.5+.28209479177387814*params['_features_dc'][:,0]).clamp(0,1),
        gaussian_cluster_id=state['gaussian']['buffers']['particle_indices'].to(device))
    base=MPMAsset.from_tensors(arrays,device)
    geometry=ParticleReferenceGeometry(base)
    geometry.load_state_dict({k:v.to(device) for k,v in state['geometry'].items()})
    return base,geometry


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if state['format']!='dynamic_gaussians_boundary_v1':
        raise ValueError('Expected complete iteration-boundary state')
    a.output.mkdir(parents=True,exist_ok=False)
    base,geometry=boundary_asset(state)
    asset=geometry(base)
    arrays={k:v.detach().cpu().numpy() for k,v in asset.arrays.items()}
    arrays['cov0']=covariance_from_gaussian_factors(
        state['gaussian']['parameters']['_scaling'].numpy(),state['gaussian']['parameters']['_rotation'].numpy())
    asset_path=a.output/'asset';asset_path.mkdir()
    np.savez_compressed(asset_path/'asset.npz',**arrays)
    ckpt=dict(format='virtual_bread_v1',method='ours_dual_cov',config=state['config'],
        scene_path=str(a.scene.resolve()),material_fixed=True,step=state['completed_updates'],
        initial_velocity=state['v0'].expand_as(asset.particles.xyz0).clone(),
        dual_mode='mpm_cov',hexplane_state_dict=state['field'],asset_path=str(asset_path.resolve()),
        exported_from_boundary=str(a.checkpoint.resolve()),parameters_updated_by_export=False)
    torch.save(ckpt,a.output/'frozen.pt')
    print(a.output/'frozen.pt')


if __name__=='__main__':
    main()
