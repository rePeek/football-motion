"""Experimental native AMP36 ASE recipe; not a motion-quality acceptance recipe.
Training parameters come from configs/training/llc.yaml (FOOTBALL_TRAINING_CONFIG
may point elsewhere). The discriminator batch is pinned to a complete PPO
minibatch instead of the upstream 4096 default. No upstream changes, no fake
contact labels and no motion data modifications.
"""
import os
from pathlib import Path
import yaml
from examples.experiments.ase import mlp as upstream
from protomotions.envs.mdp_component import MdpComponent

DEFAULT_CONFIG={'run':{'history_steps':4,'checkpoint_every':100}}


def training_config():
    """Read the run config lazily: inference loads this file with env_config unused."""
    configured=os.environ.get('FOOTBALL_TRAINING_CONFIG')
    if configured:
        path=Path(configured)
    else:
        path=Path(__file__).resolve().parent/'llc.yaml'
    if not path.is_file():
        if configured:raise FileNotFoundError(f'Training config not found: {path}')
        return DEFAULT_CONFIG
    data=yaml.safe_load(path.read_text())
    run=data.get('run') if isinstance(data,dict) else None
    if not isinstance(run,dict):raise ValueError('llc.yaml must contain a run mapping')
    return data


def short_history(component,steps):
    return MdpComponent(component.compute_func,component.dynamic_vars,
                        {**component.static_params,'history_steps':steps},
                        meta=component.meta,required_keys=component.required_keys)


terrain_config=upstream.terrain_config
scene_lib_config=upstream.scene_lib_config
motion_lib_config=upstream.motion_lib_config
apply_inference_overrides=upstream.apply_inference_overrides


def env_config(robot_config,args):
    config=upstream.env_config(robot_config,args)
    steps=training_config()['run']['history_steps']
    if not isinstance(steps,int) or steps<1:raise ValueError('history_steps must be a positive integer')
    key='historical_max_coords_obs'
    config.observation_components[key]=short_history(config.observation_components[key],steps)
    return config


def agent_config(robot_config,env_config,args):
    config=upstream.agent_config(robot_config,env_config,args)
    run=training_config()['run']
    rollout=args.num_envs*config.num_steps
    if config.batch_size<1 or config.batch_size>rollout or rollout%config.batch_size:
        raise ValueError(f'PPO batch_size={config.batch_size} must divide rollout size '
                         f'{rollout} (num_envs={args.num_envs}, num_steps={config.num_steps})')
    config.amp_parameters.discriminator_batch_size=min(config.amp_parameters.discriminator_batch_size,config.batch_size)
    if 'num_steps' in run and run['num_steps']!=config.num_steps:
        raise ValueError(f'llc.yaml num_steps={run["num_steps"]} but recipe uses {config.num_steps}')
    key='historical_max_coords_obs'
    config.reference_obs_components[key]=short_history(config.reference_obs_components[key],run['history_steps'])
    config.save_last_checkpoint_every=run['checkpoint_every']
    return config
