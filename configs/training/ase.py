"""Experimental native AMP36 ASE recipe; not a motion-quality acceptance recipe.
Pin discriminator batch size to a complete PPO minibatch (upstream default is
4096, which cannot describe the 128-sample batches of a small smoke run).
No upstream changes, fake contact labels or motion data modifications.
"""
from examples.experiments.ase import mlp as upstream
from protomotions.envs.mdp_component import MdpComponent

# Most source clips are only ~0.24 s. Use the same four-step (~0.133 s)
# history for simulation and expert observations; do not stretch the clips.
HISTORY_STEPS=4


def short_history(component):
    return MdpComponent(component.compute_func,component.dynamic_vars,
                        {**component.static_params,'history_steps':HISTORY_STEPS},
                        meta=component.meta,required_keys=component.required_keys)

terrain_config=upstream.terrain_config
scene_lib_config=upstream.scene_lib_config
motion_lib_config=upstream.motion_lib_config
apply_inference_overrides=upstream.apply_inference_overrides


def env_config(robot_config,args):
    config=upstream.env_config(robot_config,args)
    key='historical_max_coords_obs'
    config.observation_components[key]=short_history(config.observation_components[key])
    return config


def agent_config(robot_config,env_config,args):
    config=upstream.agent_config(robot_config,env_config,args)
    rollout=args.num_envs*config.num_steps
    if config.batch_size<1 or config.batch_size>rollout or rollout%config.batch_size:
        raise ValueError(f'PPO batch_size={config.batch_size} must divide rollout size '
                         f'{rollout} (num_envs={args.num_envs}, num_steps={config.num_steps})')
    config.amp_parameters.discriminator_batch_size=min(config.amp_parameters.discriminator_batch_size,config.batch_size)
    key='historical_max_coords_obs'
    config.reference_obs_components[key]=short_history(config.reference_obs_components[key])
    config.save_last_checkpoint_every=100
    return config
