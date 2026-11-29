"""Experimental integration smoke recipe, NOT a validated training recipe.
Uses an upstream MotionLib .pt with scalar XYZ hinge interpolation. Reference
contacts are unavailable, so contact-match reward is deliberately disabled.
"""
from examples.experiments.mimic import mlp as upstream

terrain_config = upstream.terrain_config
scene_lib_config = upstream.scene_lib_config
motion_lib_config = upstream.motion_lib_config
agent_config = upstream.agent_config
configure_robot_and_simulator = upstream.configure_robot_and_simulator
apply_inference_overrides = upstream.apply_inference_overrides


def env_config(robot_cfg, args):
    config = upstream.env_config(robot_cfg, args)
    config.reward_components.pop('contact_match_rew', None)
    return config
