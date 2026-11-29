#!/usr/bin/env python3
"""Export AMP36 candidates to pinned ProtoMotions RobotState .motion format.
Run in the pinned ProtoMotions environment (torch, numpy, dm_control, mujoco).
This is candidate export, NOT training acceptance. No fabricated contact labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from protomotions.components.pose_lib import (
    extract_kinematic_info, fk_from_transforms_with_velocities,
    extract_qpos_from_transforms, compute_angular_velocity,
)
from protomotions.utils.rotations import quaternion_to_matrix
from protomotions.simulator.base_simulator.simulator_state import RobotState, StateConversion


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('output')
    p.add_argument('--xml', default='third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml')
    a = p.parse_args()
    out = Path(a.output)
    report_path = out.with_suffix('.motion.json')
    if out.suffix != '.motion' or out.exists() or report_path.exists():
        raise ValueError('Use a new .motion output path and report path')
    kin = extract_kinematic_info(a.xml)
    with np.load(a.source, allow_pickle=False) as d:
        if int(d['actuated_dof_count']) != 36 or 'projection' in d:
            raise ValueError('Fresh native AMP36 candidate required; projected or mismatched rigs are unsupported')
        if str(d['skeleton_sha256']) != hashlib.sha256(Path(a.xml).read_bytes()).hexdigest():
            raise ValueError('Candidate/source XML mismatch')
        if d['node_names'].tolist() != kin.body_names or kin.num_dofs != 36:
            raise ValueError('Skeleton or DOF order mismatch')
        q = torch.tensor(d['local_rotation'], dtype=torch.float32)
        root = torch.tensor(d['root_translation'], dtype=torch.float32)
        fps = float(d['fps'])
    if len(q) < 2 or not torch.isfinite(q).all() or not torch.isfinite(root).all():
        raise ValueError('Invalid motion data')
    if not torch.allclose(q.norm(dim=-1), torch.ones(q.shape[:2]), atol=1e-4):
        raise ValueError('Non-unit quaternions')
    mats = quaternion_to_matrix(q, w_last=True)
    state = fk_from_transforms_with_velocities(kin, root, mats, fps=fps, compute_velocities=True)
    state.local_rigid_body_rot = q
    state.dof_pos = extract_qpos_from_transforms(kin, root, mats, multi_dof_decomposition_method='exp_map')[:, 7:]
    body_ids = list(kin.hinge_axes_map)
    for axes in kin.hinge_axes_map.values():
        if not torch.allclose(axes, torch.eye(3), atol=1e-6):
            raise ValueError('Exporter currently requires canonical XYZ triplets')
    state.dof_vel = compute_angular_velocity(mats[:, body_ids], fps=fps).reshape(len(q), 36)
    violation = (state.dof_pos < kin.dof_limits_lower - 1e-5) | (state.dof_pos > kin.dof_limits_upper + 1e-5)
    for name, value in state.to_dict().items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError('Nonfinite output: ' + name)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state.to_dict(), out)
    loaded = RobotState.from_dict(torch.load(out, weights_only=False), state_conversion=StateConversion.COMMON)
    for field in ('rigid_body_pos', 'rigid_body_rot', 'rigid_body_vel', 'rigid_body_ang_vel', 'dof_pos', 'dof_vel'):
        if not torch.equal(getattr(state, field), getattr(loaded, field)):
            raise ValueError('Round-trip failed: ' + field)
    report_path.write_text(json.dumps({
        'framework': 'protomotions', 'robot_name': 'amp', 'format': 'RobotState.motion',
        'quaternion_order': 'XYZW', 'dof_representation': 'exp_map',
        'frames': len(q), 'fps': fps, 'dofs': 36,
        'joint_limit_violation_samples': int(violation.sum()),
        'roundtrip_passed': True, 'contacts_validated': False, 'training_eligible': False,
        'source': a.source, 'xml_sha256': hashlib.sha256(Path(a.xml).read_bytes()).hexdigest()
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
