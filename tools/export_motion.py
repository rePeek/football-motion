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
)
from protomotions.utils.rotations import quaternion_to_matrix
from protomotions.simulator.base_simulator.simulator_state import RobotState, StateConversion
from ground_motion import foot_box_heights, align_root
from joint_angles import xyz_hinge_positions, hinge_velocities
from newton_fk_check import verify_newton_fk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source')
    p.add_argument('output')
    p.add_argument('--xml', default='third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml')
    p.add_argument('--grounding', choices=['none', 'offset', 'supported'], default='none',
                   help='supported assumes a grounded foot in every frame; NEVER use it on jumps')
    p.add_argument('--ground-height', type=float, default=0.0)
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
        fitted_hinges = torch.tensor(d['repair_xyz_hinge_positions'], dtype=torch.float32) if 'repair_xyz_hinge_positions' in d else None
    if len(q) < 2 or not torch.isfinite(q).all() or not torch.isfinite(root).all():
        raise ValueError('Invalid motion data')
    if not torch.allclose(q.norm(dim=-1), torch.ones(q.shape[:2]), atol=1e-4):
        raise ValueError('Non-unit quaternions')
    mats = quaternion_to_matrix(q, w_last=True)
    raw_state = fk_from_transforms_with_velocities(kin, root, mats, compute_velocities=False)
    before = foot_box_heights(a.xml, kin.body_names, raw_state.rigid_body_pos, raw_state.rigid_body_rot)
    root, grounding = align_root(root, before, a.grounding, a.ground_height)
    state = fk_from_transforms_with_velocities(kin, root, mats, fps=fps, compute_velocities=True)
    state.local_rigid_body_rot = q
    state.dof_pos = xyz_hinge_positions(kin, root, q) if fitted_hinges is None else fitted_hinges
    if state.dof_pos.shape != (len(q), kin.num_dofs) or not torch.isfinite(state.dof_pos).all():
        raise ValueError('Invalid fitted hinge coordinates')
    state.dof_vel = hinge_velocities(state.dof_pos, fps)
    fk_check = verify_newton_fk(a.xml, kin, state)
    violation = (state.dof_pos < kin.dof_limits_lower - 1e-5) | (state.dof_pos > kin.dof_limits_upper + 1e-5)
    after = foot_box_heights(a.xml, kin.body_names, state.rigid_body_pos, state.rigid_body_rot)
    measured = after.amin(dim=1)
    grounding['lowest_foot_after_range_m'] = [float(measured.min()), float(measured.max())]
    if a.grounding == 'supported' and not torch.allclose(
        measured, torch.full_like(measured, a.ground_height), atol=1e-5
    ):
        raise ValueError('Post-FK foot grounding check failed')
    for name, value in state.to_dict().items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError('Nonfinite output: ' + name)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state.to_dict(), out)
    loaded = RobotState.from_dict(torch.load(out, weights_only=False), state_conversion=StateConversion.COMMON)
    for field in ('rigid_body_pos', 'rigid_body_rot', 'rigid_body_vel', 'rigid_body_ang_vel', 'dof_pos', 'dof_vel'):
        if not torch.equal(getattr(state, field), getattr(loaded, field)):
            raise ValueError('Round-trip failed: ' + field)
    max_step = float(torch.rad2deg(torch.diff(state.dof_pos, dim=0).abs().max()))
    max_speed = float(state.dof_vel.abs().max())
    review_flags = []
    if violation.any():
        review_flags.append('joint_limits_exceeded')
    if max_step > 30 or max_speed > 100:
        review_flags.append('hinge_coordinate_continuity_requires_review')
    report_path.write_text(json.dumps({
        'framework': 'protomotions', 'robot_name': 'amp', 'format': 'RobotState.motion',
        'quaternion_order': 'XYZW', 'dof_representation': 'xyz_hinges',
        'dof_velocity_representation': 'time_derivative_of_xyz_hinges',
        'native_fk': fk_check,
        'max_hinge_step_deg': max_step, 'max_hinge_speed_rad_s': max_speed,
        'review_flags': review_flags,
        'frames': len(q), 'fps': fps, 'dofs': 36,
        'joint_limit_violation_samples': int(violation.sum()),
        'grounding': grounding,
        'source_sha256': hashlib.sha256(Path(a.source).read_bytes()).hexdigest(),
        'roundtrip_passed': True, 'contacts_validated': False, 'training_eligible': False,
        'source': a.source, 'xml_sha256': hashlib.sha256(Path(a.xml).read_bytes()).hexdigest()
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
