"""Native Newton FK oracle for canonical AMP36 reference exports; no simulation."""
import numpy as np
import torch
import newton
import warp as wp
from protomotions.simulator.newton.joint_mapping import builder_joint_mapping
from protomotions.utils.rotations import quaternion_to_matrix


def verify_newton_fk(xml, kin, state, position_tolerance=1e-4, rotation_tolerance_deg=.02):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig()
    builder.add_mjcf(str(xml), ignore_names=['floor','ground'], collapse_fixed_joints=False,
                     floating=True, enable_self_collisions=False)
    groups, indices = builder_joint_mapping(builder, kin.dof_names)
    q_indices = {}
    for j, label in enumerate(builder.joint_label):
        group = groups.get(label.rsplit('/',1)[-1])
        if group is None:
            continue
        for name in ([group] if isinstance(group,str) else group):
            q_indices[name] = builder.joint_q_start[j] + indices[name] - builder.joint_qd_start[j]
    free = [i for i,t in enumerate(builder.joint_type) if t == newton.JointType.FREE]
    if len(free) != 1:
        raise ValueError('FK oracle requires exactly one floating root')
    start = builder.joint_q_start[free[0]]
    model = builder.finalize(device='cpu')
    native = model.state()
    labels = [label.rsplit('/',1)[-1] for label in builder.body_label]
    bodies = [labels.index(name) for name in kin.body_names]
    slots = [q_indices[name] for name in kin.dof_names]
    target_rot = quaternion_to_matrix(state.rigid_body_rot, w_last=True)
    max_position = max_angle = 0.
    for f in range(len(state.dof_pos)):
        coordinates = np.asarray(builder.joint_q, dtype=np.float32).copy()
        coordinates[start:start+3] = state.rigid_body_pos[f,0].cpu().numpy()
        coordinates[start+3:start+7] = state.rigid_body_rot[f,0].cpu().numpy()
        coordinates[slots] = state.dof_pos[f].cpu().numpy()
        newton.eval_fk(model, wp.array(coordinates, dtype=wp.float32, device='cpu'), model.joint_qd, native)
        actual = wp.to_torch(native.body_q)[bodies].clone()
        error = (actual[:,:3] - state.rigid_body_pos[f].cpu()).norm(dim=-1)
        r = quaternion_to_matrix(actual[:,3:], w_last=True)
        delta = r.transpose(-1,-2) @ target_rot[f].cpu()
        sine = .5 * torch.stack([delta[:,2,1]-delta[:,1,2],delta[:,0,2]-delta[:,2,0],delta[:,1,0]-delta[:,0,1]],dim=-1).norm(dim=-1)
        cosine = .5 * (delta.diagonal(dim1=-2,dim2=-1).sum(-1)-1)
        angle = torch.rad2deg(torch.atan2(sine,cosine))
        max_position = max(max_position, float(error.max()))
        max_angle = max(max_angle, float(angle.max()))
    result = {'engine': 'newton', 'frames_checked':len(state.dof_pos),
              'max_body_position_error_m': max_position, 'max_body_rotation_error_deg':max_angle,
              'position_tolerance_m':position_tolerance, 'rotation_tolerance_deg':rotation_tolerance_deg,
              'passed':max_position <= position_tolerance and max_angle <= rotation_tolerance_deg}
    if not result['passed']:
        raise ValueError('Native Newton FK differs from stored reference: ' + str(result))
    return result
