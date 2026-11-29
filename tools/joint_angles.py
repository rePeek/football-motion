"""Equivalent XYZ hinge coordinates; branch selection changes no joint rotation.
This is not joint-limit clamping or constrained retargeting. If no equivalent
branch fits the limits, the original physical pose still violates those limits.
"""
import itertools
import math
import torch
import numpy as np


def choose_xyz_branch(principal, lower, upper):
    shifts = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)),
                          device=principal.device, dtype=principal.dtype) * (2 * math.pi)
    alternative = torch.stack((principal[:, 0] + math.pi,
                               math.pi - principal[:, 1], principal[:, 2] + math.pi), dim=-1)
    branches = torch.stack((principal, alternative), dim=1)
    choices = (branches[:, :, None, :] + shifts[None, None, :, :]).reshape(len(principal), -1, 3)
    # Whole-clip shortest path: a local preference for smaller limit excess
    # must not trigger repeated 180-degree branch switches.
    values = choices.detach().cpu().numpy()
    low, high = lower.cpu().numpy(), upper.cpu().numpy()
    excess = np.maximum(np.maximum(low-values, values-high), 0)
    unary = (excess**2).sum(-1) + .001*(values**2).sum(-1)
    cost = unary[0].copy()
    predecessors = []
    for f in range(1, len(values)):
        transition = 25*((values[f-1,:,None,:]-values[f,None,:,:])**2).sum(-1)
        total = cost[:,None] + transition
        previous = total.argmin(axis=0)
        cost = unary[f] + total[previous, np.arange(len(previous))]
        predecessors.append(previous)
    path = [int(cost.argmin())]
    for previous in reversed(predecessors):
        path.append(int(previous[path[-1]]))
    path.reverse()
    return choices[torch.arange(len(choices), device=principal.device),
                   torch.tensor(path, device=principal.device)]


def xyz_hinge_positions(kin, root, local_quaternions):
    from protomotions.components.pose_lib import extract_qpos_from_transforms
    from protomotions.utils.rotations import quaternion_to_matrix
    # Avoid float32 asin rounding near +/-90 degrees before selecting branches.
    q = local_quaternions.double()
    q = q / q.norm(dim=-1, keepdim=True)
    matrices = quaternion_to_matrix(q, w_last=True)
    result = extract_qpos_from_transforms(
        kin, root.double(), matrices, multi_dof_decomposition_method='euler_xyz')[:, 7:]
    offset = 0
    for axes in kin.hinge_axes_map.values():
        if axes.shape != (3, 3) or not torch.allclose(axes, torch.eye(3, device=axes.device, dtype=axes.dtype)):
            raise ValueError('Expected canonical XYZ hinge triplets')
        result[:, offset:offset+3] = choose_xyz_branch(
            result[:, offset:offset+3], kin.dof_limits_lower[offset:offset+3].double(),
            kin.dof_limits_upper[offset:offset+3].double())
        offset += 3
    if offset != kin.num_dofs:
        raise ValueError('DOF count mismatch')
    return result.to(local_quaternions.dtype)


def hinge_velocities(positions, fps):
    if len(positions) < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Need at least two frames and a positive finite fps')
    # Derivatives of hinge coordinates, NOT local angular velocity components.
    return torch.gradient(positions, spacing=(1.0 / fps,), dim=(0,), edge_order=1)[0]
