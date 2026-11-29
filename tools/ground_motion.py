"""Offline height alignment against the native MJCF foot boxes; not contact IK.
Supported mode assumes at least one foot is grounded in EVERY frame. Never use
it on flight/jump clips. Offset mode preserves the whole vertical trajectory.
"""
import itertools
import xml.etree.ElementTree as ET
import torch
from protomotions.utils.rotations import quaternion_to_matrix


def foot_box_heights(xml, body_names, positions, rotations):
    """Return [frames, 2] minimum foot surface Z, including geom offsets/rotation."""
    root = ET.parse(xml).getroot()
    heights = []
    for name in ('left_foot', 'right_foot'):
        body = root.find(f'.//body[@name="{name}"]')
        if body is None:
            raise ValueError('Missing foot body: ' + name)
        geoms = body.findall('geom')
        if len(geoms) != 1 or geoms[0].get('type') != 'box':
            raise ValueError('Grounding currently requires one explicit box per foot')
        geom = geoms[0]
        if any(k in geom.attrib for k in ('euler', 'axisangle', 'xyaxes', 'zaxis')):
            raise ValueError('Unsupported foot geom orientation; use an explicit quat')
        def vector(key, default):
            return torch.tensor([float(x) for x in geom.get(key, default).split()],
                                dtype=positions.dtype, device=positions.device)
        size = vector('size', '')
        offset = vector('pos', '0 0 0')
        quat = vector('quat', '1 0 0 0')
        if size.numel() != 3 or offset.numel() != 3 or quat.numel() != 4 or (size <= 0).any():
            raise ValueError('Invalid foot box geometry')
        geom_rotation = quaternion_to_matrix(quat[[1, 2, 3, 0]], w_last=True)
        signs = torch.tensor(list(itertools.product((-1, 1), repeat=3)),
                             dtype=positions.dtype, device=positions.device)
        corners = (signs * size) @ geom_rotation.T + offset
        i = body_names.index(name)
        r = quaternion_to_matrix(rotations[:, i], w_last=True)
        world = torch.einsum('tij,kj->tki', r, corners) + positions[:, i, None, :]
        heights.append(world[:, :, 2].amin(dim=1))
    return torch.stack(heights, dim=1)


def align_root(root, heights, mode='none', ground_height=0.0):
    if mode not in ('none', 'offset', 'supported'):
        raise ValueError('Unknown grounding mode: ' + mode)
    if not torch.isfinite(heights).all():
        raise ValueError('Nonfinite foot heights')
    lowest = heights.amin(dim=1)
    if mode == 'none':
        shift = torch.zeros_like(lowest)
    elif mode == 'offset':
        shift = torch.full_like(lowest, ground_height - float(lowest.min()))
    else:
        shift = ground_height - lowest
    corrected = root.clone()
    corrected[:, 2] += shift
    after = heights + shift[:, None]
    report = {
        'mode': mode, 'ground_height_m': ground_height,
        'assumption': 'one_or_more_feet_supported_every_frame' if mode == 'supported' else 'no_contact_phase_inference',
        'lowest_foot_before_range_m': [float(lowest.min()), float(lowest.max())],
        'lowest_foot_after_range_m': [float(after.amin(dim=1).min()), float(after.amin(dim=1).max())],
        'root_z_correction_range_m': [float(shift.min()), float(shift.max())],
        'root_z_correction_per_frame_m': shift.tolist(),
        'xy_and_joint_rotations_unchanged': True,
        'velocities_recomputed': True,
        'no_slip_or_dynamics_validated': False,
    }
    return corrected, report
