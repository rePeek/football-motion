#!/usr/bin/env python3
"""Inspect current native motions. Prints diagnostics; never approves training data.
python tools/check_motion.py PATH.motion [--native-fk] [--fidelity-bound]
python tools/check_motion.py --all
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from protomotions.components.pose_lib import extract_kinematic_info
from ground_motion import foot_box_heights
ROOT=Path(__file__).resolve().parents[1]
XML=ROOT/'third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml'


def inspect(output,kin):
    data=torch.load(output,weights_only=False)
    q=data['dof_pos'];dt=1/float(data['fps'])
    excess=torch.maximum(kin.dof_limits_lower-q,q-kin.dof_limits_upper).clamp_min(0)
    h=foot_box_heights(XML,kin.body_names,data['rigid_body_pos'],data['rigid_body_rot'])
    step=float(torch.rad2deg(q.diff(dim=0).abs().max()))
    flags=[]
    if (excess>1e-5).any():flags.append('joint_limits')
    if step>15:flags.append('large_coordinate_step')
    if data['dof_vel'].abs().max()>50:flags.append('large_coordinate_velocity')
    if h.min() < -1e-4:flags.append('ground_penetration')
    if not all(torch.isfinite(v).all() for v in data.values() if torch.is_tensor(v)):flags.append('nonfinite')
    return {'frames':len(q),'duration_s':(len(q)-1)*dt,'max_hinge_step_deg':step,
            'max_hinge_speed_rad_s':float(data['dof_vel'].abs().max()),
            'joint_limit_samples':int((excess>1e-5).sum()),'max_limit_excess_deg':float(torch.rad2deg(excess.max())),
            'lowest_foot_range_m':[float(h.amin(1).min()),float(h.amin(1).max())],
            'flags':flags,'kinematic_screen_passed':not flags,
            'contact_validated':False,'training_eligible':False}


def fidelity_bound(path,kin):
    from protomotions.utils.rotations import quaternion_to_matrix
    from rotation_limit_bounds import partitioned_rotation_box_bound
    with np.load(path.with_suffix('.npz')) as data:
        matrices=quaternion_to_matrix(torch.tensor(data['local_rotation'],dtype=torch.float64),w_last=True).numpy()
    result={'lower_bound_deg':0.,'scope':'local rotation fidelity, not physical feasibility'}
    for j,b in enumerate(kin.hinge_axes_map):
        bounds=partitioned_rotation_box_bound(matrices[:,b],kin.dof_limits_lower[j*3:j*3+3].numpy(),kin.dof_limits_upper[j*3:j*3+3].numpy())
        frame=int(bounds.argmax());value=float(bounds[frame])
        if value>result['lower_bound_deg']:result.update(lower_bound_deg=value,body=kin.body_names[b],frame=frame)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('motion',nargs='?',type=Path);p.add_argument('--all',action='store_true')
    p.add_argument('--native-fk',action='store_true');p.add_argument('--fidelity-bound',action='store_true')
    args=p.parse_args()
    if bool(args.motion)==args.all:p.error('Choose one motion path or --all')
    paths=sorted((ROOT/'data/interim').rglob('*.motion')) if args.all else [args.motion]
    torch.set_num_threads(1);kin=extract_kinematic_info(str(XML))
    for path in paths:
        report={'motion':str(path),**inspect(path,kin)}
        if args.native_fk:
            from newton_fk_check import verify_newton_fk
            state=SimpleNamespace(**torch.load(path,weights_only=False))
            report['native_fk']=verify_newton_fk(XML,kin,state)
        if args.fidelity_bound:report['fidelity_bound']=fidelity_bound(path,kin)
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
