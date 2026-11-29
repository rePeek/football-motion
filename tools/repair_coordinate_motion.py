#!/usr/bin/env python3
"""Experimental bounded whole-clip XYZ fit; outputs NEW NPZ, never edits the source.
uv run --locked python tools/repair_coordinate_motion.py SOURCE.npz REPAIRED.npz
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from protomotions.components.pose_lib import extract_kinematic_info
from protomotions.utils.rotations import quaternion_to_matrix, matrix_to_quaternion
from joint_angles import xyz_hinge_positions, hinge_velocities

XML = Path('third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml')


def xyz_matrix(v):
    a,b,c = v.unbind(-1)
    ca,sa,cb,sb,cc,sc = a.cos(),a.sin(),b.cos(),b.sin(),c.cos(),c.sin()
    return torch.stack((cb*cc,-cb*sc,sb,sa*sb*cc+ca*sc,-sa*sb*sc+ca*cc,-sa*cb,
                        -ca*sb*cc+sa*sc,ca*sb*sc+sa*cc,ca*cb),-1).reshape(*v.shape[:-1],3,3)


def geometry(kin, angles, root, root_rotation):
    rotations = xyz_matrix(angles.reshape(len(angles),-1,3))
    local, world, positions = [], [], []
    ids = {body:i for i,body in enumerate(kin.hinge_axes_map)}
    eye = torch.eye(3,device=angles.device,dtype=angles.dtype).expand(len(angles),3,3)
    for body,parent in enumerate(kin.parent_indices):
        r = root_rotation if parent < 0 else rotations[:,ids[body]] if body in ids else eye
        local.append(r)
        world.append(r if parent < 0 else world[parent] @ r)
        positions.append(root if parent < 0 else positions[parent]+(world[parent] @ kin.local_pos[body,:,None]).squeeze(-1))
    return torch.stack(local,1), torch.stack(world,1), torch.stack(positions,1)


def rotation_error(a,b):
    d=a.transpose(-1,-2)@b
    sine=.5*torch.stack((d[...,2,1]-d[...,1,2],d[...,0,2]-d[...,2,0],d[...,1,0]-d[...,0,1]),-1).norm(dim=-1)
    cosine=.5*(d.diagonal(dim1=-2,dim2=-1).sum(-1)-1)
    return torch.rad2deg(torch.atan2(sine,cosine))


def fit(source, output, steps=1800):
    output=Path(output)
    if output.suffix!='.npz' or output.exists() or output.with_suffix('.json').exists():
        raise ValueError('Use a new NPZ and sidecar path')
    kin=extract_kinematic_info(str(XML))
    if not torch.allclose(kin.local_rot_ref_mat,torch.eye(3).expand(15,3,3)):
        raise ValueError('Reference rotations unsupported')
    with np.load(source,allow_pickle=False) as raw:
        arrays={k:raw[k] for k in raw.files}
    q=torch.tensor(arrays['local_rotation'],dtype=torch.float32)
    root=torch.tensor(arrays['root_translation'],dtype=torch.float32)
    if steps < 1 or len(q) < 3 or not torch.isfinite(q).all() or not torch.isfinite(root).all():
        raise ValueError('Need positive steps and at least three finite frames')
    if arrays['node_names'].tolist() != kin.body_names or str(arrays['skeleton_sha256']) != hashlib.sha256(XML.read_bytes()).hexdigest():
        raise ValueError('Candidate skeleton does not match native AMP')
    target=quaternion_to_matrix(q,w_last=True)
    start=xyz_hinge_positions(kin,root,q)
    low,high=kin.dof_limits_lower,kin.dof_limits_upper
    value=torch.nn.Parameter(start.clamp(low,high))
    # Functional FK avoids autograd through mutable/in-place world transforms.
    target_world=[];target_pos=[]
    for i,parent in enumerate(kin.parent_indices):
        target_world.append(target[:,i] if parent<0 else target_world[parent]@target[:,i])
        target_pos.append(root if parent<0 else target_pos[parent]+(target_world[parent]@kin.local_pos[i,:,None]).squeeze(-1))
    target_world=torch.stack(target_world,1); target_pos=torch.stack(target_pos,1)
    feet=[kin.body_names.index(s+'_foot') for s in ('left','right')]
    optimizer=torch.optim.Adam([value],lr=.015)
    best=None;best_loss=float('inf')
    for step in range(steps):
        optimizer.zero_grad()
        local,world,pos=geometry(kin,value,root,target[:,0])
        velocity=value.diff(dim=0)
        loss=(1000*(local-target).square().sum((-1,-2)).mean()
              +100*(world-target_world).square().sum((-1,-2)).mean()
              +50000*(pos[:,feet]-target_pos[:,feet]).square().sum(-1).mean()
              +20*velocity.square().mean()+100*value.diff(n=2,dim=0).square().mean()
              +2000*(velocity.abs()-.1745329252).clamp_min(0).square().mean())
        if float(loss.detach())<best_loss:
            best_loss=float(loss.detach());best=value.detach().clone()
        loss.backward();optimizer.step()
        # Projected optimizer enforces hard bounds while solving pose/contact objectives.
        # This is NOT final component clipping without re-solving the reference poses.
        with torch.no_grad(): value.clamp_(low,high)
    with torch.no_grad():
        local,world,pos=geometry(kin,best,root,target[:,0])
        new_q=matrix_to_quaternion(local,w_last=True)
        for f in range(1,len(new_q)):
            new_q[f][(new_q[f]*new_q[f-1]).sum(-1)<0]*=-1
        error=rotation_error(target,local)
        foot_error=(pos[:,feet]-target_pos[:,feet]).norm(dim=-1)
    arrays['local_rotation']=new_q.numpy()
    arrays['repair_xyz_hinge_positions']=best.numpy()
    arrays['repair_method']=np.array('bounded_projected_adam_pose_and_foot_fit')
    arrays['training_eligible']=np.array(False)
    # Not automatically accepted merely because limits are satisfied.
    report={'source':str(source),'sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'source_motion_unchanged':True,'root_xyz_unchanged':True,'frames':len(q),'steps':steps,
            'max_hinge_step_before_deg':float(torch.rad2deg(start.diff(dim=0).abs().max())),
            'max_hinge_step_after_deg':float(torch.rad2deg(best.diff(dim=0).abs().max())),
            'max_hinge_speed_after_rad_s':float(hinge_velocities(best,float(arrays['fps'])).abs().max()),
            'max_local_pose_change_deg':float(error.max()),'mean_local_pose_change_deg':float(error.mean()),
            'max_foot_origin_change_m':float(foot_error.max()),'joint_limit_samples':int(((best<low-1e-5)|(best>high+1e-5)).sum()),
            'objective':best_loss,'training_eligible':False,'contact_ik_or_dynamics_validated':False}
    np.savez(output,**arrays)
    output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('output');p.add_argument('--steps',type=int,default=1800)
    a=p.parse_args()
    torch.set_num_threads(1)
    fit(a.source,a.output,a.steps)
