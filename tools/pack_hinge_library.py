#!/usr/bin/env python3
"""Package native XYZ hinge candidates for upstream MotionLib interpolation.
Retain optional local quaternions in candidate .motion/NPZ for audit, but omit
lrs in the runtime .pt: upstream's lrs branch assumes all non-root bodies have
3 DOFs and re-encodes them as exp-map. No upstream patch or fake contacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig


def pack(source, output):
    source, output=Path(source),Path(output)
    report_path=output.with_suffix('.pt.json')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if output.exists():
        meta=json.loads(report_path.read_text())
        if meta['source_sha256']!=digest:raise ValueError('Existing runtime package is stale')
        return
    meta=json.loads(source.with_suffix('.motion.json').read_text())
    if meta.get('dof_representation')!='xyz_hinges' or not meta.get('native_fk',{}).get('passed'):
        raise ValueError('Need XYZ hinge data validated against native Newton FK')
    lib=MotionLib(MotionLibConfig(motion_file=str(source)),device='cpu')
    if lib.dps.shape[-1]!=36 or lib.gts.shape[-2]!=15:raise ValueError('Need AMP36')
    lib.lrs=None
    lib.save_to_file(output)
    loaded=MotionLib(MotionLibConfig(motion_file=str(output)),device='cpu')
    sample=loaded.get_motion_state(torch.zeros(2,dtype=torch.long),torch.tensor([0.,.005]))
    if sample.dof_pos.shape!=(2,36):raise ValueError('Wrong runtime interpolation dimensions')
    report_path.write_text(json.dumps({'source':str(source),'source_sha256':digest,
        'runtime_interpolation':'scalar_xyz_hinges_not_local_quaternion_exp_map',
        'interpolation_smoke_passed':True,'contact_validated':False,'training_eligible':False},indent=2)+'\n')


def pack_dataset(yaml_file, output):
    import yaml
    yaml_file,output=Path(yaml_file),Path(output)
    if output.exists():raise ValueError('Refusing to overwrite runtime package')
    rows=yaml.safe_load(yaml_file.read_text())['motions']
    sources=[(yaml_file.parent/row['file']).resolve() for row in rows]
    for source in sources:
        meta=json.loads(source.with_suffix('.motion.json').read_text())
        if meta.get('dof_representation')!='xyz_hinges' or not meta.get('native_fk',{}).get('passed'):
            raise ValueError('Unverified coordinates in smoke dataset')
    lib=MotionLib(MotionLibConfig(motion_file=str(yaml_file.resolve())),device='cpu')
    if lib.dps.shape[-1]!=36 or lib.gts.shape[-2]!=15:raise ValueError('Need AMP36')
    lib.lrs=None
    lib.save_to_file(output)
    loaded=MotionLib(MotionLibConfig(motion_file=str(output)),device='cpu')
    ids=torch.arange(len(sources))
    sample=loaded.get_motion_state(ids,torch.full((len(sources),),.005))
    assert sample.dof_pos.shape==(len(sources),36) and sample.local_rigid_body_rot is None
    output.with_suffix('.pt.json').write_text(json.dumps({
        'sources':[{ 'file':str(s), 'sha256':hashlib.sha256(s.read_bytes()).hexdigest()} for s in sources],
        'interpolation_smoke_passed':True,'runtime_interpolation':'scalar_xyz_hinges_not_exp_map',
        'training_eligible':False,'contact_validated':False},indent=2)+'\n')



if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('output')
    a=p.parse_args();pack(a.source,a.output)
