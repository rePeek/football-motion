#!/usr/bin/env python3
"""Launch experimental ASE LLC on balanced, kinematically screened candidates.
All run inputs/logs go to /tmp; checkpoints use the upstream results directory.
No ball/HLC training and no claim that candidates are physically accepted.
"""
import argparse
import collections
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import yaml
from pack_hinge_library import pack_dataset
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS={'Movement':.55,'Ball Control':.15,'Pass':.10,'High Pass':.025,'Shot':.075,'Trap':.10}


def dataset():
    rows=json.loads((ROOT/'docs/motion_coverage.json').read_text())['motions']
    groups=collections.defaultdict(list)
    for row in rows:
        if row['status']!='kinematic_candidate' or row['category'] not in WEIGHTS:continue
        path=ROOT/row['current_motion'];meta=json.loads(path.with_suffix('.motion.json').read_text())
        if (meta['frames']-1)/meta['fps']<4/30:continue
        bucket=row['category']
        if bucket=='Movement':bucket+=':procedural' if row['procedural_hint'] else ':other'
        groups[bucket].append(row)
    motions=[]
    for bucket,items in groups.items():
        category=bucket.split(':')[0];weight=WEIGHTS[category]
        if category=='Movement':weight*=.30 if bucket.endswith(':procedural') else .70
        families=collections.defaultdict(list)
        for row in items:families[row['filename_family']].append(row)
        for family in families.values():
            for row in family:motions.append({'file':str((ROOT/row['current_motion']).resolve()),'weight':weight/len(families)/len(family)})
    if len(groups)!=7:raise ValueError('Missing an expected experimental data bucket')
    return motions,{k:len(v) for k,v in groups.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--num-envs',type=int,default=64);p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--iterations',type=int,default=1000);p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    if min(a.num_envs,a.batch_size,a.iterations)<1 or (a.num_envs*32)%a.batch_size:raise ValueError('Invalid rollout/minibatch sizes')
    folder=Path(tempfile.mkdtemp(prefix='football-ase-',dir='/tmp'))
    motions,groups=dataset();source=folder/'motions.yaml'
    source.write_text(yaml.safe_dump({'motions':motions},sort_keys=False))
    package=folder/'motions.pt';pack_dataset(source,package)
    experiment='football_ase_llc_'+str(time.time_ns())
    record={'experiment':experiment,'phase':'experimental_ASE_LLC','motions':len(motions),'groups':groups,
            'num_envs':a.num_envs,'batch_size':a.batch_size,'iterations':a.iterations,'history_steps':4,
            'category_weights':WEIGHTS,'movement_procedural_fraction':.30,'training_accepted':False,
            'library':str(package),'log':str(folder/'training.log'),
            'checkpoint':str(ROOT/'third_party/ProtoMotions/results'/experiment/'last.ckpt')}
    (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print('TRAINING_START '+json.dumps(record),flush=True)
    if a.prepare_only:return
    cmd=[sys.executable,'protomotions/train_agent.py','--robot-name','amp','--simulator','newton',
         '--experiment-path',str(ROOT/'configs/training/ase.py'),'--experiment-name',experiment,
         '--motion-file',str(package),'--num-envs',str(a.num_envs),'--batch-size',str(a.batch_size),
         '--ngpu','1','--headless','--training-max-iterations',str(a.iterations)]
    with (folder/'training.log').open('w') as log:
        result=subprocess.run(cmd,cwd=ROOT/'third_party/ProtoMotions',stdout=log,stderr=subprocess.STDOUT)
    record['exit_code']=result.returncode
    (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print('TRAINING_EXIT '+json.dumps(record),flush=True)
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
