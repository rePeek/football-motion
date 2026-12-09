#!/usr/bin/env python3
"""Launch experimental ASE LLC using parameters from configs/training/llc.yaml.
Command-line flags only override that config. Inputs go to /tmp; logs and run
metadata go to log/<experiment>/; checkpoints stay in the upstream results
directory. No ball/HLC training and no
claim that candidates are physically accepted.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import yaml
from pack_hinge_library import pack_dataset
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_CONFIG=ROOT/'configs/training/llc.yaml'


def load_config(path):
    path=Path(path).resolve()
    if not path.is_file():raise FileNotFoundError(f'Training config not found: {path}')
    data=yaml.safe_load(path.read_text())
    run=data.get('run',{}) if isinstance(data,dict) else {}
    weights=data.get('dataset',{}).get('weights',{}) if isinstance(data,dict) else {}
    required={'num_envs','batch_size','iterations','num_steps','history_steps','checkpoint_every'}
    missing=required-run.keys()
    if missing:raise ValueError(f'{path} is missing run keys: {sorted(missing)}')
    if not weights:raise ValueError(f'{path} has no dataset weights')
    if abs(sum(weights.values())-1)>1e-6:raise ValueError('Dataset weights must sum to 1')
    return path,data,run,weights,data['dataset'].get('movement_procedural_fraction',.30)


def dataset(weights,procedural_fraction,history_steps,num_steps):
    rows=json.loads((ROOT/'docs/motion_coverage.json').read_text())['motions']
    min_frames=history_steps
    groups=collections.defaultdict(list)
    for row in rows:
        if row['status']!='kinematic_candidate' or row['category'] not in weights:continue
        path=ROOT/row['current_motion'];meta=json.loads(path.with_suffix('.motion.json').read_text())
        if (meta['frames']-1)/meta['fps'] < min_frames/30:continue
        bucket=row['category']
        if bucket=='Movement':bucket+=':procedural' if row['procedural_hint'] else ':other'
        groups[bucket].append(row)
    motions=[]
    for bucket,items in groups.items():
        category=bucket.split(':')[0];weight=weights[category]
        if category=='Movement':weight*=procedural_fraction if bucket.endswith(':procedural') else 1-procedural_fraction
        families=collections.defaultdict(list)
        for row in items:families[row['filename_family']].append(row)
        for family in families.values():
            for row in family:motions.append({'file':str((ROOT/row['current_motion']).resolve()),'weight':weight/len(families)/len(family)})
    expected={k for k in weights if k!='Movement'}|{'Movement:procedural','Movement:other'}
    if set(groups)!=expected:raise ValueError(f'Missing data buckets: {sorted(expected-set(groups))}')
    return motions,{k:len(v) for k,v in groups.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG,help='Training parameter file')
    p.add_argument('--num-envs',type=int);p.add_argument('--batch-size',type=int)
    p.add_argument('--iterations',type=int);p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    path,data,run,weights,procedural_fraction=load_config(a.config)
    for field in ('num_envs','batch_size','iterations'):
        override=getattr(a,field)
        if override is not None:run[field]=override
    num_envs,batch_size,iterations=run['num_envs'],run['batch_size'],run['iterations']
    rollout=num_envs*run['num_steps']
    if min(num_envs,batch_size,iterations,run['num_steps'])<1:raise ValueError('Run sizes must be positive')
    if batch_size>rollout or rollout%batch_size:raise ValueError(f'batch_size={batch_size} must divide rollout {rollout}')
    folder=Path(tempfile.mkdtemp(prefix='football-ase-',dir='/tmp'))
    motions,groups=dataset(weights,procedural_fraction,run['history_steps'],run['num_steps'])
    source=folder/'motions.yaml';source.write_text(yaml.safe_dump({'motions':motions},sort_keys=False))
    package=folder/'motions.pt';pack_dataset(source,package)
    experiment='football_ase_llc_'+str(time.time_ns())
    log_folder=ROOT/'log'/experiment
    log_folder.mkdir(parents=True,exist_ok=False)
    record={'experiment':experiment,'phase':'experimental_ASE_LLC','config':str(path.resolve()),
            'run':run,'motions':len(motions),'groups':groups,'dataset_weights':weights,
            'movement_procedural_fraction':procedural_fraction,'training_accepted':False,
            'library':str(package),'log':str(log_folder/'training.log'),
            'checkpoint':str(ROOT/'third_party/ProtoMotions/results'/experiment/'last.ckpt')}
    (log_folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print('TRAINING_START '+json.dumps(record),flush=True)
    if a.prepare_only:return
    env=dict(os.environ,FOOTBALL_TRAINING_CONFIG=str(path.resolve()))
    cmd=[sys.executable,'protomotions/train_agent.py','--robot-name','amp','--simulator','newton',
         '--experiment-path',str(ROOT/'configs/training/ase.py'),'--experiment-name',experiment,
         '--motion-file',str(package),'--num-envs',str(num_envs),'--batch-size',str(batch_size),
         '--ngpu','1','--headless','--training-max-iterations',str(iterations)]
    with (log_folder/'training.log').open('w') as log:
        result=subprocess.run(cmd,cwd=ROOT/'third_party/ProtoMotions',stdout=log,stderr=subprocess.STDOUT,env=env)
    record['exit_code']=result.returncode
    (log_folder/'run.json').write_text(json.dumps(record,indent=2)+'\n')
    print('TRAINING_EXIT '+json.dumps(record),flush=True)
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
