"""Original GLB -> flat AMP candidate NPZ and same-stem JSON sidecar.
blender -b --python-exit-code 1 --python tools/prepare_motion.py -- SOURCE.glb data/interim/CLIP.npz
"""
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion_glb import motion


def main(source, output):
    output = Path(output)
    if output.suffix != '.npz':
        raise ValueError('Output must be a .npz file, not a clip directory')
    sidecar = output.with_suffix('.json')
    if output.exists() or sidecar.exists():
        raise ValueError('Refusing to overwrite motion or sidecar')
    skpath = Path('data/rigs/skeleton.json')
    sk = json.loads(skpath.read_text())
    if sk['actuated_dof_count'] != 36:
        raise ValueError('Native AMP36 skeleton required')
    data, manifest = motion(Path(source), sk)
    # Fixed hands remain identity; no knee/elbow rotation is discarded.
    data['rig_version'] = np.array(sk['rig_version'])
    data['actuated_dof_count'] = np.array(36)
    data['skeleton_sha256'] = np.array(sk['source']['sha256'])
    manifest.update(framework='protomotions', robot_name='amp', actuated_dof_count=36,
                    skeleton=str(skpath), status='amp36_unvalidated_no_contact_correction',
                    hinge_projection=False, training_eligible=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **data)
    sidecar.write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main(*sys.argv[sys.argv.index('--') + 1:])
