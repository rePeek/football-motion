#!/usr/bin/env python3
"""Import the pinned ProtoMotions native AMP definition without rewriting assets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

COMMIT = '13de0cccd06f53ce5c9cf9ec7d1932c7da73610f'
FILES = {
    'LICENSE.md': 'LICENSE.md',
    'legal/THIRD-PARTY SOFTWARE NOTICES AND ASSET LICENSES - ProtoMotions.txt': 'NOTICE.txt',
    'protomotions/data/assets/mjcf/amp_humanoid.xml': 'amp_humanoid.xml',
    'protomotions/robot_configs/amp.py': 'control.py',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout', required=True)
    p.add_argument('--output', default='model')
    a = p.parse_args()
    commit = subprocess.check_output(['git', '-C', a.checkout, 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise ValueError('Expected pinned commit ' + COMMIT)
    blobs = {name: subprocess.check_output(['git', '-C', a.checkout, 'show', COMMIT + ':' + name]) for name in FILES}
    out = Path(a.output)
    if out.exists():
        raise ValueError('Refusing to overwrite ' + str(out))
    for name, raw in blobs.items():
        target = out / FILES[name]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (out / 'provenance.json').write_text(json.dumps({
        'repository': 'https://github.com/NVlabs/ProtoMotions', 'commit': COMMIT,
        'files': {FILES[name]: hashlib.sha256(raw).hexdigest() for name, raw in blobs.items()},
        'upstream_paths': {local: upstream for upstream, local in FILES.items()},
        'license_note': 'Source is Apache-2.0; bundled third-party notices retained. No independent asset authorization audit completed.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
