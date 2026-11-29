"""blender -b --python-exit-code 1 --python tests/validate_motion.py"""
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_motion import main

reference = Path('data/interim/ball_control/0886_ballcontrol_idle_000.npz')
manifest = json.loads(reference.with_suffix('.json').read_text())
with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / 'clip.npz'
    main(manifest['source'], output)
    assert {p.name for p in Path(directory).iterdir()} == {'clip.npz', 'clip.json'}
    with np.load(output, allow_pickle=False) as actual, np.load(reference, allow_pickle=False) as expected:
        assert set(actual.files) == set(expected.files)
        for key in actual.files:
            assert np.array_equal(actual[key], expected[key]), key
    metadata = json.loads(output.with_suffix('.json').read_text())
    assert metadata['source'] == manifest['source']
    assert not metadata['training_eligible']
    try:
        main(manifest['source'], output)
    except ValueError:
        pass
    else:
        raise AssertionError('Existing output must not be overwritten')
print('PASS: flat NPZ/JSON output, all motion arrays unchanged, overwrite rejected')
