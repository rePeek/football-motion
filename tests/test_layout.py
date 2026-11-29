import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LayoutTests(unittest.TestCase):
    def test_raw_motions(self):
        raw = ROOT / 'data/raw'
        self.assertEqual(len(list(raw.glob('*.glb'))), 1452)
        self.assertTrue((raw / 'player.json').is_file())
        self.assertFalse(any(p.is_dir() for p in raw.iterdir()))

    def test_candidate_source(self):
        for candidate in (ROOT / 'data/interim').glob('*.npz'):
            sidecar = candidate.with_suffix('.json')
            self.assertTrue(sidecar.is_file(), candidate)
            manifest = json.loads(sidecar.read_text())
            source = ROOT / manifest['source']
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), manifest['sha256'])
            self.assertFalse(manifest['training_eligible'])

    def test_flat_layout(self):
        for folder in ('data/raw', 'data/interim', 'data/training/motions', 'configs/training'):
            self.assertTrue((ROOT / folder).is_dir(), folder)
        self.assertTrue((ROOT / 'data/rigs/skeleton.json').is_file())
        self.assertFalse(any(p.is_dir() for p in (ROOT / 'data/interim').iterdir()))
        self.assertFalse((ROOT / 'derived').exists())
        self.assertFalse((ROOT / 'animations').exists())


if __name__ == '__main__':
    unittest.main()
