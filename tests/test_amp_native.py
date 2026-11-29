import importlib.util
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('amp_native', ROOT / 'tools/amp_pipeline.py')
amp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(amp)


class NativeAMPTests(unittest.TestCase):
    def test_native_asset(self):
        xml = ROOT / 'third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml'
        native = amp.skeleton_from_xml(xml)
        stored = json.loads((ROOT / 'data/rigs/skeleton.json').read_text())
        self.assertEqual(native, stored)
        self.assertEqual(native['actuated_dof_count'], 36)
        self.assertEqual(len(native['actuators']), 36)
        self.assertEqual(native['initial_placement'], [0, 0, 1])
        for body in native['bones']:
            if body['name'].endswith(('lower_arm', 'shin')):
                self.assertEqual(len(body['joints']), 3)
            if body['name'].endswith('hand'):
                self.assertEqual(body['joints'], [])
        root = ET.parse(xml).getroot()
        self.assertEqual(root.find('.//geom[@name="left_foot"]').get('type'), 'box')

    def test_candidate_metadata(self):
        m = json.loads((ROOT / 'data/interim/0886_ballcontrol_idle_000.json').read_text())
        self.assertEqual(m['framework'], 'protomotions')
        self.assertEqual(m['actuated_dof_count'], 36)
        self.assertFalse(m['hinge_projection'])
        self.assertFalse(m['training_eligible'])

    def test_reference_is_not_a_dependency(self):
        # Reference repositories are intentionally not part of the test fixture or runtime.
        for folder in ('tools', 'tests'):
            for path in (ROOT / folder).glob('*.py'):
                if path == Path(__file__).resolve():
                    continue
                self.assertNotIn('third_party/physicsfc', path.read_text(), str(path))


if __name__ == '__main__':
    unittest.main()
