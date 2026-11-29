import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('amp', ROOT / 'tools/amp_pipeline.py')
amp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(amp)
XML = ROOT / 'third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml'


class PipelineTests(unittest.TestCase):
    def test_coordinate_roundtrip(self):
        self.assertEqual(amp.sim_to_amp([0, -1, 0]), [1, 0, 0])
        self.assertEqual(amp.amp_to_sim(amp.sim_to_amp([2, 3, 4])), [2, 3, 4])
        self.assertEqual(amp.gltf_to_amp([0, 1, 0]), [0, 0, 1])

    def test_generate(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'output'
            amp.generate(XML, output)
            data = json.loads((output / 'skeleton.json').read_text())
            self.assertEqual(data['rig_version'], amp.RIG)
            self.assertEqual(len(data['bones']), 15)
            self.assertEqual(data['actuated_dof_count'], 36)
            self.assertEqual(data['initial_placement'], [0, 0, 1])
            self.assertEqual(data['bones'][0]['offset'], [0, 0, 0])
            self.assertIn('initial_placement', (output / 'skeleton.hpp').read_text())
            with self.assertRaises(ValueError):
                amp.generate(XML, output)

    def test_invalid_topology(self):
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / 'bad.xml'
            xml.write_bytes(XML.read_bytes().replace(b'name="head"', b'name="neck_unknown"', 1))
            with self.assertRaises(ValueError):
                amp.skeleton_from_xml(xml)

    def test_invalid_dofs(self):
        import xml.etree.ElementTree as ET
        root = ET.parse(XML).getroot()
        body = root.find('.//body[@name="left_shin"]')
        body.remove(body.find('joint'))
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / 'bad.xml'
            ET.ElementTree(root).write(xml)
            with self.assertRaises(ValueError):
                amp.skeleton_from_xml(xml)


if __name__ == '__main__':
    unittest.main()
