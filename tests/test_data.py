"""Data regression tests; no historical experiment fixtures."""

from pathlib import Path
import sys
import json
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
XML=ROOT/'third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml'


import hashlib
import tempfile
import xml.etree.ElementTree as ET
import amp_pipeline as amp
from report_motion_coverage import CATEGORY_DIRS,build,category,family
from review_raw_glb import playlist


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
        m = json.loads((ROOT / 'data/interim/ball_control/0886_ballcontrol_idle_000.json').read_text())
        self.assertEqual(m['framework'], 'protomotions')
        self.assertEqual(m['actuated_dof_count'], 36)
        self.assertFalse(m['hinge_projection'])
        self.assertFalse(m['training_eligible'])

    def test_reference_is_not_a_dependency(self):
        for folder in ('tools', 'tests'):
            for path in (ROOT / folder).glob('*.py'):
                if path == Path(__file__).resolve():
                    continue
                self.assertNotIn('third_party/physicsfc', path.read_text(), str(path))

class LayoutTests(unittest.TestCase):

    def test_raw_motions(self):
        raw = ROOT / 'data/raw'
        self.assertEqual(len(list(raw.glob('*.glb'))), 1452)
        self.assertTrue((raw / 'player.json').is_file())
        self.assertFalse(any((p.is_dir() for p in raw.iterdir())))

    def test_candidate_source(self):
        for candidate in (ROOT / 'data/interim').rglob('*.npz'):
            manifest = json.loads(candidate.with_suffix('.json').read_text())
            source = ROOT / manifest['source']
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), manifest['sha256'])
            self.assertEqual(manifest['current_npz_sha256'], hashlib.sha256(candidate.read_bytes()).hexdigest())
            self.assertFalse(manifest['training_eligible'])
            export = json.loads(candidate.with_suffix('.motion.json').read_text())
            self.assertEqual(export['source'], str(candidate.relative_to(ROOT)))

    def test_category_layout(self):
        base = ROOT / 'data/interim'
        self.assertEqual({p.name for p in base.iterdir()}, set(CATEGORY_DIRS.values()))
        self.assertTrue(all((p.is_dir() for p in base.iterdir())))
        self.assertFalse(any((p.is_dir() for group in base.iterdir() for p in group.iterdir())))
        self.assertTrue((ROOT / 'data/rigs/skeleton.json').is_file())
        self.assertFalse((ROOT / 'derived').exists())
        self.assertFalse((ROOT / 'animations').exists())

    def test_one_current_version_per_source(self):
        folder = ROOT / 'data/interim'
        npzs = list(folder.rglob('*.npz'))
        motions = list(folder.rglob('*.motion'))
        self.assertEqual(len(npzs), 1444)
        self.assertEqual(len(motions), 1444)
        files = [p for p in folder.rglob('*') if p.is_file()]
        self.assertEqual(len(files), 1444 * 4)
        self.assertFalse(any(('repair' in p.name or 'continuous' in p.name for p in files)))
        coverage = json.loads((ROOT / 'docs/motion_coverage.json').read_text())
        for row in coverage['motions']:
            self.assertTrue((ROOT / row['current_motion']).is_file())
            self.assertEqual(Path(row['current_motion']).parent.name, CATEGORY_DIRS[row['category']])
            if row['selected_npz']:
                self.assertEqual(row['selected_npz'], row['current_npz'])

class MotionCoverageTests(unittest.TestCase):

    def test_r1_counts_are_not_training_acceptance(self):
        report = build()
        counts = report['total']
        self.assertEqual(counts['total'], 1444)
        self.assertEqual(counts['kinematic_candidate'], 1038)
        self.assertEqual(counts['old_fidelity_conflict'], 288)
        self.assertEqual(counts['unresolved'], 118)
        self.assertEqual(sum((r['total'] for r in report['by_category'].values())), 1444)
        self.assertEqual(len(report['excluded_sources']), 8)
        self.assertNotIn('Celebration', report['by_category'])
        self.assertNotIn('Special', report['by_category'])
        self.assertEqual(report['by_category']['Sliding']['kinematic_candidate'], 0)
        self.assertEqual(report['by_category']['Movement']['total'], 1016)
        self.assertNotIn('Procedural / Unclassified', report['by_category'])
        self.assertTrue(all((not r['training_eligible'] for r in report['motions'])))

    def test_source_category_uses_original_not_npz_alias(self):
        self.assertEqual(category('raw/1298_home_old_animations_shot_sprint_000.anim.glb'), 'Shot')
        self.assertEqual(category('raw/0000_autogen_v1_b0__mirror.glb'), 'Movement')

    def test_filename_families_handle_truncated_mirror_suffix(self):
        for suffix in ('m', 'mi', 'mir', 'mirr', 'mirro', 'mirror'):
            self.assertEqual(family('1234_home_x_animations_movement_walk.anim_' + suffix + '.glb'), 'movement_walk.anim.glb')
        self.assertEqual(family('0000_autogen_v1__mirror.glb'), family('0001_autogen_v1.glb'))

    def test_raw_problem_playlist_has_only_original_sources(self):
        remaining = playlist(subset='remaining')
        conflicts = playlist(subset='conflicts')
        self.assertEqual(len(remaining), 406)
        self.assertEqual(len(conflicts), 288)
        self.assertTrue(set(conflicts) <= set(remaining))
        self.assertTrue(all((p.suffix == '.glb' and p.parent == ROOT / 'data/raw' for p in remaining)))

if __name__=='__main__':unittest.main()
