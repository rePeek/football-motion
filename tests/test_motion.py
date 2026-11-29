"""Motion regression tests; no historical experiment fixtures."""

from pathlib import Path
import sys
import json
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
XML=ROOT/'third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml'


import hashlib
import math
import subprocess
import tempfile
from types import SimpleNamespace
import numpy as np
import torch
from protomotions.components.pose_lib import extract_kinematic_info,extract_qpos_from_transforms,fk_from_transforms_with_velocities
from protomotions.utils.rotations import quaternion_to_matrix
from protomotions.components.motion_lib import MotionLib,MotionLibConfig
import ground_motion as ground
import joint_angles as angles
import check_motion as batch
from ground_motion import foot_box_heights
from joint_angles import choose_xyz_branch,hinge_velocities
from newton_fk_check import verify_newton_fk
from rotation_limit_bounds import rotation_box_lower_bound,partitioned_rotation_box_bound
from repair_coordinate_motion import xyz_matrix
from pack_hinge_library import pack_dataset
SOURCE=ROOT/'data/interim/ball_control/0886_ballcontrol_idle_000.npz'


class GroundingTests(unittest.TestCase):

    def test_supported_keeps_xy(self):
        root = torch.tensor([[1.0, 2.0, 1.0], [2.0, 3.0, 1.1]])
        heights = torch.tensor([[0.07, 0.1], [0.09, 0.2]])
        corrected, report = ground.align_root(root, heights, 'supported')
        self.assertTrue(torch.equal(root[:, :2], corrected[:, :2]))
        self.assertTrue(torch.allclose(corrected[:, 2], torch.tensor([0.93, 1.01])))
        self.assertEqual(report['lowest_foot_after_range_m'], [0.0, 0.0])
        self.assertTrue(torch.equal(root[:, 2], torch.tensor([1.0, 1.1])))

    def test_offset_preserves_flight(self):
        root = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.5], [0.0, 0.0, 1.0]])
        heights = torch.tensor([[0.1, 0.2], [0.6, 0.7], [0.1, 0.2]])
        corrected, _ = ground.align_root(root, heights, 'offset')
        self.assertTrue(torch.allclose(corrected[1] - corrected[0], root[1] - root[0]))
        unchanged, _ = ground.align_root(root, heights, 'none')
        self.assertTrue(torch.equal(unchanged, root))

    def test_real_box_geom_rotation(self):
        positions = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
        rotations = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [2 ** (-0.5), 0.0, 0.0, 2 ** (-0.5)]]])
        heights = ground.foot_box_heights(XML, ['left_foot', 'right_foot'], positions, rotations)
        self.assertTrue(torch.allclose(heights, torch.tensor([[0.95, 0.955]]), atol=1e-06))

    def test_export_recomputes_velocities_without_mutating_source(self):
        digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'supported.motion'
            subprocess.run([sys.executable, str(ROOT / 'tools/export_motion.py'), str(SOURCE), str(output), '--grounding', 'supported'], cwd=ROOT, check=True, capture_output=True)
            data = torch.load(output, weights_only=False)
            report = json.loads(output.with_suffix('.motion.json').read_text())
            kin = extract_kinematic_info(str(XML))
            with np.load(SOURCE, allow_pickle=False) as raw:
                root = torch.tensor(raw['root_translation'], dtype=torch.float32)
                q = torch.tensor(raw['local_rotation'], dtype=torch.float32)
                fps = float(raw['fps'])
            self.assertTrue(torch.equal(data['local_rigid_body_rot'], q))
            self.assertTrue(torch.equal(data['rigid_body_pos'][:, 0, :2], root[:, :2]))
            corrected = root.clone()
            corrected[:, 2] += torch.tensor(report['grounding']['root_z_correction_per_frame_m'])
            expected = fk_from_transforms_with_velocities(kin, corrected, quaternion_to_matrix(q, w_last=True), fps=fps)
            self.assertTrue(torch.equal(data['rigid_body_vel'], expected.rigid_body_vel))
            h = ground.foot_box_heights(XML, kin.body_names, data['rigid_body_pos'], data['rigid_body_rot'])
            self.assertTrue(torch.allclose(h.amin(dim=1), torch.zeros(len(q)), atol=1e-05))
            self.assertGreaterEqual(float(h.min()), -1e-05)
            self.assertFalse(report['contacts_validated'])
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), digest)

def joint_test_matrix(v):
    a, b, c = v
    ca, sa, cb, sb, cc, sc = (torch.cos(a), torch.sin(a), torch.cos(b), torch.sin(b), torch.cos(c), torch.sin(c))
    rx = torch.tensor([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    ry = torch.tensor([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rz = torch.tensor([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return rx @ ry @ rz

class JointRepresentationTests(unittest.TestCase):

    def test_equivalent_knee_branch_not_clamping(self):
        original = torch.tensor([[math.pi, 0.7, math.pi]])
        result = angles.choose_xyz_branch(original, torch.tensor([-0.52, 0, -0.52]), torch.tensor([0.52, 2.8, 0.52]))
        self.assertTrue(torch.allclose(joint_test_matrix(original[0]), joint_test_matrix(result[0]), atol=1e-06))
        self.assertTrue(torch.allclose(result[0], torch.tensor([0, math.pi - 0.7, 0]), atol=1e-06))

    def test_true_violation_is_not_clipped(self):
        original = torch.tensor([[0.0, 0.0, math.radians(80)]])
        result = angles.choose_xyz_branch(original, torch.tensor([-0.52, -0.52, -0.7]), torch.tensor([0.52, 0.52, 0.7]))
        self.assertGreater(float(result[0, 2]), 0.7)
        self.assertTrue(torch.allclose(joint_test_matrix(original[0]), joint_test_matrix(result[0]), atol=1e-06))

    def test_actual_newton_fk_report(self):
        paths = list((ROOT / 'data/interim').rglob('*.motion.json'))
        self.assertEqual(len(paths), 1444)
        for path in paths:
            report = json.loads(path.read_text())
            self.assertEqual(report['dof_representation'], 'xyz_hinges')
            self.assertTrue(report['native_fk']['passed'])
            self.assertLess(report['native_fk']['max_body_position_error_m'], 0.0001)
            self.assertLess(report['native_fk']['max_body_rotation_error_deg'], 0.02)

class NativeExportTests(unittest.TestCase):

    def test_coordinates_and_rates(self):
        for path in (ROOT / 'data/interim').rglob('*.motion'):
            state = torch.load(path, weights_only=False)
            report = json.loads(path.with_suffix('.motion.json').read_text())
            self.assertEqual(report['dof_representation'], 'xyz_hinges')
            self.assertTrue(report['native_fk']['passed'])
            self.assertEqual(report['native_fk']['frames_checked'], len(state['dof_pos']))
            self.assertTrue(torch.equal(state['dof_vel'], hinge_velocities(state['dof_pos'], float(state['fps']))))
            self.assertFalse(report['training_eligible'])
        positions = torch.tensor([[0.0, 1.0], [0.1, 1.2], [0.2, 1.4]])
        self.assertTrue(torch.allclose(hinge_velocities(positions, 10), torch.tensor([[1.0, 2.0]]).expand(3, 2), atol=1e-05))

    def test_native_oracle_rejects_exp_map_mismatch(self):
        data = torch.load(ROOT / 'data/interim/ball_control/0886_ballcontrol_idle_000.motion', weights_only=False)
        kin = extract_kinematic_info(str(XML))
        matrices = quaternion_to_matrix(data['local_rigid_body_rot'], w_last=True)
        data['dof_pos'] = extract_qpos_from_transforms(kin, data['rigid_body_pos'][:, 0], matrices, multi_dof_decomposition_method='exp_map')[:, 7:]
        with self.assertRaisesRegex(ValueError, 'Native Newton FK differs'):
            verify_newton_fk(XML, kin, SimpleNamespace(**data))

class CoordinateRepairTests(unittest.TestCase):

    def test_current_retargeted_versions_preserve_root_and_coordinates(self):
        paths = list((ROOT / 'data/interim').rglob('*.npz'))
        count = 0
        for candidate in paths:
            meta = json.loads(candidate.with_suffix('.json').read_text())
            if meta['processing']['kind'] != 'retargeted':
                continue
            count += 1
            self.assertFalse(meta['training_eligible'])
            self.assertEqual(meta['current_npz_sha256'], hashlib.sha256(candidate.read_bytes()).hexdigest())
            with np.load(candidate, allow_pickle=False) as repaired:
                self.assertEqual(hashlib.sha256(repaired['root_translation'].tobytes()).hexdigest(), meta['root_translation_sha256'])
                state = torch.load(candidate.with_suffix('.motion'), weights_only=False)
                self.assertTrue(torch.equal(state['dof_pos'], torch.tensor(repaired['repair_xyz_hinge_positions'])))
        self.assertEqual(count, 304)

    def test_large_pose_change_stays_flagged(self):
        meta = json.loads((ROOT / 'data/interim/movement/1148_run_decelerate.json').read_text())
        self.assertNotEqual(meta['review_status'], 'kinematic_candidate')
        self.assertFalse(meta['training_eligible'])

    def test_global_path_crosses_principal_branch(self):
        p = torch.tensor([[0.1, 1.55, 0.1], [-torch.pi + 0.1, 1.55, -torch.pi + 0.1]])
        result = choose_xyz_branch(p, torch.tensor([-0.5, 0.0, -0.5]), torch.tensor([0.5, 2.8, 0.5]))
        self.assertLess(float(result.diff(dim=0).abs().max()), 0.1)

class RotationLimitBoundTests(unittest.TestCase):

    def test_feasible_rotations_have_zero_lower_bound(self):
        rng = np.random.default_rng(123)
        low = np.radians([-180, -180, -90])
        high = np.radians([45, 60, 90])
        angles = rng.uniform(low, high, size=(200, 3))
        mats = xyz_matrix(torch.tensor(angles)).numpy()
        bounds = rotation_box_lower_bound(mats, low, high)
        self.assertLess(float(bounds.max()), 1e-05)
        bounds = partitioned_rotation_box_bound(mats, low, high)
        self.assertLess(float(bounds.max()), 1e-05)

    def test_foot_roll_outside_limits_has_real_lower_bound(self):
        mat = xyz_matrix(torch.tensor([[math.radians(60), 0.0, 0.0]], dtype=torch.float64)).numpy()
        bounds = rotation_box_lower_bound(mat, np.radians([-30, -55, -40]), np.radians([30, 55, 40]))
        self.assertAlmostEqual(float(bounds[0]), 30.0, places=6)

    def test_partition_rejects_incompatible_y_branches(self):
        mat = xyz_matrix(torch.tensor([[math.radians(50.1), 0.0, 0.0]], dtype=torch.float64)).numpy()
        low = np.radians([-180, -180, -90])
        high = np.radians([45, 60, 90])
        bound = partitioned_rotation_box_bound(mat, low, high)
        self.assertAlmostEqual(float(bound[0]), 5.1, places=6)

    def test_certified_sources_are_not_reported_as_passing(self):
        count = 0
        for path in (ROOT / 'data/interim').rglob('*.npz'):
            meta = json.loads(path.with_suffix('.json').read_text())
            evidence = meta.get('fidelity_constraint_evidence')
            if evidence:
                count += 1
                self.assertEqual(meta['review_status'], 'old_fidelity_conflict')
                self.assertGreater(evidence['lower_bound_deg'], 5.001)
                self.assertFalse(meta['training_eligible'])
        self.assertEqual(count, 288)

class RuntimePackTests(unittest.TestCase):

    def test_amp_fixed_hands_do_not_trigger_exp_map_shortcut(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'smoke.pt'
            pack_dataset(ROOT / 'configs/training/smoke_motions.yaml', path)
            lib = MotionLib(MotionLibConfig(motion_file=str(path)), device='cpu')
            self.assertEqual(lib.num_motions(), 5)
            ids = torch.arange(5)
            state = lib.get_motion_state(ids, torch.full((5,), 0.005))
            self.assertEqual(state.dof_pos.shape, (5, 36))
            self.assertEqual(state.rigid_body_pos.shape, (5, 15, 3))
            self.assertIsNone(state.local_rigid_body_rot)
            self.assertIsNone(state.rigid_body_contacts)
            expected = (lib.dps[lib.length_starts] + lib.dps[lib.length_starts + 1]) / 2
            self.assertTrue(torch.allclose(state.dof_pos, expected, atol=1e-05))

STEMS = ['1156_walk_forward', '1160_walk_diagonal', '1146_run_forward', '1148_run_decelerate', '1102_turn_45', '1112_turn_90', '1298_kick_sprint', '1314_kick_turn', '1070_jump_idle_header', '1256_jump_run_header']

class SampleReviewTests(unittest.TestCase):

    def test_review_set_preserves_motion(self):
        for stem in STEMS:
            path = next((ROOT / 'data/interim').rglob(stem + '.npz'))
            state = torch.load(path.with_suffix('.motion'), weights_only=False)
            meta = json.loads(path.with_suffix('.motion.json').read_text())
            self.assertEqual(meta['grounding']['mode'], 'offset')
            self.assertFalse(meta['training_eligible'])
            with np.load(path) as source:
                root = torch.tensor(source['root_translation'], dtype=torch.float32)
                self.assertTrue(torch.equal(state['local_rigid_body_rot'], torch.tensor(source['local_rotation'], dtype=torch.float32)))
            world_root = state['rigid_body_pos'][:, 0]
            self.assertTrue(torch.equal(world_root[:, :2], root[:, :2]))
            shift = world_root[:, 2] - root[:, 2]
            self.assertLess(float(shift.max() - shift.min()), 1e-05)
            self.assertTrue(torch.isfinite(state['rigid_body_pos']).all())

    def test_jump_flight_not_flattened(self):
        for stem in ['1070_jump_idle_header', '1256_jump_run_header']:
            path = next((ROOT / 'data/interim').rglob(stem + '.npz'))
            state = torch.load(path.with_suffix('.motion'), weights_only=False)
            with np.load(path) as source:
                names = source['node_names'].tolist()
            h = foot_box_heights(XML, names, state['rigid_body_pos'], state['rigid_body_rot'])
            root = state['rigid_body_pos'][:, 0, 2]
            self.assertGreater(float(root.max() - root.min()), 0.2)
            self.assertGreater(float(h.amin(1).max()), 0.15)
            self.assertGreater(float((h.amin(1) > 0.03).sum()) / float(state['fps']), 0.15)

class MotionScreenTests(unittest.TestCase):

    def test_screen_does_not_approve_training(self):
        kin = extract_kinematic_info(str(batch.XML))
        result = batch.inspect(ROOT / 'data/interim/movement/1102_turn_45.motion', kin)
        self.assertTrue(result['kinematic_screen_passed'])
        self.assertFalse(result['contact_validated'])
        self.assertFalse(result['training_eligible'])

    def test_original_limit_failure_is_flagged(self):
        kin = extract_kinematic_info(str(batch.XML))
        result = batch.inspect(ROOT / 'data/interim/movement/1148_run_decelerate.motion', kin)
        self.assertFalse(result['kinematic_screen_passed'])
        self.assertIn('joint_limits', result['flags'])
        self.assertGreater(result['joint_limit_samples'], 0)
        self.assertFalse(result['training_eligible'])

    def test_full_batch_is_not_published_as_approved(self):
        rows = json.loads((ROOT / 'docs/motion_coverage.json').read_text())['motions']
        self.assertEqual(len(rows), 1444)
        self.assertTrue(all((not r['training_eligible'] for r in rows)))
        self.assertEqual(len(list((ROOT / 'data/training/motions').glob('*.motion'))), 0)

if __name__=='__main__':unittest.main()
