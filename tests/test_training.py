"""Training regression tests; no historical experiment fixtures."""

from pathlib import Path
import sys
import json
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
XML=ROOT/'third_party/ProtoMotions/protomotions/data/assets/mjcf/amp_humanoid.xml'


import importlib.util
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(ROOT/'third_party/ProtoMotions'))
spec=importlib.util.spec_from_file_location('local_ase_recipe',ROOT/'configs/training/ase.py')
recipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipe)
from protomotions.envs.steps import StepSelection
from train_ase import dataset,WEIGHTS


def history_kernel(history_steps: StepSelection):
    return history_steps

def component():
    return recipe.MdpComponent(history_kernel, {}, {'history_steps': 8})

class ASERecipeTests(unittest.TestCase):

    def config(self, batch):
        return SimpleNamespace(batch_size=batch, num_steps=32, amp_parameters=SimpleNamespace(discriminator_batch_size=4096), reference_obs_components={'historical_max_coords_obs': component()})

    def test_small_discriminator_batches_match_ppo(self):
        for envs, batch in [(4, 128), (8, 128), (8, 256), (64, 512)]:
            config = self.config(batch)
            with patch.object(recipe.upstream, 'agent_config', return_value=config):
                result = recipe.agent_config(None, None, SimpleNamespace(num_envs=envs))
            self.assertEqual(result.amp_parameters.discriminator_batch_size, batch)
            self.assertEqual(config.batch_size, batch)
            self.assertEqual(result.reference_obs_components['historical_max_coords_obs'].static_params['history_steps'], (1, 2, 3, 4))

    def test_large_batch_keeps_upstream_discriminator_cap(self):
        config = self.config(8192)
        with patch.object(recipe.upstream, 'agent_config', return_value=config):
            result = recipe.agent_config(None, None, SimpleNamespace(num_envs=256))
        self.assertEqual(result.amp_parameters.discriminator_batch_size, 4096)

    def test_incomplete_or_oversize_minibatch_fails_early(self):
        for batch in (0, 129, 256):
            with patch.object(recipe.upstream, 'agent_config', return_value=self.config(batch)):
                with self.assertRaisesRegex(ValueError, 'must divide rollout size'):
                    recipe.agent_config(None, None, SimpleNamespace(num_envs=4))

class ASEDatasetTests(unittest.TestCase):

    def test_experimental_sampling_is_balanced_and_screened(self):
        motions, groups = dataset()
        self.assertEqual(len(motions), 1004)
        self.assertEqual(sum(groups.values()), 1004)
        self.assertAlmostEqual(sum((r['weight'] for r in motions)), 1.0)
        totals = {k: 0.0 for k in WEIGHTS}
        proc_weight = 0.0
        for row in motions:
            path = Path(row['file'])
            meta = json.loads(path.with_suffix('.json').read_text())
            export = json.loads(path.with_suffix('.motion.json').read_text())
            self.assertEqual(meta['review_status'], 'kinematic_candidate')
            self.assertFalse(meta['training_eligible'])
            self.assertTrue(export['native_fk']['passed'])
            self.assertGreaterEqual((export['frames'] - 1) / export['fps'], 4 / 30)
            totals[meta['category']] += row['weight']
            if 'autogen_' in Path(meta['source']).name:
                proc_weight += row['weight']
        for category, weight in WEIGHTS.items():
            self.assertAlmostEqual(totals[category], weight)
        self.assertAlmostEqual(proc_weight, 0.55 * 0.3)

if __name__=='__main__':unittest.main()
