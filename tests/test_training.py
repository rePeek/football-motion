from pathlib import Path
import importlib.util
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import json
import unittest
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
sys.path.insert(0,str(ROOT/'third_party/ProtoMotions'))
spec=importlib.util.spec_from_file_location('local_ase_recipe',ROOT/'configs/training/ase.py')
recipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipe)
from protomotions.envs.steps import StepSelection
import train_ase


def history_kernel(history_steps: StepSelection):
    return history_steps


def component():
    return recipe.MdpComponent(history_kernel,{}, {'history_steps':8})


class ASERecipeTests(unittest.TestCase):
    def config(self,batch):
        return SimpleNamespace(batch_size=batch,num_steps=32,
                               amp_parameters=SimpleNamespace(discriminator_batch_size=4096),
                               reference_obs_components={'historical_max_coords_obs':component()})

    def test_small_discriminator_batches_match_ppo(self):
        for envs,batch in [(4,128),(8,128),(8,256),(64,512)]:
            config=self.config(batch)
            with patch.object(recipe.upstream,'agent_config',return_value=config):
                result=recipe.agent_config(None,None,SimpleNamespace(num_envs=envs))
            self.assertEqual(result.amp_parameters.discriminator_batch_size,batch)
            self.assertEqual(config.batch_size,batch)
            self.assertEqual(result.reference_obs_components['historical_max_coords_obs'].static_params['history_steps'],(1,2,3,4))

    def test_large_batch_keeps_upstream_discriminator_cap(self):
        config=self.config(8192)
        with patch.object(recipe.upstream,'agent_config',return_value=config):
            result=recipe.agent_config(None,None,SimpleNamespace(num_envs=256))
        self.assertEqual(result.amp_parameters.discriminator_batch_size,4096)

    def test_incomplete_or_oversize_minibatch_fails_early(self):
        for batch in (0,129,256):
            with patch.object(recipe.upstream,'agent_config',return_value=self.config(batch)):
                with self.assertRaisesRegex(ValueError,'must divide rollout size'):
                    recipe.agent_config(None,None,SimpleNamespace(num_envs=4))

    def test_recipe_reads_shared_config(self):
        run=recipe.training_config()['run']
        self.assertEqual(run['num_steps'],32)
        self.assertGreaterEqual(run['history_steps'],1)
        config=self.config(4096)
        config.reference_obs_components={'historical_max_coords_obs':component()}
        with patch.object(recipe.upstream,'agent_config',return_value=config):
            result=recipe.agent_config(None,None,SimpleNamespace(num_envs=1024))
        self.assertEqual(result.save_last_checkpoint_every,run['checkpoint_every'])

    def test_mismatched_num_steps_is_refused(self):
        config=self.config(4096)
        config.num_steps=16
        with patch.object(recipe.upstream,'agent_config',return_value=config):
            with self.assertRaisesRegex(ValueError,'num_steps'):
                recipe.agent_config(None,None,SimpleNamespace(num_envs=1024))


class ASEDatasetTests(unittest.TestCase):
    def test_config_is_valid_and_single_source(self):
        path,data,run,weights,_=train_ase.load_config(train_ase.DEFAULT_CONFIG)
        self.assertEqual(path,train_ase.DEFAULT_CONFIG)
        self.assertEqual(set(weights),{'Movement','Ball Control','Pass','High Pass','Shot','Trap'})
        self.assertEqual(run['num_steps'],recipe.training_config()['run']['num_steps'])
        self.assertEqual(run['history_steps'],recipe.training_config()['run']['history_steps'])

    def test_invalid_configs_are_refused(self):
        import tempfile
        for mutate in (lambda d:d['dataset'].update(weights={'Movement':.9}),
                       lambda d:d['run'].pop('batch_size')):
            with tempfile.TemporaryDirectory() as folder:
                data=yaml.safe_load(train_ase.DEFAULT_CONFIG.read_text());mutate(data)
                path=Path(folder)/'bad.yaml';path.write_text(yaml.safe_dump(data))
                with self.assertRaises(ValueError):train_ase.load_config(path)

    def test_experimental_sampling_is_balanced_and_screened(self):
        _,_,run,weights,fraction=train_ase.load_config(train_ase.DEFAULT_CONFIG)
        motions,groups=train_ase.dataset(weights,fraction,run['history_steps'],run['num_steps'])
        self.assertEqual(len(motions),sum(groups.values()))
        self.assertAlmostEqual(sum(r['weight'] for r in motions),1.)
        totals={k:0. for k in weights};proc_weight=0.
        for row in motions:
            path=Path(row['file'])
            meta=json.loads(path.with_suffix('.json').read_text())
            export=json.loads(path.with_suffix('.motion.json').read_text())
            self.assertEqual(meta['review_status'],'kinematic_candidate')
            self.assertFalse(meta['training_eligible'])
            self.assertTrue(export['native_fk']['passed'])
            self.assertGreaterEqual((export['frames']-1)/export['fps'],run['history_steps']/30)
            totals[meta['category']]+=row['weight']
            if 'autogen_' in Path(meta['source']).name:proc_weight+=row['weight']
        for category,weight in weights.items():self.assertAlmostEqual(totals[category],weight)
        self.assertAlmostEqual(proc_weight,weights['Movement']*fraction)


class ASELoggingTests(unittest.TestCase):
    def test_logs_and_metadata_use_project_log_directory(self):
        import tempfile
        for exit_code in (0,1):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                inputs=root/'inputs';inputs.mkdir()
                with patch.object(train_ase,'ROOT',root), \
                     patch.object(train_ase.tempfile,'mkdtemp',return_value=str(inputs)), \
                     patch.object(train_ase,'dataset',return_value=([],{})), \
                     patch.object(train_ase,'pack_dataset'), \
                     patch.object(train_ase.time,'time_ns',return_value=123), \
                     patch.object(train_ase.subprocess,'run',return_value=SimpleNamespace(returncode=exit_code)) as launch, \
                     patch.object(sys,'argv',['train_ase.py','--iterations','2']), \
                     patch('builtins.print'):
                    with self.assertRaises(SystemExit) as result:
                        train_ase.main()
                self.assertEqual(result.exception.code,exit_code)
                log_folder=root/'log'/'football_ase_llc_123'
                record=json.loads((log_folder/'run.json').read_text())
                self.assertEqual(record['log'],str(log_folder/'training.log'))
                self.assertEqual(record['exit_code'],exit_code)
                self.assertTrue((log_folder/'training.log').is_file())
                self.assertEqual(Path(launch.call_args.kwargs['stdout'].name),log_folder/'training.log')
                self.assertEqual(record['library'],str(inputs/'motions.pt'))
                self.assertFalse((inputs/'run.json').exists())



if __name__=='__main__':unittest.main()
