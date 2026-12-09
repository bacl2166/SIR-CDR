import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class PhonesSupplementTests(unittest.TestCase):
    def test_inventory_never_resolves_protected_cwd(self):
        from experiments import resume_phones_electronics as runner
        with tempfile.TemporaryDirectory() as tmp:
            process = Path(tmp)/'123'
            process.mkdir()
            (process/'stat').write_text('123 (python) S 0 0')
            (process/'cmdline').write_bytes(b'python\0unrelated.py\0')
            uid = process.stat().st_uid
            with patch.object(sys, 'platform', 'linux'), \
                 patch.object(os, 'getuid', return_value=uid, create=True), \
                 patch.object(Path, 'iterdir', return_value=iter([process])), \
                 patch.object(Path, 'resolve', side_effect=PermissionError('protected cwd')):
                records = runner.owned_processes()
            self.assertEqual(records[0]['pid'], 123)
            self.assertEqual(records[0]['argv'], ['python', 'unrelated.py'])

    def test_unrelated_protected_cwd_is_not_read(self):
        from experiments.resume_phones_electronics import refuse_live_phones
        root = Path('/data/project').resolve()
        process = dict(pid=123, argv=['python', 'unrelated.py', '--root', '../private'])
        # No cwd is present: unrelated processes must be rejected by script name first.
        refuse_live_phones(root, 'paper-reference-v2', processes=[process])

    def test_related_absolute_root_needs_no_cwd_but_still_blocks_duplicate(self):
        from experiments.resume_phones_electronics import refuse_live_phones
        root = Path('/data/project').resolve()
        process = dict(pid=123, argv=['python', 'run_gencdr_shared.py', '--root', str(root),
                                     '--pairs', 'phones_to_electronics', '--batch-id', 'paper-reference-v2'])
        with self.assertRaisesRegex(RuntimeError, 'Phones worker exists'):
            refuse_live_phones(root, 'paper-reference-v2', processes=[process])

    def test_related_relative_root_with_unreadable_cwd_refuses_safely(self):
        from experiments.resume_phones_electronics import refuse_live_phones
        root = Path('/data/project').resolve()
        process = dict(pid=123, cwd_path='/proc/123/cwd', argv=['python', 'run_gencdr_shared.py',
            '--root', '../project', '--pairs', 'phones_to_electronics', '--batch-id', 'paper-reference-v2'])
        with patch.object(Path, 'resolve', side_effect=PermissionError('protected cwd')):
            with self.assertRaisesRegex(RuntimeError, 'relative root'):
                refuse_live_phones(root, 'paper-reference-v2', processes=[process])

    def test_original_a887_import_and_model_configuration_in_fresh_process(self):
        from experiments import resume_phones_electronics as runner
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'original'
            env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_CONFIG_')}
            cloned = subprocess.run(['git', 'clone', '--quiet', '--shared', '--no-checkout', str(runner.CODE), str(root)],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(cloned.returncode, 0, cloned.stderr)
            subprocess.run(['git', '-C', str(root), 'checkout', '--quiet', runner.PIN], env=env, check=True)
            code = '''
import importlib.util, sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('runner', sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=Path(sys.argv[2]);mods=m.load_original(root)
cfg=mods[0].model_config(root,m.PAIR,43,'paper-reference-v2')
assert cfg.seed==43 and cfg.learning_rate==.0001 and cfg.selection_metric=='HR@10'
assert mods[0].ROOT==root and mods[2].ROOT==root
m.refuse_live_phones(root,'paper-reference-v2',processes=[])
print('PINNED_ORIGINAL_OK')
'''
            result = subprocess.run([sys.executable, '-c', code, str(Path(runner.__file__)), str(root)],
                                    env=env, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('PINNED_ORIGINAL_OK', result.stdout)

    def test_complete_wave_uses_only_missing_actions_and_is_idempotent(self):
        from experiments import resume_phones_electronics as runner
        from experiments import run_gencdr_six as real_six
        from cdr_framework import experiment_control as real_ctl
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); control=root/'control'; control.mkdir()
            (control/'smoke').mkdir()
            (control/'smoke/phones_to_electronics.json').write_text(json.dumps(dict(
                passed=True,identity={},report={'peak_cuda_GiB':1})))
            cards=[dict(index=i,uuid=f'GPU-{i}',pids=[],utilization=0,memory_free_mib=45000) for i in range(8)]
            done=set(); calls=[]
            def inspect(*args):
                seed=args[-1]
                return dict(pair=runner.PAIR,seed=seed,actions=[] if seed in done else
                            (['validate'] if seed==42 else ['train','validate']), minimum_free_mib=12288,
                            host_ram_bytes=24*2**30, **({'gpu_uuid':'GPU-4'} if seed==42 else {}))
            def command(commands, r, log, uuid):
                self.assertIn(uuid, ('GPU-4','GPU-5','GPU-6','GPU-7'))
                seed=int(commands[0][commands[0].index('--seed')+1])
                actions=[c[c.index('--action')+1] for c in commands]
                calls.append((seed,actions))
                done.add(seed)
            ctl=SimpleNamespace(control_root=lambda *a: control, read_json=real_ctl.read_json,
                write_json_atomic=real_ctl.write_json_atomic, file_sha=real_ctl.file_sha,
                query_gpu_inventory=lambda:cards)
            def queue(jobs,gpus,n,status,worker):
                return real_six.schedule_jobs(jobs,gpus,n,status,worker,inventory=lambda:cards,
                                              resource_check=lambda:None)
            six=SimpleNamespace(smoke_identity=lambda *a:{}, training_memory_requirement=lambda *a:12288,
                check_host_pressure=lambda:None, run_commands=command,schedule_jobs=queue)
            modules=(None,ctl,six,None)
            args=SimpleNamespace(root=root,batch_id='b',poll_seconds=.001)
            with patch.object(runner,'clean_commit',return_value='fixed'), \
                 patch.object(runner,'refuse_live_phones'),patch.object(runner,'inspect_job',side_effect=inspect), \
                 patch.object(runner,'wave',wraps=runner.wave), \
                 patch.object(real_six,'host_resources',return_value={'memory':{'MemAvailable':200*2**30}}), \
                 patch.object(real_six,'assert_gpu_launchable'), \
                 patch('shutil.disk_usage',return_value=SimpleNamespace(free=128*2**30)):
                runner.run(modules,args)
                runner.run(modules,args)
            self.assertEqual(sorted(calls),[(42,['validate']),(43,['train','validate']),(44,['train','validate'])])

    def test_only_missing_stages_are_planned(self):
        from experiments.resume_phones_electronics import stages
        self.assertEqual(stages(False, False), ['train', 'validate'])
        self.assertEqual(stages(True, False), ['validate'])
        self.assertEqual(stages(True, True), [])
        with self.assertRaises(ValueError):
            stages(False, True)

    def test_pool_excludes_busy_cards_and_preserves_existing_affinity(self):
        from experiments.resume_phones_electronics import wave
        cards = [dict(index=i, uuid=f'g{i}', pids=[], utilization=0, memory_free_mib=45000) for i in range(8)]
        cards[4]['pids'] = [1]
        jobs = [dict(seed=42, gpu_uuid='g4'), dict(seed=43), dict(seed=44)]
        selected = wave(jobs, cards)
        self.assertEqual([j['seed'] for j in selected], [43, 44])
        self.assertEqual([j['gpu_uuid'] for j in selected], ['g5', 'g6'])
        self.assertFalse(any(j['gpu_uuid'] in ('g0', 'g1', 'g2', 'g3') for j in selected))

    def test_complete_training_is_checked_before_skipping_and_test_remains_closed(self):
        from experiments.resume_phones_electronics import inspect_job
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = SimpleNamespace(output_dir=folder)
            control = folder/'control'
            control.mkdir()
            state = dict(identity={'fixed': True}, validation={'HR@10': .1})
            def read(p):
                return json.loads(p.read_text())
            old = SimpleNamespace(
                model_config=lambda *a: cfg, validate_runtime=lambda *a: None,
                verify_ready=lambda *a: None)
            ctl = SimpleNamespace(control_root=lambda *a: control, read_json=read,
                                  collect_validation_binding=lambda *a, **k: None)
            six = SimpleNamespace(read_json=read)
            validator = SimpleNamespace(validate_checkpoint=lambda *a: (state, state['identity']))
            modules = (old, ctl, six, validator)
            self.assertEqual(inspect_job(modules, folder, 'b', 43)['actions'], ['train', 'validate'])
            (folder/'manifest.json').write_text(json.dumps(dict(complete=True, **{'identity': state['identity'],
                                                             'best_validation': state['validation']})))
            self.assertEqual(inspect_job(modules, folder, 'b', 43)['actions'], ['validate'])
            (folder/'test.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'test'):
                inspect_job(modules, folder, 'b', 43)


if __name__ == '__main__':
    unittest.main()
