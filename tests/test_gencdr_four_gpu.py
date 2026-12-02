import json
import os
from pathlib import Path
import tempfile
import threading
import time
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cdr_framework.baselines.gencdr.protocol import bind, jobs, key
from cdr_framework.baselines.gencdr.assets import read
from cdr_framework.datasets.gencdr_protocol import sha
from experiments import run_gencdr_baseline as original


def card(i, **changes):
    return dict(index=i, uuid=f'gpu-{i}', name='NVIDIA L20', pids=[],
                memory_free_mib=45000, utilization=0, **changes)


class FourGPUContinuationTests(unittest.TestCase):
    def test_fresh_child_loads_actual_pinned_checkout_and_dependencies(self):
        from experiments import resume_gencdr_four_gpu as four
        with tempfile.TemporaryDirectory() as tmp:
            tool = Path(tmp)/'original'
            env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_CONFIG_')}
            cloned = subprocess.run(['git', 'clone', '--shared', '--quiet', '--no-checkout',
                                     str(four.CODE), str(tool)], capture_output=True, text=True, env=env)
            self.assertEqual(cloned.returncode, 0, cloned.stderr)
            subprocess.run(['git', '-C', str(tool), 'checkout', '--quiet', four.ORIGINAL_COMMIT],
                           check=True, capture_output=True, env=env)
            program = '''
import importlib.util
from pathlib import Path
import sys
spec = importlib.util.spec_from_file_location('resource_adapter', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
old = module.load_original(Path(sys.argv[2]))
import cdr_framework
assert old.ROOT == Path(sys.argv[2])
assert Path(cdr_framework.__file__).is_relative_to(old.ROOT)
assert old.source_identity()['commit'] == module.ORIGINAL_COMMIT
print('PINNED_SOURCE_LOADED')
'''
            result = subprocess.run([sys.executable, '-c', program, str(Path(four.__file__)), str(tool)],
                                    cwd=tmp, check=True, capture_output=True, text=True, env=env)
            self.assertIn('PINNED_SOURCE_LOADED', result.stdout)

    def test_fixed_pool_ignores_other_free_gpus_and_rejects_bad_indices(self):
        from experiments.resume_gencdr_four_gpu import fixed_pool
        cards = [card(i) for i in range(8)]
        self.assertEqual(fixed_pool(cards, [0, 1, 2, 3]), [f'gpu-{i}' for i in range(4)])
        # A busy whitelist member waits later; it must never be replaced by GPU 4.
        cards[0]['pids'] = [123]
        self.assertEqual(fixed_pool(cards, [0, 1, 2, 3])[0], 'gpu-0')
        for invalid in ([0, 0, 1, 2], [0, 1, 2], [0, 1, 2, 8]):
            with self.assertRaises(ValueError):
                fixed_pool(cards, invalid)

    def test_runtime_migration_is_sidecar_only_and_rejects_other_changes(self):
        from experiments.resume_gencdr_four_gpu import bind_runtime
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'job'
            path = run/'runtime.json'
            old = dict(torch='2.6', cuda='12.4', gpu='L20', gpu_uuid='gpu-5', config={'lr': 1})
            bind(path, old)
            frozen = path.read_bytes()
            record = dict(original_runtime=old, original_runtime_sha256=sha(path), gpu_uuid='gpu-1')
            new = dict(old, gpu_uuid='gpu-1')
            receipt = Path(tmp)/'receipt.json'
            bind(receipt, {'four': True})
            bind_runtime(original, path, new, record, receipt)
            self.assertEqual(path.read_bytes(), frozen)
            audit = read(run/'resource_continuations/four-gpu-v1/runtime.json')
            self.assertEqual(audit['runtime'], new)
            self.assertEqual(audit['receipt_sha256'], sha(receipt))
            bind_runtime(original, path, new, record, receipt)
            for bad in (dict(new, gpu_uuid='gpu-4'), dict(new, cuda='12.8'), dict(new, gpu='3090'),
                        dict(new, config={'lr': 2})):
                with self.assertRaises(RuntimeError):
                    bind_runtime(original, path, bad, record, receipt)
            bind(path.parent/'unchanged.json', {})
            path.write_text(json.dumps(dict(old, cuda='changed')))
            with self.assertRaises(RuntimeError):
                bind_runtime(original, path, new, record, receipt)

    def test_new_runtime_binds_normally_and_has_audited_assignment(self):
        from experiments.resume_gencdr_four_gpu import bind_runtime
        with tempfile.TemporaryDirectory() as tmp:
            path, receipt = Path(tmp)/'job/runtime.json', Path(tmp)/'receipt.json'
            bind(receipt, {})
            record = dict(original_runtime=None, original_runtime_sha256=None, gpu_uuid='gpu-0')
            runtime = dict(torch='2.6', cuda='12.4', gpu='L20', gpu_uuid='gpu-0', config={})
            bind_runtime(original, path, runtime, record, receipt)
            bind_runtime(original, path, runtime, record, receipt)
            self.assertEqual(read(path), runtime)

    def test_scheduler_four_cap_fixed_assignments_skip_done_and_drain(self):
        from experiments.resume_gencdr_four_gpu import schedule
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            all_jobs = jobs()
            done = {key(all_jobs[0])}
            seen, active, peak = [], 0, 0
            lock = threading.Lock()
            assignments = {key(j): dict(gpu_uuid=f'gpu-{i % 4}') for i, j in enumerate(all_jobs)}
            receipt = dict(gpus=[f'gpu-{i}' for i in range(4)], jobs=assignments)
            args = SimpleNamespace(poll_seconds=.001)
            def launch(j, c, phase):
                nonlocal active, peak
                self.assertEqual(c['uuid'], assignments[key(j)]['gpu_uuid'])
                with lock:
                    active += 1
                    peak = max(peak, active)
                    seen.append(key(j))
                time.sleep(.02)
                with lock:
                    active -= 1
                    done.add(key(j))
            with patch.object(original, 'query_gpu_inventory', return_value=[card(i) for i in range(8)]), \
                 patch.object(original, 'host_admission'):
                schedule(original, args, out, receipt, 'train', lambda j: key(j) in done, launch)
            self.assertEqual(len(seen), 11)
            self.assertNotIn(key(all_jobs[0]), seen)
            self.assertLessEqual(peak, 4)
            self.assertGreaterEqual(peak, 2)

    def test_request_adaptation_preserves_original_maximum_and_config(self):
        from experiments.resume_gencdr_four_gpu import check_request
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(root=Path(tmp), output_root=Path(tmp)/'home', batch_id='b',
                                   source_batch='sir', max_workers=4, config=None)
            with patch.object(original, 'source_identity', return_value={'source': 'old'}):
                old_args = SimpleNamespace(**vars(args))
                old_args.max_workers = 8
                frozen = original.request(old_args, original.BaselineConfig())
                self.assertEqual(check_request(original, args, frozen), frozen)
                self.assertEqual(args.max_workers, 4)
                frozen['root'] = '/wrong'
                with self.assertRaisesRegex(RuntimeError, 'request'):
                    check_request(original, args, frozen)

    def test_original_pipeline_finishes_existing_batch_without_retraining_completed_job(self):
        from experiments import resume_gencdr_four_gpu as four
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(root=Path(tmp)/'data', output_root=Path(tmp)/'home',
                original_tool=Path(tmp)/'old-code', batch_id='b', source_batch='sir',
                max_workers=4, config=None, gpu_indices=[0, 1, 2, 3], poll_seconds=.001, worker=None)
            out = original.output_folder(args)
            old_args = SimpleNamespace(**vars(args))
            old_args.max_workers = 8
            with patch.object(original, 'source_identity', return_value={'source': 'old'}):
                frozen_request = original.request(old_args, original.BaselineConfig())
            bind(out/'request.json', frozen_request)
            declaration = dict(request=frozen_request, assets={p: {} for p in original.PAIRS},
                               sir_completion={'complete': True}, backbone={'model': 'fixture'})
            bind(out/'declaration.json', declaration)
            def train_record(job):
                run = original.job_folder(out, job)
                run.mkdir(parents=True, exist_ok=True)
                (run/'best.pt').write_bytes(b'committed best checkpoint')
                (run/'tokenizer.pt').write_bytes(b'committed tokenizer')
                bind(run/'manifest.json', dict(complete=True, identity=original.identity(declaration, job),
                    checkpoint_sha256=sha(run/'best.pt'), tokenizer_sha256=sha(run/'tokenizer.pt')))
            first = jobs()[0]
            train_record(first)
            original_bytes = {p: p.read_bytes() for p in (out/'request.json', out/'declaration.json',
                              original.job_folder(out, first)/'manifest.json')}
            calls = []
            def fake_launch(old, a, o, receipt, job, c, phase):
                calls.append((phase, key(job), c['uuid']))
                self.assertIn(c['uuid'], {'gpu-0', 'gpu-1', 'gpu-2', 'gpu-3'})
                if phase == 'train':
                    train_record(job)
                else:
                    freeze = read(out/'validation_freeze.json')
                    self.assertEqual(len(freeze['jobs']), 12)
                    selected = next(x for x in freeze['jobs'] if x['job'] == job)
                    bind(original.job_folder(out, job)/'test.json', dict(complete=True, split='test',
                        freeze=selected, identity=original.identity(declaration, job),
                        metrics={k: .1 for k in ('HR@5', 'HR@10', 'HR@20', 'NDCG@5', 'NDCG@10', 'NDCG@20')}))
            with patch.object(four, 'clean_source', return_value='new-code'), \
                 patch.object(four, 'require_stopped'), patch.object(four, 'launch', side_effect=fake_launch), \
                 patch.object(original, 'query_gpu_inventory', return_value=[card(i) for i in range(8)]), \
                 patch.object(original, 'host_admission'), \
                 patch.object(original, 'source_identity', return_value={'source': 'old'}), \
                 patch.object(original, 'sir_completion', return_value={'complete': True}), \
                 patch.object(original, 'ExistingAssets') as assets, \
                 patch.object(original, 'local_model_seal', return_value={'model': 'fixture'}):
                assets.return_value.seal.return_value = {}
                four.execute(original, args)
                first_calls = list(calls)
                four.execute(original, args)  # Completed batch must be fully idempotent.
            self.assertEqual(calls, first_calls)
            self.assertEqual(sum(ph == 'train' for ph, _, _ in calls), 11)
            self.assertEqual(sum(ph == 'test' for ph, _, _ in calls), 12)
            self.assertTrue((out/'results.json').is_file())
            self.assertEqual(len(list((out/'test_completions').glob('*.json'))), 12)
            for p, frozen_bytes in original_bytes.items():
                self.assertEqual(p.read_bytes(), frozen_bytes)


if __name__ == '__main__':
    unittest.main()
