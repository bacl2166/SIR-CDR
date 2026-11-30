from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


class OutputStorageTests(unittest.TestCase):
    def test_output_parent_changes_only_new_artifact_location(self):
        from experiments import run_gencdr_baseline as run
        with tempfile.TemporaryDirectory() as tmp:
            data, storage = Path(tmp)/'data-root', Path(tmp)/'home-output'
            self.assertEqual(run.folder(data, 'b'), data/'artifacts/gencdr_baseline/b')
            self.assertEqual(run.folder(data, 'b', storage), storage.resolve()/'b')
            args = SimpleNamespace(root=data, source_batch='sir', batch_id='b', output_root=storage, max_workers=8)
            with patch.object(run, 'source_identity', return_value={}):
                request = run.request(args, run.BaselineConfig())
            self.assertEqual(request['root'], str(data))
            self.assertEqual(request['output_dir'], str(storage.resolve()/'b'))
            with self.assertRaisesRegex(ValueError, 'input'):
                run.folder(data, 'b', data/'data/processed')
            with self.assertRaisesRegex(ValueError, 'input'):
                run.folder(data, 'data', data)


class IdleRetirementTests(unittest.TestCase):
    def test_refuses_any_job_artifacts_or_live_workers(self):
        from experiments.retire_idle_gencdr import require_idle
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            require_idle(folder, [])
            with self.assertRaisesRegex(RuntimeError, 'workers'):
                require_idle(folder, [dict(pid=1)])
            for relative in ('jobs/food_to_kitchen/seed42/runtime.json',
                             'status/train/food_to_kitchen_seed42.json',
                             'logs/food_to_kitchen_seed42_train.log'):
                path = folder/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{}')
                with self.assertRaisesRegex(RuntimeError, 'artifacts'):
                    require_idle(folder, [])
                path.unlink()

    def test_worker_command_propagates_output_parent(self):
        from experiments import run_gencdr_baseline as run
        with tempfile.TemporaryDirectory() as tmp:
            root, storage = Path(tmp)/'inputs', Path(tmp)/'outputs'
            args = SimpleNamespace(root=root, output_root=storage, batch_id='b', source_batch='sir')
            card = dict(uuid='gpu', index=0, pids=[], utilization=0, memory_free_mib=45000)
            with patch.object(run, 'query_gpu_inventory', return_value=[card]), \
                    patch.object(run.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as child:
                run.launch(args, run.folder(root, 'b', storage), dict(pair='food_to_kitchen', seed=42), card, 'train')
            command = child.call_args.args[0]
            self.assertEqual(command[command.index('--output-root')+1], str(storage.resolve()))
            self.assertEqual(command[command.index('--root')+1], str(root))

    def test_queue_checks_output_filesystem_instead_of_input_disk(self):
        from experiments import run_gencdr_baseline as run
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp)/'input-disk', Path(tmp)/'output-disk/b'
            out.mkdir(parents=True)
            args = SimpleNamespace(root=root, max_workers=1, poll_seconds=.001)
            card = dict(uuid='gpu', index=0, pids=[], utilization=0, memory_free_mib=45000)
            done = set()
            one = dict(pair='food_to_kitchen', seed=42)
            with patch.object(run, 'jobs', return_value=[one]), \
                 patch.object(run, 'host_admission') as admission, \
                 patch.object(run, 'query_gpu_inventory', return_value=[card]), \
                 patch.object(run, 'launch', side_effect=lambda *a: done.add('done')):
                run.queue(args, out, {}, 'train', lambda j: 'done' in done)
            self.assertEqual(admission.call_args.args[0], out)


if __name__ == '__main__':
    unittest.main()
