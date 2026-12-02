import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def metrics(n=.1, h=.2):
    return {'NDCG@5': n, 'NDCG@10': n, 'HR@5': h, 'HR@10': h}


class FoodKitchenPolicyTests(unittest.TestCase):
    def test_budget_and_overrides_keep_core_scoring_and_assets_fixed(self):
        from experiments.food_kitchen_hpo_policy import candidates, screen_jobs, confirmation_jobs
        cs = candidates()
        self.assertEqual(len(cs), 8)
        self.assertEqual(cs[0], {'id': 'c00', 'overrides': {}})
        allowed = {'learning_rate', 'retrieval_temperature', 'generation_loss_weight', 'cpf_weight'}
        self.assertTrue(all(set(c['overrides']) <= allowed for c in cs))
        self.assertEqual(len(screen_jobs()), 7)
        self.assertEqual(len(confirmation_jobs(['c01', 'c07'])), 4)
        for bad in (['c00', 'c01'], ['c01', 'c01'], ['c01']):
            with self.assertRaises(ValueError):
                confirmation_jobs(bad)

    def test_selection_preserves_all_four_control_metrics_and_uses_all_seeds(self):
        from experiments.food_kitchen_hpo_policy import choose, choose_final, finalists
        rows = [{'candidate': 'c00', 'metrics': metrics()},
                {'candidate': 'c01', 'metrics': metrics(.11, .21)},
                {'candidate': 'c02', 'metrics': metrics(.3, .19)}]
        self.assertEqual(choose(rows, metrics())['candidate'], 'c01')
        self.assertEqual(finalists(rows), ['c01', 'c02'])
        records = [dict(candidate=c, seed=s, metrics=metrics(n, h))
                   for c, n, h in [('c00', .1, .2), ('c01', .11, .21), ('c02', .3, .19)]
                   for s in (42, 43, 44)]
        selected = choose_final(records, ['c01', 'c02'])
        self.assertEqual(selected['selected'], 'c01')
        with self.assertRaises(ValueError):
            choose_final(records[:-1], ['c01', 'c02'])
        rows[1]['metrics'] = metrics(.09, .21)
        self.assertEqual(choose(rows, metrics())['candidate'], 'c00')

    def test_invalid_metrics_are_not_selected_or_rounded(self):
        from experiments.food_kitchen_hpo_policy import metric_key, choose
        with self.assertRaises(ValueError):
            metric_key(metrics(float('nan')))
        rows = [{'candidate': 'c00', 'metrics': metrics()},
                {'candidate': 'c01', 'metrics': metrics(.1000000001)}]
        self.assertEqual(choose(rows, metrics())['candidate'], 'c01')


class FoodKitchenRunnerTests(unittest.TestCase):
    def test_full_search_budget_freeze_and_test_pipeline_is_idempotent(self):
        from contextlib import nullcontext
        from experiments import tune_food_kitchen as hpo
        from experiments.recover_llm_evaluation import operation_lock
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'study'
            args = SimpleNamespace(max_workers=2, poll_seconds=.001, gpus=[0, 1, 2, 3],
                baseline_root=Path(tmp)/'baseline', baseline_batch='b', source_batch='sir')
            cards = [dict(index=i, uuid=f'g{i}', pids=[], utilization=0, memory_free_mib=45000)
                     for i in range(8)]
            old = SimpleNamespace(recovery=SimpleNamespace(operation_lock=operation_lock),
                assets=SimpleNamespace(pair_registration=nullcontext), policy=SimpleNamespace(installed=nullcontext),
                query_gpu_inventory=lambda: cards)
            order, calls = [], []
            def record(job):
                # Every new c01 improves all metrics; all other candidates regress.
                n = .1 if job['candidate'] == 'c00' else (.12 if job['candidate'] == 'c01' else .09)
                m = metrics(n, .2)
                output = folder/'models'/hpo.job_key(job)
                output.mkdir(parents=True, exist_ok=True)
                checkpoint = output/'best_model.pt'
                checkpoint.write_bytes(b'fixed-checkpoint')
                manifest = output/'manifest.json'
                hpo.write_once(manifest, dict(complete=True, identity={}, best_validation=m))
                value = dict(**job, study_sha256=hpo.digest(folder/'study.json'), metrics=m, identity={},
                    checkpoint=str(checkpoint), checkpoint_sha256=hpo.digest(checkpoint),
                    manifest=str(manifest), manifest_sha256=hpo.digest(manifest))
                hpo.write_once(folder/'jobs'/hpo.job_key(job)/'record.json', value)
            def initialize(*a):
                hpo.write_once(folder/'study.json', {'finite': True})
                for seed in (42, 43, 44):
                    if not hpo.saved_record(folder, dict(candidate='c00', seed=seed)):
                        record(dict(candidate='c00', seed=seed))
            def launch(o, a, f, job, card, phase):
                self.assertIn('baseline_released', order)
                self.assertLess(card['index'], 4)
                calls.append((phase, job['candidate'], job['seed']))
                if phase == 'train':
                    self.assertFalse((folder/'validation_freeze.json').exists())
                    record(job)
                else:
                    freeze = hpo.read(folder/'validation_freeze.json')
                    self.assertTrue(freeze['test_released'])
                    self.assertEqual(freeze['selection']['selected'], 'c01')
                    r = hpo.saved_record(folder, job)
                    hpo.write_once(folder/'test'/f"seed{job['seed']}.json", dict(complete=True, split='test',
                        **job, metrics=metrics(.11), checkpoint_sha256=r['checkpoint_sha256'],
                        freeze_sha256=hpo.digest(folder/'validation_freeze.json')))
                return 0
            hpo.write_once(args.baseline_root/'b/results.json', {'per_seed': [dict(pair='food_to_kitchen',
                seed=s, metrics=metrics()) for s in (42, 43, 44)]})
            with patch.object(hpo, 'initialize', side_effect=initialize), \
                 patch.object(hpo, 'wait_baseline', side_effect=lambda a: order.append('baseline_released')), \
                 patch.object(hpo, 'host_admission', return_value=True), \
                 patch.object(hpo, 'launch', side_effect=launch):
                hpo.run(old, args, folder)
                first_calls = list(calls)
                hpo.run(old, args, folder)
            self.assertEqual(calls, first_calls)
            self.assertEqual(sum(ph == 'train' for ph, _, _ in calls), 11)
            self.assertEqual(sum(ph == 'test' for ph, _, _ in calls), 3)
            self.assertNotIn(('train', 'c00', 42), calls)
            self.assertEqual(hpo.read(folder/'results.json')['selected'], 'c01')

    def test_pinned_original_imports_without_newer_controller_dependencies(self):
        from experiments import tune_food_kitchen as hpo
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)/'original'
            # Local-only Git must not inherit Codex credential config: environment
            # restoration on Windows can drop its intentionally empty values.
            env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_CONFIG_')}
            cloned = subprocess.run(['git', 'clone', '--quiet', '--shared', '--no-checkout',
                                     str(hpo.CODE), str(checkout)], capture_output=True, text=True, env=env)
            self.assertEqual(cloned.returncode, 0, cloned.stderr)
            subprocess.run(['git', '-C', str(checkout), 'checkout', '--quiet', hpo.ORIGINAL_COMMIT],
                           capture_output=True, check=True, env=env)
            program = '''
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
spec = importlib.util.spec_from_file_location('hpo', sys.argv[1])
hpo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpo)
old = hpo.load_original(Path(sys.argv[2]))
import cdr_framework
assert Path(cdr_framework.__file__).is_relative_to(old.ROOT)
from experiments.extend_gencdr_run import owned_processes
print('ORIGINAL_SOURCE_OK')
'''
            result = subprocess.run([sys.executable, '-c', program, str(Path(hpo.__file__)), str(checkout)],
                                    cwd=tmp, capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('ORIGINAL_SOURCE_OK', result.stdout)

    def test_real_tiny_training_native_frozen_test_preserves_original_report(self):
        from dataclasses import replace
        import torch
        from cdr_framework import llm_training
        from experiments import amazon_recommendation_policy as ap
        from experiments.tune_llm_fusion import validate_checkpoint
        from experiments import tune_food_kitchen as hpo
        from test_llm_training import config_at, offline_backbone
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch(
                'cdr_framework.llm_reasoner.QwenLatentReasoner.from_pretrained', offline_backbone):
            root = Path(tmp)
            cfg = ap.AmazonConfig(**llm_training.config_payload(config_at(root)))
            cfg = replace(cfg, selection_metric=ap.MEAN_METRIC, batch_size=2,
                          evaluation_batch_size=2, max_epochs=2, top_ks=(5, 10))
            old = SimpleNamespace(llm_training=llm_training, validate_checkpoint=validate_checkpoint)
            folder = root/'study'
            hpo.write_once(folder/'study.json', {'finite': True})
            job = dict(candidate='c01', seed=42)
            with ap.installed():
                result = llm_training.train(cfg, torch.device('cpu'))
                self.assertTrue(result['complete'])
                source_report = cfg.output_dir/'test.json'
                source_report.write_text('{"previous_test_report":"preserve"}')
                frozen_bytes = source_report.read_bytes()
                record = hpo.model_record(old, cfg, job, folder, hpo.digest(folder/'study.json'))
                record_path = folder/'jobs'/hpo.job_key(job)/'record.json'
                hpo.write_once(record_path, record)
                with self.assertRaisesRegex(RuntimeError, 'freeze'):
                    hpo.native_test(old, cfg, folder, job, torch.device('cpu'))
                hpo.write_once(folder/'validation_freeze.json', dict(test_released=True, study_sha256=hpo.digest(folder/'study.json'),
                    jobs=[dict(**job, record_sha256=hpo.digest(record_path),
                               checkpoint_sha256=record['checkpoint_sha256'])]))
                report = hpo.native_test(old, cfg, folder, job, torch.device('cpu'))
                self.assertEqual(report['split'], 'test')
                self.assertTrue(report['complete'])
                self.assertFalse(report['unseen_test_claimed'])
                self.assertEqual(source_report.read_bytes(), frozen_bytes)
                with patch.object(llm_training, 'build_model', side_effect=AssertionError('must reuse report')):
                    self.assertEqual(hpo.native_test(old, cfg, folder, job, torch.device('cpu')), report)

    def test_waiting_gate_never_queries_gpu_or_starts_any_job(self):
        from experiments import tune_food_kitchen as hpo
        args = SimpleNamespace(baseline_root=Path('/baseline'), baseline_batch='b',
                               source_batch='sir', poll_seconds=60)
        with patch.object(hpo, 'baseline_complete', return_value=False), \
             patch.object(hpo, 'baseline_processes') as processes, \
             patch.object(hpo.time, 'sleep', side_effect=RuntimeError('stop waiting')):
            with self.assertRaisesRegex(RuntimeError, 'stop waiting'):
                hpo.wait_baseline(args)
            processes.assert_not_called()

    def test_wait_gate_rejects_incomplete_or_changed_baseline_evidence(self):
        from experiments.tune_food_kitchen import baseline_complete, digest, write_once
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertFalse(baseline_complete(out, 'sir'))
            pairs = ('food_to_kitchen', 'kitchen_to_food', 'beauty_to_electronics', 'electronics_to_beauty')
            jobs = [dict(pair=p, seed=s) for p in pairs for s in (42, 43, 44)]
            write_once(out/'declaration.json', {'request': {'source_batch': 'sir'}})
            write_once(out/'validation_freeze.json', {'jobs': [{'job': j} for j in jobs],
                'test_released': True, 'declaration_sha256': digest(out/'declaration.json')})
            write_once(out/'results.json', {'per_seed': jobs,
                'freeze_sha256': digest(out/'validation_freeze.json')})
            with self.assertRaises(RuntimeError):
                baseline_complete(out, 'sir')
            for j in jobs:
                report = out/'jobs'/j['pair']/f"seed{j['seed']}"/'test.json'
                write_once(report, {'complete': True, 'split': 'test', 'freeze': {'job': j}})
                write_once(out/'test_completions'/f"{j['pair']}_seed{j['seed']}.json", {
                    'job': j, 'freeze_sha256': digest(out/'validation_freeze.json'),
                    'report_sha256': digest(report)})
            self.assertTrue(baseline_complete(out, 'sir'))
            report.write_text('{}')
            with self.assertRaises(RuntimeError):
                baseline_complete(out, 'sir')

    def test_native_test_cannot_read_test_before_freeze_and_preserves_source_report(self):
        from experiments.tune_food_kitchen import native_test, write_once
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = SimpleNamespace()
            with self.assertRaisesRegex(RuntimeError, 'freeze'):
                native_test(old, None, folder, {'candidate': 'c01', 'seed': 42}, None)

    def test_gpu_selection_never_uses_4_to_7_or_busy_cards(self):
        from experiments.tune_food_kitchen import eligible
        cards = [dict(index=i, uuid=f'g{i}', pids=[], utilization=0, memory_free_mib=45000)
                 for i in range(8)]
        cards[0]['pids'] = [123]
        cards[1]['utilization'] = 50
        self.assertEqual([c['index'] for c in eligible(cards, ['g0', 'g1', 'g2', 'g3'])], [2, 3])
        self.assertEqual(eligible(cards, ['g4', 'g5', 'g6', 'g7']), [])


if __name__ == '__main__':
    unittest.main()
