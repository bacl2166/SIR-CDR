"""Complete missing Phones→Electronics training/validation on idle GPUs4--7.

Calls the unchanged a887bd3 engine. Never changes data, trains a completed model,
signals another process, migrates recorded GPU affinity, or releases test access.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
PIN = 'a887bd389ff72eb14ec96be0dfb876a61dae9331'
PAIR = 'phones_to_electronics'


def clean_commit(root):
    def git(*a):
        return subprocess.check_output(['git', '-C', str(root), *a], text=True).strip()
    if git('status', '--porcelain'):
        raise RuntimeError('Clean committed checkout required')
    return git('rev-parse', 'HEAD')


def load_original(root):
    if clean_commit(root) != PIN:
        raise RuntimeError('Original training checkout must remain pinned to a887bd3')
    sys.path.insert(0, str(root))
    return tuple(importlib.import_module(n) for n in (
        'experiments.run_gencdr_shared', 'cdr_framework.experiment_control',
        'experiments.run_gencdr_six', 'experiments.tune_llm_fusion'))


def stages(trained, verified):
    if verified and not trained:
        raise ValueError('Verified validation without completed training')
    return ([] if trained else ['train']) + ([] if verified else ['validate'])


def inspect_job(modules, root, batch, seed):
    shared, ctl, six, validator = modules
    cfg = shared.model_config(root, PAIR, seed, batch)
    shared.verify_ready(root, PAIR)
    shared.validate_runtime(root, PAIR, seed, batch)
    manifest_path = cfg.output_dir/'manifest.json'
    manifest = ctl.read_json(manifest_path) if manifest_path.is_file() else {}
    trained = manifest.get('complete') is True
    if trained:
        state, identity = validator.validate_checkpoint(cfg, cfg.output_dir/'best_model.pt')
        if state['identity'] != identity or manifest['identity'] != identity or manifest['best_validation'] != state['validation']:
            raise RuntimeError('Completed training binding changed; do not retrain or overwrite')
    tuning = root/'artifacts/tuning/gencdr-shared-loo-v1'/batch/PAIR/f'seed{seed}'
    verified = False
    if all((tuning/n).is_file() for n in ('search.json', 'verification.json')):
        search, verify = (ctl.read_json(tuning/n) for n in ('search.json', 'verification.json'))
        if search.get('complete') and all(verify.get(k) is True for k in
                ('raw_scores_equal', 'rankings_equal', 'verified_all_metrics')):
            ctl.collect_validation_binding(root, batch, PAIR, seed, allow_test=True)
            verified = True
    actions = stages(trained, verified)
    if actions and any((cfg.output_dir/n).exists() for n in ('test.json', 'test.lock')):
        raise RuntimeError('Existing test access closes training/validation; preserve original outputs')
    affinity = ctl.control_root(root, batch)/'affinity'/f'{PAIR}_seed{seed}.json'
    result = dict(pair=PAIR, seed=seed, actions=actions, training_complete=trained,
                  validation_verified=verified, minimum_free_mib=12288, host_ram_bytes=24*2**30)
    if affinity.exists():
        record = ctl.read_json(affinity)
        if record['pair'] != PAIR or record['seed'] != seed:
            raise RuntimeError('Original affinity job differs')
        result['gpu_uuid'] = record['gpu_uuid']
    return result


def wave(jobs, cards):
    available = [c for c in sorted(cards, key=lambda c: c['index'])
                 if c['index'] in (4, 5, 6, 7) and not c['pids']
                 and c['utilization'] <= 5 and c['memory_free_mib'] >= 12288]
    selected = []
    for job in jobs:
        card = next((c for c in available if c['memory_free_mib'] >= job.get('minimum_free_mib', 12288)
                     and (not job.get('gpu_uuid') or c['uuid'] == job['gpu_uuid'])), None)
        if card:
            selected.append(dict(job, gpu_uuid=card['uuid']))
            available.remove(card)
    return selected


def owned_processes():
    if sys.platform != 'linux':
        raise RuntimeError('Production process inspection requires Linux /proc')
    result = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            if (path/'stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                continue
            argv = (path/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            # cmdline is sufficient for excluding unrelated processes. Defer cwd
            # inspection: same-UID protected daemons can deny reading this link.
            result.append(dict(pid=int(path.name), argv=argv, cwd_path=str(path/'cwd')))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result


def refuse_live_phones(root, batch, processes=None):
    def option(argv, name):
        values = [v[len(name)+1:] for v in argv if v.startswith(name+'=')]
        values += [argv[i+1] for i, v in enumerate(argv[:-1]) if v == name]
        if len(values) > 1:
            raise RuntimeError('Ambiguous process argument')
        return values[0] if values else None
    for p in owned_processes() if processes is None else processes:
        argv = p['argv']
        script = next((Path(v).name for v in argv if v.endswith('.py')), '')
        controller = script == 'run_gencdr_six.py' and option(argv, '--batch-id') == batch
        phone_worker = (script in ('run_gencdr_shared.py', 'run_llm_cdr.py', 'recover_llm_evaluation.py')
                        and any(PAIR in v for v in argv) and batch in ' '.join(argv))
        if not controller and not phone_worker:
            continue
        other_root = Path(option(argv, '--root') or str(root))
        if not other_root.is_absolute():
            try:
                cwd = Path(p['cwd']) if 'cwd' in p else Path(p['cwd_path']).resolve(strict=True)
            except (OSError, KeyError) as error:
                raise RuntimeError(f'Cannot verify relative root of relevant process {p["pid"]}') from error
            other_root = cwd/other_root
        if other_root.resolve() != root:
            continue
        if controller:
            raise RuntimeError('Original six-direction controller exists; refuse competing scheduler')
        if phone_worker:
            raise RuntimeError(f'An original Phones worker exists: {p["pid"]}')


def run(modules, args):
    import shutil
    from experiments.recover_llm_evaluation import operation_lock
    shared, ctl, six, validator = modules
    control = ctl.control_root(args.root, args.batch_id)
    source_commit = clean_commit(CODE)
    with operation_lock(control/'phones_idle_supplement'):
        refuse_live_phones(args.root, args.batch_id)
        smoke = ctl.read_json(control/'smoke'/f'{PAIR}.json')
        if not smoke.get('passed') or smoke['identity'] != six.smoke_identity(args.root, args.batch_id, PAIR):
            raise RuntimeError('Original Phones smoke gate is missing or changed')
        minimum = max(12288, six.training_memory_requirement(smoke['report']))
        stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + f'-{os.getpid()}-{time.time_ns()}'
        audit = control/'phones_idle_supplement'/stamp
        audit.mkdir(parents=True, exist_ok=False)
        ctl.write_json_atomic(audit/'request.json', dict(root=str(args.root), batch=args.batch_id,
            original_commit=PIN, tool_commit=source_commit, tool_sha256=ctl.file_sha(Path(__file__)),
            gpu_indices=[4, 5, 6, 7], model_changes=False, test_released=False))
        while True:
            jobs = [inspect_job(modules, args.root, args.batch_id, s) for s in (42, 43, 44)]
            for job in jobs:
                print(json.dumps(job), flush=True)
            pending = [dict(j, minimum_free_mib=minimum) for j in jobs if j['actions']]
            if not pending:
                print('PHONES_TRAIN_VALIDATION_COMPLETE; formal test freeze remains separate', flush=True)
                return
            six.check_host_pressure()
            if shutil.disk_usage(args.root).free < 24*2**30:
                print('WAIT_RESOURCE output disk below24GiB', flush=True)
                time.sleep(args.poll_seconds)
                continue
            cards = ctl.query_gpu_inventory()
            ready = wave(pending, cards)
            if not ready:
                print('WAIT_GPU empty GPU4--7 or recorded affinity unavailable', flush=True)
                time.sleep(args.poll_seconds)
                continue
            def worker(job, gpu):
                current = next(c for c in ctl.query_gpu_inventory() if c['index'] == gpu)
                if (current['uuid'] != job['gpu_uuid'] or current['pids'] or current['utilization'] > 5
                        or current['memory_free_mib'] < job['minimum_free_mib']):
                    raise RuntimeError('GPU occupancy/UUID changed before launch')
                affinity = control/'affinity'/f"{PAIR}_seed{job['seed']}.json"
                value = dict(pair=PAIR, seed=job['seed'], gpu_uuid=current['uuid'])
                if affinity.exists() and ctl.read_json(affinity) != value:
                    raise RuntimeError('Original GPU affinity differs; migration refused')
                if not affinity.exists():
                    ctl.write_json_atomic(affinity, value)
                commands = [[sys.executable, str(args.root/'experiments/run_gencdr_shared.py'),
                    '--root', str(args.root), '--batch-id', args.batch_id, '--pairs', PAIR,
                    '--seed', str(job['seed']), '--action', stage, '--device', 'cuda:0'] for stage in job['actions']]
                log = args.root/'logs'/f"phones-supplement-seed{job['seed']}.log"
                six.run_commands(commands, args.root, log, current['uuid'])
                if inspect_job(modules, args.root, args.batch_id, job['seed'])['actions']:
                    raise RuntimeError('Worker exited without complete training/validation evidence')
            results = six.schedule_jobs(ready, [4, 5, 6, 7], len(ready), audit/'status', worker)
            if any(r['returncode'] for r in results):
                raise RuntimeError('Supplement failed; inspect job logs; no completed model will be retrained')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/Data/lihb/SIR-CDR'))
    p.add_argument('--batch-id', default='paper-reference-v2')
    p.add_argument('--action', choices=('run', 'inspect'), default='run')
    p.add_argument('--poll-seconds', type=float, default=60)
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.poll_seconds < 5:
        p.error('poll-seconds>=5 required')
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    modules = load_original(args.root)
    modules[1].validate_batch_id(args.batch_id)
    if args.action == 'inspect':
        for seed in (42, 43, 44):
            print(json.dumps(inspect_job(modules, args.root, args.batch_id, seed)), flush=True)
        return
    run(modules, args)


if __name__ == '__main__':
    main()
