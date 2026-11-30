"""Audited four-card resource amendment for the stopped, pinned GenCDR batch.

Model/data code stays in the original checkout. Original runtime files are never
rewritten. A sidecar records same-model GPU migrations; bitwise equivalence across
physical GPUs is not claimed. No process is signalled by this tool.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager, nullcontext
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
ORIGINAL_COMMIT = '8a97702bd0d3ce96fabde255216275e7c519f65c'
EXTENSION = 'four-gpu-v1'


def clean_source(path):
    commit = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError(f'Clean committed checkout required: {path}')
    return commit


def load_original(tool):
    if clean_source(tool) != ORIGINAL_COMMIT:
        raise RuntimeError('Original checkout must remain pinned to 8a97702')
    # No project modules are imported before the pinned checkout is first on PATH.
    sys.path.insert(0, str(tool))
    spec = importlib.util.spec_from_file_location('_four_gpu_original', tool/'experiments/run_gencdr_baseline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixed_pool(cards, indices):
    if len(indices) != 4 or len(set(indices)) != 4:
        raise ValueError('Exactly four distinct GPU indices required')
    by_index = {c['index']: c for c in cards}
    if any(i not in by_index for i in indices):
        raise ValueError('GPU index missing from inventory')
    uuids = [by_index[i]['uuid'] for i in indices]
    if len(set(uuids)) != 4:
        raise ValueError('Four distinct physical GPU UUIDs required')
    return uuids


def check_request(old, args, frozen):
    original_args = SimpleNamespace(**vars(args))
    original_args.max_workers = frozen['maximum_workers']
    config = old.BaselineConfig(**frozen['config'])
    if old.request(original_args, config) != frozen:
        raise RuntimeError('Original request differs: preserve source, assets, config and output path')
    return frozen


def bind_runtime(old, path, value, record, receipt):
    if value['gpu_uuid'] != record['gpu_uuid']:
        raise RuntimeError('Runtime GPU outside assigned four-card mapping')
    prior = record['original_runtime']
    if prior is not None:
        if not path.is_file() or old.sha(path) != record['original_runtime_sha256']:
            raise RuntimeError('Original runtime record changed')
        if {k: v for k, v in prior.items() if k != 'gpu_uuid'} != {
                k: v for k, v in value.items() if k != 'gpu_uuid'}:
            raise RuntimeError('Migration requires identical GPU model, torch, CUDA and config')
    else:
        old.bind(path, value)
    old.bind(path.parent/'resource_continuations'/EXTENSION/'runtime.json',
             dict(runtime=value, original_runtime_sha256=record['original_runtime_sha256'],
                  receipt_sha256=old.sha(receipt), bitwise_equivalence_claimed=False))
    return value


def schedule(old, args, out, receipt, phase, complete, launch):
    pending = [j for j in old.jobs() if not complete(j)]
    active, failure = {}, None
    with ThreadPoolExecutor(max_workers=4) as pool:
        while pending or active:
            for future in [f for f in active if f.done()]:
                job, card = active.pop(future)
                try:
                    future.result()
                    if not complete(job):
                        raise RuntimeError('Worker returned without complete evidence')
                    state = dict(state='complete', job=job, gpu_uuid=card['uuid'])
                except old.ResourceWait as error:
                    pending.append(job)
                    state = dict(state='waiting', job=job, error=str(error))
                except Exception as error:
                    failure = str(error)
                    state = dict(state='failed', job=job, error=failure)
                old.write_json_atomic(out/'status'/phase/f'{old.key(job)}.json', state)
            if failure:
                if active:
                    wait(active, return_when=FIRST_COMPLETED)
                    continue
                raise RuntimeError(f'Four-card worker failed; siblings drained: {failure}')
            reason = 'waiting for an empty assigned GPU with >=24 GiB free'
            while pending and len(active) < 4:
                try:
                    old.host_admission(out, len(active)*24*2**30)
                    reserved = {c['uuid'] for _, c in active.values()}
                    cards = [c for c in old.eligible_cards(old.query_gpu_inventory(), reserved)
                             if c['uuid'] in receipt['gpus']]
                except (old.ResourceWait, RuntimeError) as error:
                    reason = str(error)
                    break
                match = next(((j, c) for j in pending for c in cards
                              if c['uuid'] == receipt['jobs'][old.key(j)]['gpu_uuid']), None)
                if match is None:
                    break
                job, card = match
                pending.remove(job)
                print(f'START {phase} {old.key(job)} GPU={card["index"]} {card["uuid"]}', flush=True)
                old.write_json_atomic(out/'status'/phase/f'{old.key(job)}.json',
                                      dict(state='running', job=job, gpu_uuid=card['uuid']))
                active[pool.submit(launch, job, card, phase)] = job, card
            print(f'FOUR_GPU active={len(active)} pending={len(pending)} phase={phase}', flush=True)
            if active:
                wait(active, timeout=args.poll_seconds, return_when=FIRST_COMPLETED)
            elif pending:
                print(f'WAIT_RESOURCE {reason}; recheck={args.poll_seconds}s', flush=True)
                time.sleep(args.poll_seconds)


@contextmanager
def attributes(obj, **changes):
    saved = {k: getattr(obj, k) for k in changes}
    try:
        for k, v in changes.items():
            setattr(obj, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(obj, k, v)


def require_stopped(old, args):
    from experiments.extend_gencdr_run import owned_processes, script_matches
    from experiments.extend_amazon_recommendation import cli_option, process_path
    for p in owned_processes():
        if p['pid'] == os.getpid():
            continue
        matched = (script_matches(p, args.original_tool, 'run_gencdr_baseline.py') or
                   script_matches(p, CODE, Path(__file__).name))
        if (matched and cli_option(p['argv'], '--batch-id') == args.batch_id
                and process_path(p, cli_option(p['argv'], '--root'), '/Data/lihb/SIR-CDR') == args.root
                and cli_option(p['argv'], '--action') != 'inspect'):
            raise RuntimeError(f'Baseline process still running: {p["pid"]}; stop before resuming')


def prepare_receipt(old, args, out, cards):
    request = old.read(out/'request.json')
    check_request(old, args, request)
    declaration = old.read(out/'declaration.json')
    if declaration['request'] != request:
        raise RuntimeError('Declaration/request binding differs')
    source = dict(commit=clean_source(CODE), script_sha256=old.sha(Path(__file__)))
    receipt_path = out/'resource_continuations'/EXTENSION/'receipt.json'
    gpus = fixed_pool(cards, args.gpu_indices)
    expected = dict(schema='gencdr-four-card-resource-amendment-v1', source=source,
                    original_tool=str(args.original_tool), request_sha256=old.sha(out/'request.json'),
                    declaration_sha256=old.sha(out/'declaration.json'), maximum_workers=4,
                    gpus=gpus, gpu_indices=args.gpu_indices, bitwise_equivalence_claimed=False)
    if receipt_path.exists():
        receipt = old.read(receipt_path)
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise RuntimeError('Four-card receipt changed; refusing silent resource mutation')
        expected_jobs = {old.key(j): gpus[i % 4] for i, j in enumerate(old.jobs())}
        if (set(receipt.get('jobs', {})) != set(expected_jobs) or
                any(receipt['jobs'][k]['gpu_uuid'] != v for k, v in expected_jobs.items())):
            raise RuntimeError('Four-card job mapping changed')
        for job in old.jobs():
            runtime = old.job_folder(out, job)/'runtime.json'
            record = receipt['jobs'][old.key(job)]
            if record['original_runtime'] is not None:
                if (not runtime.is_file() or old.sha(runtime) != record['original_runtime_sha256']
                        or old.read(runtime) != record['original_runtime']):
                    raise RuntimeError('Original runtime record changed')
            sidecar = runtime.parent/'resource_continuations'/EXTENSION/'runtime.json'
            if sidecar.is_file() and old.read(sidecar)['receipt_sha256'] != old.sha(receipt_path):
                raise RuntimeError('Runtime sidecar resource binding changed')
        return receipt_path, receipt
    by_uuid = {c['uuid']: c for c in cards}
    bindings = {}
    for i, job in enumerate(old.jobs()):
        run = old.job_folder(out, job)
        runtime = run/'runtime.json'
        prior = old.read(runtime) if runtime.is_file() else None
        assigned = gpus[i % 4]
        if prior and prior['gpu'] != by_uuid[assigned]['name']:
            raise RuntimeError('Four-card continuation requires identical GPU models')
        bindings[old.key(job)] = dict(gpu_uuid=assigned, original_runtime=prior,
            original_runtime_sha256=old.sha(runtime) if prior else None,
            checkpoint_hashes={n: old.sha(run/n) for n in ('last.pt', 'best.pt', 'tokenizer.pt') if (run/n).is_file()})
    receipt = old.bind(receipt_path, dict(expected, jobs=bindings))
    print(f'FOUR_GPU_RECEIPT {receipt_path}', flush=True)
    return receipt_path, receipt


def launch(old, args, out, receipt, job, card, phase):
    assigned = receipt['jobs'][old.key(job)]['gpu_uuid']
    if card['uuid'] != assigned or assigned not in receipt['gpus']:
        raise RuntimeError('Worker launch outside frozen four-card mapping')
    if not any(c['uuid'] == assigned for c in old.eligible_cards(old.query_gpu_inventory())):
        raise old.ResourceWait('GPU occupancy changed before launch')
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root),
               '--output-root', str(args.output_root), '--batch-id', args.batch_id,
               '--source-batch', args.source_batch, '--original-tool', str(args.original_tool),
               '--gpu-indices', *map(str, args.gpu_indices), '--worker', phase,
               '--pair', job['pair'], '--seed', str(job['seed']),
               '--receipt-sha256', old.sha(out/'resource_continuations'/EXTENSION/'receipt.json')]
    log = out/'logs'/f'{old.key(job)}_{phase}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        result = subprocess.run(command, cwd=CODE, env=dict(os.environ,
            CUDA_VISIBLE_DEVICES=assigned, SIR_EXPECTED_GPU_UUID=assigned),
            stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode == 75:
        raise old.ResourceWait('GPU unavailable in child admission')
    if result.returncode:
        raise RuntimeError(f'Child exit {result.returncode}; {log}')


def execute(old, args):
    out = old.output_folder(args)
    if args.worker:
        receipt_path = out/'resource_continuations'/EXTENSION/'receipt.json'
        receipt = old.read(receipt_path)
        expected_source = dict(commit=clean_source(CODE), script_sha256=old.sha(Path(__file__)))
        if (args.receipt_sha256 != old.sha(receipt_path)
                or receipt['source'] != expected_source or receipt['original_tool'] != str(args.original_tool)
                or receipt['request_sha256'] != old.sha(out/'request.json')
                or receipt['declaration_sha256'] != old.sha(out/'declaration.json')):
            raise RuntimeError('Worker resource receipt/source binding changed')
        record = receipt['jobs'][old.key(dict(pair=args.pair, seed=args.seed))]
        path = old.job_folder(out, dict(pair=args.pair, seed=args.seed))/'runtime.json'
        real_bind = old.bind
        helpers = SimpleNamespace(bind=real_bind, sha=old.sha)
        def amended_bind(p, value):
            if Path(p) == path:
                return bind_runtime(helpers, path, value, record, receipt_path)
            return real_bind(p, value)
        with attributes(old, bind=amended_bind):
            old.worker(args)
        return
    # Holding the same canonical controller lock prevents parallel old/new schedulers.
    real_lock = old.operation_lock
    with real_lock(out/'controller'):
        require_stopped(old, args)
        receipt_path, receipt = prepare_receipt(old, args, out, old.query_gpu_inventory())
        frozen = old.read(out/'request.json')
        def pipeline_queue(a, o, declaration, phase, complete):
            schedule(old, args, out, receipt, phase, complete,
                     lambda job, card, ph: launch(old, args, out, receipt, job, card, ph))
        with attributes(old, request=lambda a, c: frozen,
                        config_from=lambda p: old.BaselineConfig(**frozen['config']),
                        queue=pipeline_queue,
                        operation_lock=lambda p: nullcontext() if Path(p) == out/'controller' else real_lock(p)):
            old.run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/Data/lihb/SIR-CDR'))
    parser.add_argument('--original-tool', type=Path, default=Path('/Data/lihb/SIR-CDR-gencdr-storage'))
    parser.add_argument('--output-root', type=Path, default=Path.home()/'SIR-CDR-runs/gencdr_baseline')
    parser.add_argument('--batch-id', default='gencdr-reconstruction-amazon-home-v2')
    parser.add_argument('--source-batch', default='amazon-expansion-dual-ndcg-disk24-v1')
    parser.add_argument('--gpu-indices', nargs=4, type=int, default=[0, 1, 2, 3])
    parser.add_argument('--poll-seconds', type=float, default=60)
    parser.add_argument('--action', choices=('run', 'inspect'), default='run')
    parser.add_argument('--worker', choices=('train', 'test'))
    parser.add_argument('--pair')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--receipt-sha256')
    args = parser.parse_args()
    for name in ('root', 'original_tool', 'output_root'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.max_workers, args.config = 4, None
    if args.poll_seconds < 5:
        parser.error('poll-seconds must be >=5')
    if args.worker and (not args.pair or args.seed is None or not args.receipt_sha256):
        parser.error('Worker requires pair, seed and receipt-sha256')
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
    old = load_original(args.original_tool)
    old.validate_batch_id(args.batch_id)
    out = old.output_folder(args)
    if args.action == 'inspect':
        check_request(old, args, old.read(out/'request.json'))
        cards = old.query_gpu_inventory()
        pool = fixed_pool(cards, args.gpu_indices)
        print(json.dumps(dict(gpus=pool, maximum_workers=4,
            eligible_now=[c for c in old.eligible_cards(cards) if c['uuid'] in pool],
            original_request_preserved=True, output_dir=str(out)), indent=2))
        return
    try:
        execute(old, args)
    except old.ResourceWait as error:
        print(f'WAIT_RESOURCE {error}', flush=True)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
