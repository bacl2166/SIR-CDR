"""Bounded post-hoc Food→Kitchen HPO, queued after the existing GenCDR baseline.

No original model/data file is modified. Native scoring remains fixed. The
original test set was already evaluated in prior work: this is NOT a blind test.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
ORIGINAL_COMMIT = 'bdc5616961b4710adfd24c73ce53f86233351d39'
PAIR = 'food_to_kitchen'
SOURCE_BATCH = 'amazon-expansion-dual-ndcg-disk24-v1'
BASELINE_BATCH = 'gencdr-reconstruction-amazon-home-v2'
spec = importlib.util.spec_from_file_location('food_hpo_policy', Path(__file__).with_name('food_kitchen_hpo_policy.py'))
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_once(path, value):
    path = Path(path)
    value = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Immutable study record changed: {path}')
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.part')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read(path) != value:
                raise RuntimeError(f'Immutable study record changed: {path}')
    finally:
        temporary.unlink(missing_ok=True)
    return value


def clean_source(path):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()
    if git('status', '--porcelain'):
        raise RuntimeError(f'Clean committed source required: {path}')
    return git('rev-parse', 'HEAD')


def load_original(tool):
    if clean_source(tool) != ORIGINAL_COMMIT:
        raise RuntimeError('Original SIR checkout must remain pinned to bdc5616')
    sys.path.insert(0, str(tool))
    spec = importlib.util.spec_from_file_location('food_hpo_original', tool/'experiments/run_amazon_recommendation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def study_folder(args):
    # Validate using a local rule before any file creation.
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.study_id):
        raise ValueError('Invalid study-id')
    target = args.output_root/args.study_id
    if hasattr(args, 'root'):
        protected = ('data', 'artifacts/tokenizer', 'artifacts/embeddings', 'artifacts/amazon_recommendation')
        if any(target.is_relative_to(args.root/p) for p in protected):
            raise ValueError('HPO output cannot be inside original data/model assets')
    if hasattr(args, 'original_tool') and target.is_relative_to(args.original_tool):
        raise ValueError('HPO output cannot modify the pinned source checkout')
    return target


def job_key(job):
    return f"{job['candidate']}/seed{job['seed']}"


def config_for(old, args, folder, job):
    cfg = old.config_for(args.root, args.source_batch, dict(pair=PAIR, seed=job['seed']))
    if job['candidate'] == 'c00':
        return cfg
    overrides = next(c['overrides'] for c in policy.candidates() if c['id'] == job['candidate'])
    return replace(cfg, **overrides, output_dir=folder/'jobs'/job_key(job)/'training')


def baseline_complete(out, source_batch):
    if not (out/'results.json').is_file():
        return False
    pairs = (PAIR, 'kitchen_to_food', 'beauty_to_electronics', 'electronics_to_beauty')
    expected = {(p, s) for p in pairs for s in policy.SEEDS}
    result, freeze = read(out/'results.json'), read(out/'validation_freeze.json')
    declaration = read(out/'declaration.json')
    if (declaration['request']['source_batch'] != source_batch or not freeze.get('test_released')
            or freeze['declaration_sha256'] != digest(out/'declaration.json')
            or result['freeze_sha256'] != digest(out/'validation_freeze.json')
            or len(result['per_seed']) != 12
            or {(r['pair'], r['seed']) for r in result['per_seed']} != expected
            or len(freeze['jobs']) != 12
            or {(r['job']['pair'], r['job']['seed']) for r in freeze['jobs']} != expected):
        raise RuntimeError('Baseline completion binding changed')
    for p, s in expected:
        report = out/'jobs'/p/f'seed{s}'/'test.json'
        receipt = out/'test_completions'/f'{p}_seed{s}.json'
        if not report.is_file() or not receipt.is_file():
            raise RuntimeError('Baseline completion requires all twelve test receipts')
        r, t = read(receipt), read(report)
        if (r['job'] != dict(pair=p, seed=s) or r['report_sha256'] != digest(report)
                or r['freeze_sha256'] != digest(out/'validation_freeze.json')
                or not t.get('complete') or t.get('split') != 'test'
                or t['freeze']['job'] != dict(pair=p, seed=s)):
            raise RuntimeError('Baseline completion receipt changed')
    return True


def baseline_processes(args):
    from experiments.extend_gencdr_run import owned_processes
    def option(argv, name):
        values = [v[len(name)+1:] for v in argv if v.startswith(name+'=')]
        values += [argv[i+1] for i, v in enumerate(argv[:-1]) if v == name]
        if len(values) > 1:
            raise RuntimeError('Ambiguous baseline process arguments')
        return values[0] if values else None
    found = []
    for p in owned_processes():
        script = next((Path(v).name for v in p['argv'] if v.endswith('.py')), '')
        if script not in ('run_gencdr_baseline.py', 'resume_gencdr_four_gpu.py'):
            continue
        default = BASELINE_BATCH if script.startswith('resume_') else 'gencdr-reconstruction-amazon-v1'
        process_root = Path(option(p['argv'], '--root') or '/Data/lihb/SIR-CDR')
        if not process_root.is_absolute():
            process_root = Path(p['cwd'])/process_root
        if ((option(p['argv'], '--batch-id') or default) == args.baseline_batch
                and process_root.resolve() == args.root):
            found.append(p['pid'])
    return found


def wait_baseline(args):
    out = args.baseline_root/args.baseline_batch
    while True:
        if baseline_complete(out, args.source_batch) and not baseline_processes(args):
            print('GENCDR_FINISHED; four-card HPO released', flush=True)
            return
        print('WAIT_GENCDR no HPO GPU allocation; recheck=60s', flush=True)
        time.sleep(args.poll_seconds)


def model_record(old, cfg, job, folder, study_sha):
    manifest_path = cfg.output_dir/'manifest.json'
    manifest = read(manifest_path)
    if manifest.get('complete') is not True:
        raise RuntimeError('Completed training required')
    state, identity = old.validate_checkpoint(cfg, cfg.output_dir/'best_model.pt')
    if state['identity'] != identity or manifest['identity'] != identity or manifest['best_validation'] != state['validation']:
        raise RuntimeError('Control/training checkpoint binding changed')
    policy.metric_key(manifest['best_validation'])
    return dict(**job, study_sha256=study_sha, metrics=manifest['best_validation'],
                epoch=state['epoch'], checkpoint=str(cfg.output_dir/'best_model.pt'),
                checkpoint_sha256=digest(cfg.output_dir/'best_model.pt'),
                manifest=str(manifest_path), manifest_sha256=digest(manifest_path),
                identity=identity)


def saved_record(folder, job):
    path = folder/'jobs'/job_key(job)/'record.json'
    if not path.is_file():
        return None
    r = read(path)
    if (r['candidate'] != job['candidate'] or r['seed'] != job['seed']
            or r['study_sha256'] != digest(folder/'study.json')
            or r['checkpoint_sha256'] != digest(Path(r['checkpoint']))
            or r['manifest_sha256'] != digest(Path(r['manifest']))):
        raise RuntimeError('Saved training record changed')
    manifest = read(Path(r['manifest']))
    if (manifest.get('complete') is not True or r['metrics'] != manifest['best_validation']
            or r['identity'] != manifest['identity']):
        raise RuntimeError('Saved metrics differ from completed training manifest')
    policy.metric_key(r['metrics'])
    return r


def initialize(old, args, folder):
    source = dict(commit=clean_source(CODE), files={n: digest(CODE/'experiments'/n) for n in
                 ('tune_food_kitchen.py', 'food_kitchen_hpo_policy.py')})
    original_source = old.source()
    original_folder = old.folder_for(args.root, args.source_batch)
    old_request = read(original_folder/'request.json')
    if old_request['source'] != original_source:
        raise RuntimeError('Original SIR source differs from completed batch')
    request = dict(schema='food-kitchen-posthoc-hpo-v1', pair=PAIR, root=str(args.root),
        original_tool=str(args.original_tool), source_batch=args.source_batch,
        original_source=original_source, tool_source=source, candidates=policy.candidates(),
        control_seeds=list(policy.SEEDS), screen_jobs=policy.screen_jobs(),
        maximum_new_training_jobs=11, finalist_count=2,
        baseline_root=str(args.baseline_root), baseline_batch=args.baseline_batch,
        gpus=args.gpus, maximum_workers=args.max_workers, minimum_disk_gib=24,
        selection='all-four nondegradation vs control, mean NDCG5/10, mean HR5/10, NDCG10, candidate ID',
        scoring='unchanged native hybrid; no extra fusion search',
        checkpoint_selection='original mean NDCG5/10; exact ties earlier epoch',
        posthoc=True, previous_test_reports_exist=True, unseen_test_claimed=False,
        baseline_has_equal_tuning_budget=False, test_only_after_freeze=True)
    write_once(folder/'study.json', request)
    study_sha = digest(folder/'study.json')
    freeze = read(original_folder/'validation_freeze.json')
    for seed in policy.SEEDS:
        job = dict(candidate='c00', seed=seed)
        cfg = config_for(old, args, folder, job)
        run = original_folder/'jobs'/PAIR/f'seed{seed}'
        if read(run/'runtime.json') != old.llm_training.config_payload(cfg):
            raise RuntimeError('Original runtime changed')
        binding = next(j for j in freeze['jobs'] if j['pair'] == PAIR and j['seed'] == seed)
        for name in ('manifest.json', 'best_model.pt'):
            path = cfg.output_dir/name
            if binding['files'].get(str(path.relative_to(args.root))) != digest(path):
                raise RuntimeError('Original control differs from frozen SIR checkpoint')
        old.shared.verify_ready(args.root, PAIR)
        old.llm.check_cached_model(cfg)
        write_once(folder/'jobs'/job_key(job)/'record.json', model_record(old, cfg, job, folder, study_sha))
    print(f'FOOD_HPO_READY controls=3 screen=7 confirm=4 {folder}', flush=True)
    return request


def eligible(cards, pool, reserved=()):
    return sorted((c for c in cards if c['index'] in (0, 1, 2, 3) and c['uuid'] in pool
                   and c['uuid'] not in reserved and not c['pids'] and c['utilization'] <= 5
                   and c['memory_free_mib'] >= 12288), key=lambda c: (-c['memory_free_mib'], c['index']))


def host_admission(old, folder, reserved=0):
    import shutil
    if shutil.disk_usage(folder).free < 24*2**30:
        return False
    try:
        old.check_host_pressure()
        old.admit_host_budget(available=old.host_resources()['memory'].get('MemAvailable', 0),
                             reserved=reserved, required=24*2**30)
    except RuntimeError:
        return False
    return True


def native_test(old, cfg, folder, job, device):
    freeze_path = folder/'validation_freeze.json'
    if not freeze_path.is_file():
        raise RuntimeError('Validation freeze required before test access')
    freeze = read(freeze_path)
    record = saved_record(folder, job)
    expected = next((r for r in freeze['jobs'] if r['candidate'] == job['candidate'] and r['seed'] == job['seed']), None)
    if (not freeze.get('test_released') or freeze['study_sha256'] != digest(folder/'study.json') or expected is None
            or expected['record_sha256'] != digest(folder/'jobs'/job_key(job)/'record.json')
            or expected['checkpoint_sha256'] != record['checkpoint_sha256']):
        raise RuntimeError('Frozen selection binding changed')
    report_path = folder/'test'/f"seed{job['seed']}.json"
    if report_path.is_file():
        report = read(report_path)
        if report['freeze_sha256'] != digest(freeze_path) or report['checkpoint_sha256'] != record['checkpoint_sha256']:
            raise RuntimeError('Immutable test binding changed')
        return report
    state, identity = old.validate_checkpoint(cfg, cfg.output_dir/'best_model.pt')
    if state['identity'] != identity or identity != record['identity']:
        raise RuntimeError('Test checkpoint identity changed')
    model, catalog = old.llm_training.build_model(cfg, device)
    old.llm_training.restore_state(model, state['model'])
    rows = old.llm_training.text_training.load_rows(cfg, catalog, 'test')
    if not rows:
        raise RuntimeError('Empty test set')
    metrics = old.llm_training.evaluate(model, rows, cfg, device)
    policy.metric_key(metrics)
    # Deliberately write only in the NEW study, even when c00 reuses an old checkpoint.
    report = dict(complete=True, split='test', **job, metrics=metrics,
        checkpoint_sha256=record['checkpoint_sha256'], freeze_sha256=digest(freeze_path),
        scoring='unchanged native hybrid', posthoc=True, unseen_test_claimed=False)
    return write_once(report_path, report)


def worker(old, args, folder):
    if args.study_sha256 != digest(folder/'study.json'):
        raise RuntimeError('Worker study binding changed')
    request = read(folder/'study.json')
    if (request['tool_source']['commit'] != clean_source(CODE)
            or request['original_source'] != old.source()):
        raise RuntimeError('Worker source changed')
    if not baseline_complete(args.baseline_root/args.baseline_batch, args.source_batch) or baseline_processes(args):
        print('WAIT_GENCDR GPU allocation remains closed', flush=True)
        return 75
    job = dict(candidate=args.candidate, seed=args.seed)
    cfg = config_for(old, args, folder, job)
    signature = old.llm_training.signature(cfg)
    control = saved_record(folder, dict(candidate='c00', seed=args.seed))
    for k in ('artifacts', 'code', 'libraries', 'selection_policy'):
        if signature[k] != control['identity'][k]:
            raise RuntimeError(f'Frozen assets/code/scoring changed: {k}')
    uuid = os.environ.get('SIR_EXPECTED_GPU_UUID')
    pool = read(folder/'resources.json')['gpus']
    if (not uuid or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid
            or not any(c['uuid'] == uuid for c in eligible(old.query_gpu_inventory(), pool))):
        print('WAIT_RESOURCE GPU unavailable before initialization', flush=True)
        return 75
    old.torch.set_num_threads(1)
    old.shared.verify_gpu_binding()
    device = old.torch.device('cuda:0')
    run = folder/'jobs'/job_key(job)
    with old.recovery.operation_lock(run/'operation'):
        write_once(run/'gpu.json', dict(gpu_uuid=uuid, gpu=old.torch.cuda.get_device_name(device),
            torch=old.torch.__version__, cuda=old.torch.version.cuda))
        write_once(run/'config.json', old.llm_training.config_payload(cfg))
        old.shared.verify_ready(args.root, PAIR)
        old.llm.check_cached_model(cfg)
        if args.worker == 'train':
            if job['candidate'] == 'c00':
                raise RuntimeError('Original control must never be retrained')
            if (folder/'validation_freeze.json').exists():
                raise RuntimeError('Training closed after final validation freeze')
            old.llm_training.train(cfg, device)
            write_once(run/'record.json', model_record(old, cfg, job, folder, args.study_sha256))
        else:
            native_test(old, cfg, folder, job, device)
    return 0


def launch(old, args, folder, job, card, phase):
    pool = read(folder/'resources.json')['gpus']
    if not any(c['uuid'] == card['uuid'] for c in eligible(old.query_gpu_inventory(), pool)):
        return 75
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root),
           '--original-tool', str(args.original_tool), '--source-batch', args.source_batch,
           '--output-root', str(args.output_root), '--study-id', args.study_id,
           '--baseline-root', str(args.baseline_root), '--baseline-batch', args.baseline_batch,
           '--gpus', *map(str, args.gpus), '--max-workers', str(args.max_workers),
           '--worker', phase, '--candidate', job['candidate'], '--seed', str(job['seed']),
           '--study-sha256', digest(folder/'study.json')]
    log = folder/'jobs'/job_key(job)/f'{phase}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        result = subprocess.run(cmd, cwd=CODE, env=dict(os.environ,
            CUDA_VISIBLE_DEVICES=card['uuid'], SIR_EXPECTED_GPU_UUID=card['uuid']),
            stdout=stream, stderr=subprocess.STDOUT)
    return result.returncode


def test_done(folder, job):
    path = folder/'test'/f"seed{job['seed']}.json"
    if not path.is_file():
        return False
    value = read(path)
    record = saved_record(folder, job)
    if (not value.get('complete') or value.get('split') != 'test' or value['candidate'] != job['candidate']
            or value['checkpoint_sha256'] != record['checkpoint_sha256']
            or value['freeze_sha256'] != digest(folder/'validation_freeze.json')):
        raise RuntimeError('Completed test binding changed')
    return True


def schedule(old, args, folder, jobs, phase):
    done = lambda j: bool(saved_record(folder, j)) if phase == 'train' else test_done(folder, j)
    pending = [j for j in jobs if not done(j)]
    active, failure = {}, False
    pool_ids = read(folder/'resources.json')['gpus']
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        while pending or active:
            for f in [f for f in active if f.done()]:
                job, card = active.pop(f)
                try:
                    rc = f.result()
                    if rc == 75:
                        pending.append(job)
                    elif rc or not done(job):
                        raise RuntimeError(f'Worker exit {rc}; missing complete evidence')
                except Exception as e:
                    failure = True
                    write_once(folder/'failures'/f"{job['candidate']}_seed{job['seed']}_{phase}_{time.time_ns()}.json",
                               dict(job=job, phase=phase, error=str(e)))
            if failure:
                if active:
                    wait(active, return_when=FIRST_COMPLETED)
                    continue
                raise RuntimeError('HPO worker failed; siblings drained; inspect failures and job logs')
            while pending and len(active) < args.max_workers:
                if not host_admission(old, folder, len(active)*24*2**30):
                    break
                cards = eligible(old.query_gpu_inventory(), pool_ids, {c['uuid'] for _, c in active.values()})
                match = None
                for j in pending:
                    affinity = folder/'jobs'/job_key(j)/'gpu.json'
                    uuid = read(affinity)['gpu_uuid'] if affinity.exists() else None
                    c = next((c for c in cards if uuid is None or c['uuid'] == uuid), None)
                    if c:
                        match = j, c
                        break
                if match is None:
                    break
                j, c = match
                pending.remove(j)
                print(f"START {phase} {job_key(j)} GPU={c['index']} {c['uuid']}", flush=True)
                active[executor.submit(launch, old, args, folder, j, c, phase)] = j, c
            print(f'HPO phase={phase} active={len(active)} pending={len(pending)}', flush=True)
            if active:
                wait(active, timeout=args.poll_seconds, return_when=FIRST_COMPLETED)
            elif pending:
                print('WAIT_RESOURCE four-card pool/host/disk unavailable', flush=True)
                time.sleep(args.poll_seconds)


def run(old, args, folder):
    with old.recovery.operation_lock(folder/'controller'), old.assets.pair_registration(), old.policy.installed():
        initialize(old, args, folder)
        wait_baseline(args)  # No GPU allocation by this process or workers before this gate.
        inventory = old.query_gpu_inventory()
        pool = [next(c['uuid'] for c in inventory if c['index'] == i) for i in args.gpus]
        write_once(folder/'resources.json', dict(gpus=pool, gpu_indices=args.gpus, maximum_workers=args.max_workers))
        schedule(old, args, folder, policy.screen_jobs(), 'train')
        screen = [saved_record(folder, dict(candidate=c['id'], seed=42)) for c in policy.candidates()]
        final_ids = policy.finalists(screen)
        screen_sha = {r['candidate']: digest(folder/'jobs'/r['candidate']/'seed42/record.json') for r in screen}
        write_once(folder/'screening.json', dict(finalists=final_ids, records=screen_sha))
        schedule(old, args, folder, policy.confirmation_jobs(final_ids), 'train')
        records = [saved_record(folder, dict(candidate=c, seed=s))
                   for c in ['c00', *final_ids] for s in policy.SEEDS]
        selection = policy.choose_final(records, final_ids)
        selected_jobs = [dict(candidate=selection['selected'], seed=s) for s in policy.SEEDS]
        frozen = dict(study_sha256=digest(folder/'study.json'), screening_sha256=digest(folder/'screening.json'),
            selection=selection, jobs=[dict(**j, record_sha256=digest(folder/'jobs'/job_key(j)/'record.json'),
                checkpoint_sha256=saved_record(folder, j)['checkpoint_sha256']) for j in selected_jobs],
            test_released=True, posthoc=True, unseen_test_claimed=False)
        write_once(folder/'validation_freeze.json', frozen)
        print(f"VALIDATION_FROZEN selected={selection['selected']}", flush=True)
        schedule(old, args, folder, selected_jobs, 'test')
        reports = [read(folder/'test'/f'seed{s}.json') for s in policy.SEEDS]
        summary = {k: dict(mean=statistics.mean(policy.values(r['metrics'])[i] for r in reports),
                            std=statistics.stdev(policy.values(r['metrics'])[i] for r in reports))
                   for i, k in enumerate(policy.METRICS)}
        baseline_result = args.baseline_root/args.baseline_batch/'results.json'
        matched = [r for r in read(baseline_result)['per_seed'] if r['pair'] == PAIR]
        if len(matched) != 3 or {r['seed'] for r in matched} != set(policy.SEEDS):
            raise RuntimeError('Paired baseline test results missing')
        baseline = {k: dict(mean=statistics.mean(policy.values(r['metrics'])[i] for r in matched),
                            std=statistics.stdev(policy.values(r['metrics'])[i] for r in matched))
                    for i, k in enumerate(policy.METRICS)}
        deltas = {k: summary[k]['mean']-baseline[k]['mean'] for k in policy.METRICS}
        write_once(folder/'results.json', dict(selected=selection['selected'],
            freeze_sha256=digest(folder/'validation_freeze.json'), per_seed=reports, metrics=summary,
            baseline_results_sha256=digest(baseline_result), baseline_metrics=baseline,
            mean_differences=deltas, all_four_means_higher=all(v > 0 for v in deltas.values()),
            posthoc=True, unseen_test_claimed=False, baseline_has_equal_tuning_budget=False))
        print(f'FOOD_KITCHEN_HPO_COMPLETE {folder / "results.json"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/Data/lihb/SIR-CDR'))
    p.add_argument('--original-tool', type=Path, default=Path('/Data/lihb/SIR-CDR-amazon-rec'))
    p.add_argument('--source-batch', default=SOURCE_BATCH)
    p.add_argument('--output-root', type=Path, default=Path.home()/'SIR-CDR-runs/food_kitchen_hpo')
    p.add_argument('--study-id', default='food-kitchen-ndcg-v1')
    p.add_argument('--baseline-root', type=Path, default=Path.home()/'SIR-CDR-runs/gencdr_baseline')
    p.add_argument('--baseline-batch', default=BASELINE_BATCH)
    p.add_argument('--gpus', type=int, nargs=4, default=[0, 1, 2, 3])
    p.add_argument('--max-workers', type=int, default=4)
    p.add_argument('--poll-seconds', type=float, default=60)
    p.add_argument('--action', choices=('run', 'status'), default='run')
    p.add_argument('--worker', choices=('train', 'test'))
    p.add_argument('--candidate', choices=[c['id'] for c in policy.candidates()])
    p.add_argument('--seed', type=int, choices=policy.SEEDS)
    p.add_argument('--study-sha256')
    args = p.parse_args()
    if args.gpus != [0, 1, 2, 3] or not 1 <= args.max_workers <= 4 or args.poll_seconds < 5:
        p.error('Fixed GPUs0--3, max-workers1..4 and poll-seconds>=5 required')
    for n in ('root', 'original_tool', 'output_root', 'baseline_root'):
        setattr(args, n, getattr(args, n).expanduser().resolve())
    folder = study_folder(args)
    if args.action == 'status' and not args.worker:
        records = [read(path) for path in (folder/'jobs').glob('*/seed*/record.json')]
        print(json.dumps(dict(study_exists=(folder/'study.json').exists(),
            controls_reused=sum(r['candidate'] == 'c00' for r in records),
            screening_complete=sum(r['candidate'] != 'c00' and r['seed'] == 42 for r in records),
            screening_budget=7,
            confirmation_complete=sum(r['candidate'] != 'c00' and r['seed'] in (43, 44) for r in records),
            confirmation_budget=4, maximum_new_training=11,
            screen_ready=(folder/'screening.json').exists(), frozen=(folder/'validation_freeze.json').exists(),
            test_reports=len(list((folder/'test').glob('seed*.json'))),
            complete=(folder/'results.json').exists()), indent=2))
        return
    if args.worker and (not args.candidate or args.seed is None or not args.study_sha256):
        p.error('Internal worker requires candidate, seed and study SHA')
    if not args.worker:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', NVIDIA_TF32_OVERRIDE='0')
    old = load_original(args.original_tool)
    old.validate_batch_id(args.source_batch)
    old.validate_batch_id(args.baseline_batch)
    if args.worker:
        with old.assets.pair_registration(), old.policy.installed():
            raise SystemExit(worker(old, args, folder))
    run(old, args, folder)


if __name__ == '__main__':
    main()
