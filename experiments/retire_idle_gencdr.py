"""Retire only an unstarted legacy baseline waiter before choosing new storage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.extend_amazon_recommendation import cli_option, process_path, handoff_controller, settle_workers, direct_children, exited_child
from experiments.extend_gencdr_run import PidfdBackend, owned_processes, process_snapshot, script_matches
from experiments.recover_llm_evaluation import operation_lock
from cdr_framework.baselines.gencdr.protocol import bind
from cdr_framework.experiment_control import validate_batch_id


def require_idle(folder, workers):
    if workers:
        raise RuntimeError('Baseline workers exist; idle retirement refused')
    if any(p.is_file() or p.is_symlink() for name in ('jobs', 'status', 'logs')
           for p in (folder/name).rglob('*')):
        raise RuntimeError('Baseline job/admission artifacts exist; preserve and resume original experiment')


def retire(args):
    if sys.platform != 'linux':
        raise RuntimeError('Idle retirement requires Linux pidfds')
    root, tool = args.root.resolve(), args.original_tool.resolve()
    folder = root/'artifacts/gencdr_baseline'/validate_batch_id(args.batch_id)
    request = json.loads((folder/'request.json').read_text())
    commit = subprocess.check_output(['git', '-C', str(tool), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(tool), 'status', '--porcelain'], text=True).strip()
    if dirty or commit != args.expected_commit or request['source']['commit'] != commit:
        raise RuntimeError('Legacy waiter source identity differs; retirement refused')
    script = tool/'experiments/run_gencdr_baseline.py'
    expected = request['source']['files']['experiments/run_gencdr_baseline.py']
    if hashlib.sha256(script.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Legacy waiter script hash changed')
    def matches(p):
        return (p['uid'] == os.getuid() and script_matches(p, tool, script.name)
            and (cli_option(p['argv'], '--batch-id') or 'gencdr-reconstruction-amazon-v1') == args.batch_id
            and process_path(p, cli_option(p['argv'], '--root'), '/Data/lihb/SIR-CDR') == root)
    def workers():
        return [dict(process=p) for p in owned_processes() if matches(p) and cli_option(p['argv'], '--worker') is not None]
    with operation_lock(folder/'idle_retirement'):
        require_idle(folder, workers())
        controllers = [p for p in owned_processes() if matches(p)
            and cli_option(p['argv'], '--worker') is None
            and cli_option(p['argv'], '--action') in (None, 'run')]
        if len(controllers) > 1:
            raise RuntimeError('Ambiguous legacy controllers; retirement refused')
        if not controllers:
            print('LEGACY_WAITER_NOT_RUNNING', flush=True)
            return
        controller = controllers[0]
        if Path(controller['cwd']).resolve() != tool:
            raise RuntimeError('Legacy controller working directory differs')
        backend = PidfdBackend()
        backend.probe()
        def stopped_idle():
            live = settle_workers(workers, lambda: direct_children(controller['pid']), exited_child)
            require_idle(folder, live)
            return []
        receipt = folder/'idle_retirement'/f"controller-{controller['pid']}-{controller['start_ticks']}.json"
        handoff_controller(controller, backend=backend, snapshot=process_snapshot, discover=stopped_idle,
            persist=lambda record: bind(receipt, dict(record, reason='new output filesystem; no baseline jobs started')))
        print(f'IDLE_LEGACY_WAITER_RETIRED {controller["pid"]}; original records preserved', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/Data/lihb/SIR-CDR'))
    p.add_argument('--original-tool', type=Path, default=Path('/Data/lihb/SIR-CDR-amazon-eight'))
    p.add_argument('--batch-id', default='gencdr-reconstruction-amazon-v1')
    p.add_argument('--expected-commit', default='c4a8af59a64b01cb9a3b4e6b5989ab973d664438')
    retire(p.parse_args())


if __name__ == '__main__':
    main()
