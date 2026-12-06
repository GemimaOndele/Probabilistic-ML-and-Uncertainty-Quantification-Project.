"""Test a temporary combination of pinned source files without merging branches.

Requires local git objects for the pinned revisions (git fetch origin first).
Uses the current working tree for integration changes, ignores bulky results,
and leaves all local/remote branches untouched. No data is downloaded.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BASELINE_PIN = '8da469740d445ecb728f33fa95fae9bf8e31ce39'
HISTORICAL_BASELINE_PIN = '67b226b5257a85038945bc604be9961af7da0b23'
PINS = {'probabilistic': '7337c34acf3c644f8fd40c53241edfcd06810015',
        'evaluation': '1909caa87625c13983efc696527180343f91219e'}


def is_integrated(repo, ref):
    """An ancestor pin must be tested from the checkout, never overlaid."""
    status = subprocess.run(['git', '-C', str(repo), 'merge-base', '--is-ancestor', ref, 'HEAD'],
                            capture_output=True)
    if status.returncode not in (0, 1):
        raise RuntimeError(f'Cannot verify ancestry for {ref}: {status.stderr.decode(errors="replace")}')
    return status.returncode == 0


def include_sources(repo, root, ref):
    """Overlay only a pending branch; preserve actual merged implementations."""
    if is_integrated(repo, ref):
        return 'integrated_checkout'
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args])
    for name in git('ls-tree', '-r', '--name-only', ref, 'src', 'tests', 'scripts').decode().splitlines():
        target = root/name
        data = git('show', f'{ref}:{name}')
        if target.exists():
            if target.read_bytes() == data:
                continue
            if target.name != '__init__.py':
                raise RuntimeError(f'Unexpected overlapping implementation: {name}')
            # Keep an actual package initializer when the pending branch only supplies an empty stub.
            if not data.strip() and target.read_bytes().strip():
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return 'pinned_overlay'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='write verification summary JSON (must not exist)')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    def git(*cmd):
        return subprocess.check_output(['git', '-C', str(repo), *cmd], text=True).strip()
    def copy_checkout(root):
        for folder in ('src', 'tests', 'scripts'):
            shutil.copytree(repo/folder, root/folder, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(repo/'configs', root/'configs')
        return root

    with tempfile.TemporaryDirectory(prefix='pml-cross-branch-') as temp:
        root = copy_checkout(Path(temp))
        modes = {name: include_sources(repo, root, ref) for name, ref in PINS.items()}
        # Include every scientific branch in the same source tree. The overlap guard
        # rejects differing implementations rather than silently replacing them.
        modes['baseline'] = include_sources(repo, root, BASELINE_PIN)
        # Cross-contract test uses the real #36 dataset and shared SimpleCNN source without replacing the integration checkout.
        for source, target in [('src/data/aminata_dataset.py','src/data/aminata_dataset.py'),
                               ('src/models/cnn.py','src/models/aminata_baseline_cnn.py')]:
            destination = root/target
            data = subprocess.check_output(['git','-C',str(repo),'show',f'{BASELINE_PIN}:{source}'])
            if destination.exists() and destination.read_bytes() != data:
                raise RuntimeError(f'Unexpected baseline contract overlap: {target}')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        historical_model = root/'src/models/aminata_historical_cnn.py'
        historical_source = subprocess.check_output(['git','-C',str(repo),'show',f'{HISTORICAL_BASELINE_PIN}:src/models/cnn.py'])
        if historical_model.exists() and historical_model.read_bytes() != historical_source:
            raise RuntimeError('Unexpected historical baseline overlap')
        historical_model.write_bytes(historical_source)
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(root), str(root/'src'))),
               'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
        # The supplementary integration case has a nonstandard filename to avoid
        # collecting it in #33 before the scientific modules have been merged.
        command = [sys.executable, '-m', 'pytest', '-q', 'tests', '-o', 'python_files=test_*.py cross_branch_check.py baseline_contract_check.py']
        run = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        print(run.stdout, end=''); print(run.stderr, end='', file=sys.stderr)
        with tempfile.TemporaryDirectory(prefix='pml-baseline-') as baseline_temp:
            baseline_root = copy_checkout(Path(baseline_temp))
            baseline_mode = include_sources(repo, baseline_root, BASELINE_PIN)
            include_sources(repo, baseline_root, PINS['evaluation'])
            baseline_env = {**env, 'PYTHONPATH': os.pathsep.join((str(baseline_root), str(baseline_root/'src')))}
            baseline_run = subprocess.run([sys.executable,'-m','pytest','-q','tests'],
                                          cwd=baseline_root, env=baseline_env, text=True, capture_output=True)
            print(baseline_run.stdout, end=''); print(baseline_run.stderr, end='', file=sys.stderr)
        passed = run.returncode == 0 and baseline_run.returncode == 0
        summary = {'schema_version':1, 'status':'passed' if passed else 'failed',
                   'scientific_results':False, 'source_revisions':{**PINS,'baseline':BASELINE_PIN,'historical_baseline':HISTORICAL_BASELINE_PIN}, 'source_modes':modes, 'baseline_only_mode':baseline_mode,
                   'verification_scope':'joint_source_overlay_and_baseline_only_not_a_git_merge',
                   'architecture_status':'shared_simplecnn_architecture; strict_checkpoint_load_still_requires_real_seed42_artifact',
                   'baseline_pytest_output':baseline_run.stdout,
                   'integration_base_commit':git('rev-parse', 'HEAD'),
                   'working_tree_dirty':bool(git('status', '--porcelain')),
                   'pytest_output':run.stdout, 'python':sys.version.split()[0]}
        if args.output:
            output=Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('x', encoding='utf-8') as handle:
                json.dump(summary, handle, indent=2); handle.write('\n')
        return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
