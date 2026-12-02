"""Test a temporary combination of pinned source files without merging branches.

Requires local git objects for the two revisions (git fetch origin first).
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

PINS = {'probabilistic': 'd78a1e8531ca638c750c983fbed00504559a6c42',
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
    with tempfile.TemporaryDirectory(prefix='pml-cross-branch-') as temp:
        root = Path(temp)
        for folder in ('src', 'tests', 'scripts'):
            shutil.copytree(repo/folder, root/folder, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(repo/'configs', root/'configs')
        modes = {name: include_sources(repo, root, ref) for name, ref in PINS.items()}
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(root), str(root/'src'))),
               'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
        # The supplementary integration case has a nonstandard filename to avoid
        # collecting it in #33 before the scientific modules have been merged.
        command = [sys.executable, '-m', 'pytest', '-q', 'tests', '-o', 'python_files=test_*.py cross_branch_check.py']
        run = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        print(run.stdout, end=''); print(run.stderr, end='', file=sys.stderr)
        summary = {'schema_version':1, 'status':'passed' if run.returncode == 0 else 'failed',
                   'scientific_results':False, 'source_revisions':PINS, 'source_modes':modes,
                   'integration_base_commit':git('rev-parse', 'HEAD'),
                   'working_tree_dirty':bool(git('status', '--porcelain')),
                   'pytest_output':run.stdout, 'python':sys.version.split()[0]}
        if args.output:
            output=Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('x', encoding='utf-8') as handle:
                json.dump(summary, handle, indent=2); handle.write('\n')
        return run.returncode


if __name__ == '__main__':
    raise SystemExit(main())
