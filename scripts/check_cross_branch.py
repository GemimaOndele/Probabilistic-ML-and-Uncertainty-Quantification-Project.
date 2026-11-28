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

PINS = {'probabilistic': '9c08992faec6e8851e8bb39e1f35dde8026b34c8',
        'evaluation': '379c7dd22e5ff59e9d9e538ab7e34bc007863707'}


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
        for ref in PINS.values():
            for name in git('ls-tree', '-r', '--name-only', ref, 'src', 'tests').splitlines():
                target = root/name
                if target.exists() and target.name != '__init__.py':
                    raise RuntimeError(f'Unexpected overlapping implementation: {name}')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(subprocess.check_output(['git', '-C', str(repo), 'show', f'{ref}:{name}']))
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(root), str(root/'src'))),
               'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
        # The supplementary integration case has a nonstandard filename to avoid
        # collecting it in #33 before the scientific modules have been merged.
        command = [sys.executable, '-m', 'pytest', '-q', 'tests', '-o', 'python_files=test_*.py cross_branch_check.py']
        run = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        print(run.stdout, end=''); print(run.stderr, end='', file=sys.stderr)
        summary = {'schema_version':1, 'status':'passed' if run.returncode == 0 else 'failed',
                   'scientific_results':False, 'source_revisions':PINS,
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
