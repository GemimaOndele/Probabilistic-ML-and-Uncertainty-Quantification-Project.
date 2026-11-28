"""Build a reproducible submission ZIP from a clean checkout and explicit artifacts.

This command does not submit anything or certify the scientific results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

CODE_DIRS = {'src', 'scripts', 'tests', 'configs', 'docs'}
ROOT_FILES = {'README.md', 'pyproject.toml', 'requirements.txt', 'requirements-probabilistic-models.txt'}


def build_submission(repo, report, artifacts, output):
    repo = Path(repo).resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('submission requires a clean checkout')
    commit = git('rev-parse', 'HEAD')
    config = json.loads((repo/'configs/experiment.json').read_text(encoding='utf-8'))
    if config.get('dataset') not in ('CIFAR-10', 'Fashion-MNIST'):
        raise ValueError('validate the dataset and commit the configuration first')
    files = set()
    for name in git('ls-files', '-z').split('\0'):
        if name and (Path(name).parts[0] in CODE_DIRS or name in ROOT_FILES):
            files.add(Path(name))
    report = Path(report)
    if report.suffix.lower() != '.pdf':
        raise ValueError('report must be a PDF')
    for path in [report, *map(Path, artifacts)]:
        files.add(path)
    if not artifacts:
        raise ValueError('at least one explicit result/provenance artifact is required')
    payload = {}
    for path in sorted(files):
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('all input paths must be repository-relative')
        full = repo/path
        if full.is_symlink() or not full.resolve().is_relative_to(repo):
            raise ValueError(f'symlinks and paths outside repository are excluded: {path}')
        if (any(part.startswith('.') for part in path.parts)
            or full.suffix.lower() in ('.pem','.key','.pyc') or '__pycache__' in path.parts):
            raise ValueError(f'excluded submission file: {path}')
        payload[path.as_posix()] = full.read_bytes()
    if not payload[report.as_posix()].startswith(b'%PDF-'):
        raise ValueError('report does not have a PDF header')
    manifest = {'schema_version':1, 'git_commit':commit, 'dataset':config['dataset'],
                'report':report.as_posix(), 'scientific_validation':'requires_team_review',
                'files':{name:hashlib.sha256(data).hexdigest() for name,data in payload.items()}}
    payload['SUBMISSION_MANIFEST.json'] = (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive mode prevents accidental replacement. Entries use fixed metadata.
    with output.open('xb') as handle, zipfile.ZipFile(handle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(payload.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026,1,1,0,0,0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry,data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',default='.')
    parser.add_argument('--report',required=True,help='repository-relative PDF path')
    parser.add_argument('--artifact',action='append',default=[],help='repository-relative artifact, repeatable')
    parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    try:
        manifest=build_submission(args.repo,args.report,args.artifact,args.output)
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        parser.exit(2,f'error: {exc}\n')
    print(json.dumps({'output':args.output,'commit':manifest['git_commit'],'files':len(manifest['files'])}))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
