import importlib.util
import json
from pathlib import Path
import subprocess
import zipfile
import pytest

spec=importlib.util.spec_from_file_location('submission',Path(__file__).parents[1]/'scripts/build_submission.py')
submission=importlib.util.module_from_spec(spec);spec.loader.exec_module(submission)


@pytest.fixture
def repo(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    subprocess.run(['git','init','-q',str(root)],check=True)
    def commit():
        subprocess.run(['git','-C',str(root),'add','.'],check=True)
        subprocess.run(['git','-C',str(root),'-c','user.name=Test','-c','user.email=test@example.invalid',
                        'commit','-qm','fixture'],check=True)
    (root/'configs').mkdir()
    (root/'configs/experiment.json').write_text(json.dumps({'dataset':'Fashion-MNIST'}))
    (root/'report.pdf').write_bytes(b'%PDF-1.4\nsynthetic fixture only')
    (root/'result.json').write_text('{"fixture":true}')
    (root/'README.md').write_text('test')
    (root/'.env').write_text('test placeholder')
    commit()
    return root,commit


def test_archive_reproducible_and_explicit(repo,tmp_path):
    root,_=repo
    first,second=tmp_path/'a.zip',tmp_path/'b.zip'
    submission.build_submission(root,'report.pdf',['result.json'],first)
    submission.build_submission(root,'report.pdf',['result.json'],second)
    assert first.read_bytes()==second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.testzip() is None
        assert '.env' not in archive.namelist()
        assert 'result.json' in archive.namelist()
        manifest=json.loads(archive.read('SUBMISSION_MANIFEST.json'))
        assert len(manifest['files']['result.json'])==64
    with pytest.raises(FileExistsError):
        submission.build_submission(root,'report.pdf',['result.json'],first)


def test_reject_pending_dataset_and_dirty_tree(repo,tmp_path):
    root,commit=repo
    (root/'configs/experiment.json').write_text('{"dataset":null}')
    with pytest.raises(ValueError,match='clean'):
        submission.build_submission(root,'report.pdf',['result.json'],tmp_path/'x.zip')
    commit()
    with pytest.raises(ValueError,match='dataset'):
        submission.build_submission(root,'report.pdf',['result.json'],tmp_path/'x.zip')
    assert not (tmp_path/'x.zip').exists()


@pytest.mark.parametrize('artifact',['../outside.json','.env'])
def test_exclude_external_or_sensitive_paths(repo,tmp_path,artifact):
    root,_=repo
    with pytest.raises(ValueError):
        submission.build_submission(root,'report.pdf',[artifact],tmp_path/'x.zip')
    assert not (tmp_path/'x.zip').exists()


verify_spec=importlib.util.spec_from_file_location('verifier',Path(__file__).parents[1]/'scripts/verify_submission.py')
verifier=importlib.util.module_from_spec(verify_spec);verify_spec.loader.exec_module(verifier)

def test_verify_submission_and_wrong_commit(repo,tmp_path):
    root,_=repo
    target=tmp_path/'good.zip'
    manifest=submission.build_submission(root,'report.pdf',['result.json'],target)
    assert verifier.verify_submission(target,manifest['git_commit'])['files']==len(manifest['files'])
    with pytest.raises(ValueError,match='commit'):
        verifier.verify_submission(target,'0'*40)

def test_verify_reject_tampered_archive(repo,tmp_path):
    root,_=repo
    target=tmp_path/'good.zip'; bad=tmp_path/'bad.zip'
    submission.build_submission(root,'report.pdf',['result.json'],target)
    with zipfile.ZipFile(target) as source, zipfile.ZipFile(bad,'w') as dest:
        for name in source.namelist():
            dest.writestr(name,b'tampered' if name=='result.json' else source.read(name))
    with pytest.raises(ValueError,match='SHA-256'):
        verifier.verify_submission(bad)

def test_verify_reject_unlisted_entry(repo,tmp_path):
    root,_=repo
    target=tmp_path/'good.zip'
    submission.build_submission(root,'report.pdf',['result.json'],target)
    with zipfile.ZipFile(target,'a') as archive:
        archive.writestr('extra.txt','unlisted')
    with pytest.raises(ValueError,match='inventory'):
        verifier.verify_submission(target)
