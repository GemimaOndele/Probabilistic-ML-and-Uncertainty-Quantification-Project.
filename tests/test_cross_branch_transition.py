"""Regression tests for the CI before and after integrating permanent branches."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import pytest

spec=importlib.util.spec_from_file_location('cross_check',Path(__file__).parents[1]/'scripts/check_cross_branch.py')
cross=importlib.util.module_from_spec(spec); spec.loader.exec_module(cross)

def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()

@pytest.fixture
def history(tmp_path):
    repo=tmp_path/'repo'; repo.mkdir()
    git(repo,'init','-q')
    git(repo,'config','user.name','Test')
    git(repo,'config','user.email','test@example.invalid')
    (repo/'src').mkdir(); (repo/'src/__init__.py').write_text('')
    git(repo,'add','.'); git(repo,'commit','-qm','base')
    base=git(repo,'rev-parse','HEAD')
    git(repo,'checkout','-qb','science')
    (repo/'src/model.py').write_text('v = 1\n')
    git(repo,'add','.'); git(repo,'commit','-qm','science')
    pin=git(repo,'rev-parse','HEAD')
    git(repo,'checkout','-qb','integration',base)
    return repo,pin

def copy_sources(repo,tmp_path):
    root=tmp_path/'overlay';root.mkdir()
    shutil.copytree(repo/'src',root/'src')
    return root

def test_pending_pin_is_overlaid(history,tmp_path):
    repo,pin=history; root=copy_sources(repo,tmp_path)
    assert cross.include_sources(repo,root,pin)=='pinned_overlay'
    assert (root/'src/model.py').read_text()=='v = 1\n'
    assert not (repo/'src/model.py').exists()

def test_integrated_pin_does_not_replace_later_code(history,tmp_path):
    repo,pin=history
    git(repo,'merge','--no-ff','--no-edit','science')
    (repo/'src/model.py').write_text('v = 2\n')
    git(repo,'add','.'); git(repo,'commit','-qm','integrated correction')
    root=copy_sources(repo,tmp_path)
    assert cross.include_sources(repo,root,pin)=='integrated_checkout'
    assert (root/'src/model.py').read_text()=='v = 2\n'

def test_pending_conflict_fails_explicitly(history,tmp_path):
    repo,pin=history; root=copy_sources(repo,tmp_path)
    (root/'src/model.py').write_text('incompatible = True\n')
    with pytest.raises(RuntimeError,match='overlapping'):
        cross.include_sources(repo,root,pin)

def test_unknown_pin_is_not_treated_as_pending(history):
    repo,_=history
    with pytest.raises(RuntimeError,match='ancestry'):
        cross.is_integrated(repo,'0'*40)


def test_pending_pin_includes_scripts_imported_by_tests(history,tmp_path):
    repo,pin=history
    git(repo,'checkout','science')
    (repo/'scripts').mkdir()
    (repo/'scripts/science_cli.py').write_text('value = 42\n')
    git(repo,'add','.'); git(repo,'commit','-qm','science scripts')
    pin=git(repo,'rev-parse','HEAD')
    git(repo,'checkout','integration')
    root=copy_sources(repo,tmp_path)
    assert cross.include_sources(repo,root,pin)=='pinned_overlay'
    assert (root/'scripts/science_cli.py').read_text()=='value = 42\n'


def test_two_pending_pins_share_identical_module_without_overwriting(history,tmp_path):
    repo,first=history
    git(repo,'checkout','science')
    git(repo,'checkout','-qb','second')
    (repo/'src/other.py').write_text('v = 2\n')
    git(repo,'add','.'); git(repo,'commit','-qm','second sources')
    second=git(repo,'rev-parse','HEAD')
    git(repo,'checkout','integration')
    root=copy_sources(repo,tmp_path)
    assert cross.include_sources(repo,root,first)=='pinned_overlay'
    assert cross.include_sources(repo,root,second)=='pinned_overlay'
    assert (root/'src/model.py').read_text()=='v = 1\n'
    assert (root/'src/other.py').read_text()=='v = 2\n'
    (root/'src/model.py').write_text('conflict = True\n')
    with pytest.raises(RuntimeError,match='overlapping'):
        cross.include_sources(repo,root,second)
