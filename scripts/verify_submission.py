"""Verify submission archive inventory and SHA-256 without extracting it."""
import argparse
import hashlib
import json
from pathlib import PurePosixPath
import re
import stat
from zipfile import ZipFile

MANIFEST = "SUBMISSION_MANIFEST.json"

def verify_submission(path, expected_commit=None):
    with ZipFile(path) as archive:
        infos = archive.infolist()
        names = [entry.filename for entry in infos]
        if len(set(names)) != len(names) or MANIFEST not in names:
            raise ValueError("duplicate entries or missing submission manifest")
        for entry in infos:
            name = entry.filename
            p = PurePosixPath(name)
            if (not name or p.is_absolute() or "\\" in name or ":" in name or
                any(part in ("", ".", "..") or part.startswith(".") for part in name.split("/")) or
                entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("unsafe archive entry: " + name)
        manifest = json.loads(archive.read(MANIFEST))
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("invalid manifest version")
        commit = manifest.get("git_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}",commit):
            raise ValueError("invalid commit identifier")
        if expected_commit is not None and commit != expected_commit:
            raise ValueError("unexpected submission commit")
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != set(names)-{MANIFEST}:
            raise ValueError("manifest and archive inventory differ")
        report = manifest.get("report")
        if not isinstance(report,str) or report not in files or not report.lower().endswith(".pdf"):
            raise ValueError("missing report PDF")
        if not archive.read(report).startswith(b"%PDF-"):
            raise ValueError("invalid PDF header")
        if manifest.get("dataset") not in ("CIFAR-10","Fashion-MNIST"):
            raise ValueError("dataset not validated in manifest")
        for name,digest in files.items():
            h=hashlib.sha256()
            with archive.open(name) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b""):
                    h.update(chunk)
            if h.hexdigest()!=digest:
                raise ValueError("SHA-256 mismatch: "+name)
    return {"status":"archive_integrity_verified","commit":commit,"files":len(files),
            "report":report,"limitations":"Does not certify authorship, PDF page count, scientific validity or submission."}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--expected-commit")
    args=parser.parse_args(argv)
    try:
        result=verify_submission(args.archive,args.expected_commit)
    except (ValueError,OSError) as exc:
        parser.exit(2,f"error: {exc}\n")
    print(json.dumps(result,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
