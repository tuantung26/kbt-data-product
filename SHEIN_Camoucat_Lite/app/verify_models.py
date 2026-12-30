"""Verify the exact reviewed model artifacts downloaded through Git LFS."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root):
    root=Path(root).resolve()
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    errors=[];count=0;total=0
    for record in manifest['files']:
        path=(root/record['path']).resolve()
        if not path.is_relative_to(root):
            errors.append('Invalid manifest path: '+record['path']);continue
        if not path.is_file():
            errors.append('Missing: '+record['path']);continue
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            first=stream.read(256)
            if first.startswith(b'version https://git-lfs.github.com/spec/v1'):
                errors.append('Git LFS pointer; run git lfs pull: '+record['path']);continue
            digest.update(first)
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        if path.stat().st_size!=record['bytes'] or digest.hexdigest()!=record['sha256']:
            errors.append('Size/hash mismatch: '+record['path']);continue
        count+=1;total+=record['bytes']
    return {'ok':not errors,'verified_files':count,'verified_bytes':total,'errors':errors}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',default=str(Path(__file__).resolve().parent/'models'))
    args=parser.parse_args(argv)
    result=verify(args.models)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
