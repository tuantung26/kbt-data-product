"""Prove generation is not a fixed five-entry fingerprint list; no browser/network."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shein_browser_backend import native_fingerprint


async def main():
    with TemporaryDirectory(prefix='camoucat-generated-identities-') as temp:
        paths=[Path(temp)/f'profile_{i:02}/firefox' for i in range(1,13)]
        first=await asyncio.gather(*(native_fingerprint(p) for p in paths))
        hashes=[hashlib.sha256(identity.read_bytes()).hexdigest() for _,identity,_ in first]
        assert all(created for _,_,created in first)
        assert len(set(hashes))==12, 'Fresh profile identities must not come from a fixed five-entry list'
        second=await asyncio.gather(*(native_fingerprint(p) for p in paths))
        assert all(not created for _,_,created in second)
        assert [hashlib.sha256(identity.read_bytes()).hexdigest() for _,identity,_ in second]==hashes
        result={'ok':True,'new_profiles':12,'distinct_generated_identities':12,'identities_reused_on_second_open':12,
            'fixed_fingerprint_list_used':False,'browsers_opened':0,'shein_requests':0}
        output=ROOT/'outputs/assistant-checks/native-fingerprint-generation.json';output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':asyncio.run(main())
