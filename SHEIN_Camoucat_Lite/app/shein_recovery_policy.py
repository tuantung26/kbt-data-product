"""Bound repeated page-load failures without replacing the browser profile."""
import asyncio
import json
from pathlib import Path


class RecoveryBackoff:
    def __init__(self):self.consecutive_failures=0

    def failed_load(self):
        self.consecutive_failures+=1
        return (0,5,10,20,40)[self.consecutive_failures-1] if self.consecutive_failures<=5 else 60

    def ready(self):self.consecutive_failures=0

    def should_recycle(self,threshold=0):
        return bool(threshold>0 and self.consecutive_failures>=threshold)


async def wait_with_stop(seconds,stop,sleep=asyncio.sleep):
    remaining=float(seconds)
    while remaining>0:
        if stop():return False
        interval=min(1.,remaining)
        await sleep(interval);remaining-=interval
    return not stop()


def resolve_profile_directory(run_root,row,workspace,seen=None):
    """Resolve chained resumes without changing storage or proxy assignments."""
    workspace=Path(workspace).resolve();run_root=Path(run_root).resolve()
    if not run_root.is_relative_to(workspace):raise ValueError('Run is outside this workspace')
    key=(str(run_root),row['profile']);seen=set() if seen is None else seen
    if key in seen:raise ValueError('Cyclic profile resume metadata')
    seen.add(key)
    candidates=[]
    if row.get('browser_profile_dir'):candidates.append(Path(row['browser_profile_dir']))
    candidates.append(run_root/f'profile_{row["profile"]:02}'/'chrome')
    for path in candidates:
        path=path.resolve()
        if not path.is_relative_to(workspace):raise ValueError('Profile storage is outside this workspace')
        if path.is_dir():return path
    number=row.get('resumed_from_profile')
    protocol_path=run_root/'run_protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    parent=protocol.get('arguments',{}).get('resume_from')
    if number is not None and parent:
        parent=Path(parent)
        if not parent.is_absolute():parent=workspace/parent
        rows=json.loads((parent/'results.json').read_text())
        earlier=next((r for r in rows if r['profile']==number),None)
        if earlier is not None:
            if earlier['proxy_index']!=row['proxy_index']:raise ValueError('Resume changes the proxy slot')
            return resolve_profile_directory(parent,earlier,workspace,seen)
    raise ValueError('No persistent profile directory found for '+str(key))
