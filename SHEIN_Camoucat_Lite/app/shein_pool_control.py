"""Keep one proxy slot per worker; replace a profile only after product access."""
import asyncio
import itertools
import json
import time
from pathlib import Path


async def maintain_workers(test, worker_count, root, target_passes=0, retry_delay=5, max_profiles=0):
    root=Path(root);sequence=itertools.count();passed=set()
    stop=lambda:(root/'STOP_POOL').exists() or (root/'TARGET_REACHED').exists()
    def log(worker,profile,event):
        with (root/'worker_events.jsonl').open('a',encoding='utf-8') as fp:
            fp.write(json.dumps({'time':time.time(),'worker':worker+1,'profile':profile+1,'event':event})+'\n')
    async def worker(slot):
        while not stop():
            profile=next(sequence)
            if max_profiles and profile>=max_profiles:return
            log(slot,profile,'allocated')
            while not stop():
                result=await test(profile,slot)
                if result.get('passed'):
                    passed.add(profile)
                    if target_passes and len(passed)>=target_passes:(root/'TARGET_REACHED').touch()
                if result.get('product_visible'):
                    log(slot,profile,'passed_replaced' if result.get('passed') else 'direct_access_replaced')
                    break
                if result.get('recycle_for_load_failure'):
                    log(slot,profile,'load_failure_replaced_not_a_pass')
                    break
                log(slot,profile,'retry_same_profile')
                await asyncio.sleep(retry_delay)
    await asyncio.gather(*(worker(slot) for slot in range(worker_count)))
