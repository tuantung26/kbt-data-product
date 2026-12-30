"""Observe actual available RAM and throttle browser startup below a reserve."""
import asyncio
import json
import time
from pathlib import Path

import psutil


class ResourceMonitor:
    def __init__(self, root, reserve_gib=0):
        memory=psutil.virtual_memory()
        self.root=Path(root)
        self.reserve_gib=reserve_gib or max(4.,memory.total/(1024**3)*.1)
        self.active=set()
        self.peak_profiles=0
        self.samples=[]
        self.minimum_available=float('inf');self.peak_ram_percent=0
        self.stopped=asyncio.Event()
        self.process=psutil.Process()
        self.task=None

    def opened(self,context):
        self.active.add(context)
        context.on('close',lambda *_:self.active.discard(context))
        self.peak_profiles=max(self.peak_profiles,len(self.active))

    async def close(self,context):
        try:await context.close()
        finally:self.active.discard(context)

    async def wait_for_launch_memory(self,timeout=60):
        deadline=time.monotonic()+timeout
        while psutil.virtual_memory().available/(1024**3)<self.reserve_gib+.5:
            if time.monotonic()>deadline:
                raise RuntimeError('Browser launch skipped: available RAM stayed below reserve for 60 seconds')
            await asyncio.sleep(2)

    def sample(self):
        memory=psutil.virtual_memory()
        rss=0
        for process in [self.process,*self.process.children(recursive=True)]:
            try:rss+=process.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        item={'unix_time':time.time(),'active_profiles':len(self.active),
              'available_ram_gib':round(memory.available/(1024**3),3),
              'system_ram_percent':memory.percent,'system_cpu_percent':psutil.cpu_percent(),
              'own_process_family_rss_gib_estimate':round(rss/(1024**3),3)}
        self.samples.append(item)
        self.samples=self.samples[-120:]
        self.minimum_available=min(self.minimum_available,item['available_ram_gib'])
        self.peak_ram_percent=max(self.peak_ram_percent,item['system_ram_percent'])
        with (self.root/'resource_history.jsonl').open('a',encoding='utf-8') as fp:fp.write(json.dumps(item)+'\n')
        result={'total_ram_gib':round(memory.total/(1024**3),3),
                'reserve_ram_gib':round(self.reserve_gib,3),'peak_profiles':self.peak_profiles,
                'minimum_available_ram_gib':self.minimum_available,
                'peak_system_ram_percent':self.peak_ram_percent,
                'rss_limitation':'Process-family RSS can double-count shared pages. Available system RAM is measured separately.',
                'samples':self.samples}
        (self.root/'resource_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        return result

    async def observe(self):
        while not self.stopped.is_set():
            self.sample()
            try:await asyncio.wait_for(self.stopped.wait(),timeout=2)
            except TimeoutError:pass
        self.sample()

    def start(self):
        self.task=asyncio.create_task(self.observe())

    async def stop(self):
        self.stopped.set()
        if self.task:await self.task
