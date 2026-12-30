"""Offline extension smoke: synthetic puzzles in three background Chromium tabs.

All us.shein.com requests are intercepted locally. Answers are fixture answers,
not real-model or SHEIN acceptance measurements. No screenshots are saved.
"""
import asyncio
import argparse
import json
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shein_assistant_service import AssistantServer, validate_snapshot
from tools.package_assistant import build
from playwright.async_api import async_playwright


HTML = r'''<!doctype html><meta charset="utf-8"><style>body{margin:0;background:#555;color:white;font:16px sans-serif}.box{margin:40px auto;background:white;color:black;width:330px;padding:20px}.ck-canvas{width:286px;height:286px;display:block}.ck-legend-canvas{width:144px;height:30px;display:block;margin:10px}</style>
<div class=box><p>Please click the similar icons in the image from left to right in sequence</p><canvas class=ck-legend-canvas width=144 height=30></canvas><canvas class=ck-canvas width=286 height=286></canvas></div>
<script>
const points=[[50,50],[200,60],[80,200],[220,230]];window.fixtureClicks=[];window.fixtureDone=false;
window.fixtureRound=0;
const body=document.querySelector('.ck-canvas');const ctx=body.getContext('2d');ctx.fillStyle='#172a49';ctx.fillRect(0,0,286,286);
points.forEach(([x,y],i)=>{ctx.fillStyle=['cyan','orange','lime','pink'][i];ctx.fillRect(x-12,y-12,24,24);});
const hint=document.querySelector('.ck-legend-canvas').getContext('2d');hint.fillStyle='white';hint.fillRect(0,0,144,30);hint.fillStyle='black';for(let i=0;i<4;i++)hint.fillRect(i*35+4,4,20,20);
body.addEventListener('click',async e=>{const b=body.getBoundingClientRect();const i=window.fixtureClicks.length;window.fixtureClicks.push({x:e.clientX-b.x,y:e.clientY-b.y,trusted:e.isTrusted});
if(i>=4||Math.abs(e.clientX-b.x-points[i][0])>1||Math.abs(e.clientY-b.y-points[i][1])>1)return;
if(i===0)await fetch('/risk/verify/identity/validation/check?fixture=initialization',{method:'POST'});
if(window.fixtureClicks.length===4){const reply=await(await fetch('/risk/verify/identity/validation/check?fixture=answer'+(location.pathname.endsWith('-p-1.html')?'&slow=1':'')+(location.pathname.endsWith('-p-2.html')?'&reject-fixture=1':''),{method:'POST'})).json();
if(reply.code===9001){window.fixtureClicks=[];window.fixtureRound++;document.querySelector('p').textContent+=' round '+window.fixtureRound;ctx.fillStyle=['#203d5c','#193b55','#2b355a'][window.fixtureRound%3];ctx.fillRect(0,0,286,286);points.forEach(([x,y],i)=>{ctx.fillStyle=['cyan','orange','lime','pink'][i];ctx.fillRect(x-12,y-12,24,24);});return;}
document.querySelector('.box').remove();window.fixtureDone=true;window.fixtureDoneAt=Date.now();document.body.append('Fixture complete');}});
</script>'''

GRID_HTML = r'''<!doctype html><meta charset="utf-8"><style>body{background:#555;font:16px sans-serif}.box{margin:35px auto;padding:18px;background:white;width:320px}.ref{width:48px;height:48px;margin-left:100px}.ck-grid{display:grid;grid-template-columns:repeat(3,94px);gap:12px}.ck-grid img{width:94px;height:94px}</style>
<div class=box><p>Select the 3 images containing the reference</p><img class=ref><div class=ck-grid></div></div>
<script>
window.fixtureDone=false;window.fixtureClicks=[];const chosen=[2,7,9];
function artwork(i){const c=document.createElement('canvas');c.width=c.height=94;const x=c.getContext('2d');x.fillStyle=`hsl(${i*31},70%,60%)`;x.fillRect(0,0,94,94);x.fillStyle='black';x.font='35px sans-serif';x.fillText(String(i),12,55);return c.toDataURL();}
document.querySelector('.ref').src=artwork(20);
for(let i=1;i<=9;i++){const im=document.createElement('img');im.src=artwork(i);document.querySelector('.ck-grid').append(im);im.addEventListener('click',async e=>{
window.fixtureClicks.push({tile:i,trusted:e.isTrusted});if(!chosen.includes(i))return;
im.src=artwork(i+100);await im.decode();await fetch('/risk/verify/single/check',{method:'POST'});
if(window.fixtureClicks.length===1)await fetch('/risk/verify/identity/validation/check?fixture=initialization',{method:'POST'});
if(window.fixtureClicks.length===3){await fetch('/risk/verify/identity/validation/check?fixture=answer',{method:'POST'});document.querySelector('.box').remove();window.fixtureDone=true;window.fixtureDoneAt=Date.now();}
});}
window.fixtureAdvance=()=>{document.querySelector('p').textContent+=' updated';document.querySelector('.ck-grid img').src=artwork(50);};
window.fixtureShift=()=>{const spacer=document.createElement('div');spacer.style.height='25px';document.querySelector('.box').before(spacer);};
if(location.pathname.includes('retry-case'))document.querySelector('p').textContent+=' retry-case';
</script>'''


class FixtureWorker:
    def __init__(self): self.calls = 0;self.failures=[];self.retry_calls=0
    def process(self, body):
        try:snap, _ = validate_snapshot(body)
        except ValueError as error:
            import base64,io
            from PIL import Image
            with Image.open(io.BytesIO(base64.b64decode(body['png']))) as image:
                self.failures.append({'error':str(error),'png_size':image.size,'viewport':body.get('viewport')})
            raise
        self.calls += 1
        if 'retry-case' in snap['state']['instruction']:
            self.retry_calls+=1
            if self.retry_calls==1:return {'status':'needs_review','kind':snap['state']['kind'],'points':[],'image_saved':False}
        if snap['state']['kind'] == 'reference_grid':
            return {'status': 'answer', 'kind': 'reference_grid', 'model': 'offline_fixture_only',
                    'points': [{'x': snap['state']['tiles'][i-1]['x']+47, 'y': snap['state']['tiles'][i-1]['y']+47, 'tile':i} for i in [2,7,9]],
                    'image_saved': False}
        box = snap['state']['image']
        return {'status': 'answer', 'kind': 'ordered_icons', 'model': 'offline_fixture_only',
                'points': [{'x': box['x'] + x, 'y': box['y'] + y} for x, y in [(50, 50), (200, 60), (80, 200), (220, 230)]],
                'image_saved': False}


async def smoke(tab_count=5):
    worker = FixtureWorker()
    token = secrets.token_urlsafe(32)
    server = AssistantServer({'port': 0, 'token': token}, worker)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    result = {'test': 'offline_fixture_only', 'tabs':tab_count,'real_shein_requests': 0, 'screenshots_saved': 0}
    try:
        with TemporaryDirectory(prefix='shein-extension-smoke-') as temp:
            folder = Path(temp); config = folder / 'config.json'
            config.write_text(json.dumps({'port': server.server_address[1], 'token': token}))
            kit = build(folder / 'kit', config)
            extension = folder / 'kit/extension'
            errors = []
            rejected_answers=0
            async with async_playwright() as p:
                context = await p.chromium.launch_persistent_context(str(folder / 'profile'), channel='chromium', headless=True,
                    viewport={'width': 1000, 'height': 800}, device_scale_factor=1.25,
                    args=[f'--disable-extensions-except={extension}', f'--load-extension={extension}'])
                context.on('weberror', lambda event: errors.append(str(event.error)[:200].replace(token, '<token>')))
                try:
                    async def route(request):
                        nonlocal rejected_answers
                        if '/risk/verify/' in request.request.url:
                            if 'slow=1' in request.request.url:await asyncio.sleep(6)
                            if 'reject-fixture=1' in request.request.url and rejected_answers<3:
                                rejected_answers+=1
                                await request.fulfill(status=200,content_type='application/json',body='{"code":9001,"successful":false}');return
                            await request.fulfill(status=200, content_type='application/json', body='{"code":0,"successful":true}')
                        else:
                            await request.fulfill(status=200, content_type='text/html', body=GRID_HTML if 'grid-fixture' in request.request.url else HTML)
                    await context.route('https://us.shein.com/**', route)
                    service = context.service_workers[0] if context.service_workers else await context.wait_for_event('serviceworker', timeout=20000)
                    extension_id = service.url.split('/')[2]
                    pages = []
                    for i in range(tab_count):
                        page = await context.new_page()
                        pages.append(page)
                    await asyncio.gather(*(page.goto(f'https://us.shein.com/{"grid-fixture-retry-case" if i==tab_count-1 else "grid-fixture" if i >= 3 else "fixture"}-p-{i+1}.html') for i,page in enumerate(pages)))
                    panel = await context.new_page()
                    await panel.goto(f'chrome-extension://{extension_id}/popup.html')
                    deadline = time.monotonic() + 90
                    retry_advanced_at=None;geometry_shifted_at=None;retry_tab_id=None;max_active=0
                    while time.monotonic() < deadline:
                        done = [await page.evaluate('window.fixtureDone === true') for page in pages]
                        observed=await service.evaluate("async ()=>(await chrome.storage.session.get('assistantStatus')).assistantStatus||{}")
                        max_active=max(max_active,observed.get('active',0))
                        if retry_advanced_at is None and any(c.get('error')=='MODEL_UNCERTAIN' for c in observed.get('history',[])):
                            if geometry_shifted_at is None:
                                retry_tab_id=next(c['id'] for c in observed['history'] if c.get('error')=='MODEL_UNCERTAIN')
                                await pages[-1].evaluate('window.fixtureShift()');geometry_shifted_at=time.time()
                            elif time.time()-geometry_shifted_at>=2.5:
                                geometry_cycles=[c for c in observed.get('history',[]) if c['id']==retry_tab_id]
                                result['geometry_only_extra_cycles']=len(geometry_cycles)-1
                                assert len(geometry_cycles)==1, 'Moving the same image must not bypass its retry cooldown'
                                await pages[-1].evaluate('window.fixtureAdvance()');retry_advanced_at=time.time()*1000
                        if all(done): break
                        await asyncio.sleep(.5)
                    await asyncio.sleep(1)
                    observed=await service.evaluate("async ()=>(await chrome.storage.session.get('assistantStatus')).assistantStatus||{}")
                    records = [await page.evaluate('({done:window.fixtureDone,doneAt:window.fixtureDoneAt,clicks:window.fixtureClicks})') for page in pages]
                    native_tabs = await panel.evaluate("chrome.tabs.query({url:'https://us.shein.com/*'}).then(t=>t.map(x=>({id:x.id,active:x.active})))")
                    status = await panel.evaluate("chrome.runtime.sendMessage({type:'STATUS'})")
                    history=observed.get('history',[])
                    result.update(records=records, inference_calls=worker.calls, snapshot_failures=worker.failures, native_tabs=native_tabs, status=status, history=history,max_active=max_active,errors=errors)
                    assert all(row['done'] for row in records), 'Some background fixture tabs did not finish'
                    assert all(len(row['clicks']) == (4 if i<3 else 3) and all(c['trusted'] for c in row['clicks']) for i,row in enumerate(records))
                    assert all(not tab['active'] for tab in native_tabs), 'Fixture tabs should not be selected'
                    assert sum(tab['status']=='Đã xác minh' for tab in status['tabs']) == tab_count
                    assert worker.calls == tab_count+4, 'Three rejected rounds and one uncertain round add exactly four inference calls'
                    assert rejected_answers==3
                    assert status['fingerprint']['profile'].get('reason')=='repeated_9001','Three real fixture rejections must cause one profile rotation'
                    result['automatic_rejection_rotations']=status['fingerprint']['profile']['generation']-1
                    assert max_active>2, 'Waiting for a slow tab must not occupy all driver slots'
                    assert records[0]['doneAt']>min(r['doneAt'] for r in records[1:])+3000, 'Other tabs must finish while the first server reply waits'
                    assert retry_advanced_at is not None
                    result['new_challenge_retry_seconds']=(records[-1]['doneAt']-retry_advanced_at)/1000
                    assert result['new_challenge_retry_seconds']<15, 'New puzzle must not wait for the old 30s cooldown'
                    assert sum(len(c.get('unattributedChecks',[])) for c in history)>=tab_count, 'Each initialization response must be tracked separately'
                    assert all(e.get('answerSubmission') is True for c in history for e in c.get('finalChecks',[]))
                    await panel.evaluate("chrome.runtime.sendMessage({type:'RETRY'})")
                    retry_deadline = time.monotonic() + 8
                    while time.monotonic() < retry_deadline:
                        retried = await panel.evaluate("chrome.runtime.sendMessage({type:'STATUS'})")
                        if retried['active'] == 0 and retried['queued'] == 0 and len(retried['tabs']) == tab_count:
                            break
                        await asyncio.sleep(.2)
                    result['after_retry_without_captcha'] = retried
                    assert all(tab['status']=='Không có CAPTCHA' for tab in retried['tabs'])
                    assert len({tab['id'] for tab in retried['tabs']}) == tab_count
                    assert worker.calls == tab_count+4, 'Ready pages must not trigger more model inference'
                    result['ok'] = True
                finally:
                    await context.close()
    except Exception as error:
        result.update(ok=False, failure=str(error)[:300])
    finally:
        server.shutdown(); server.server_close(); thread.join()
        out = ROOT / 'outputs/assistant-checks'
        out.mkdir(parents=True, exist_ok=True)
        (out / f'browser-smoke-{tab_count}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','native_tabs','status','history','after_retry_without_captcha')}, ensure_ascii=True), flush=True)
    if not result.get('ok'): raise SystemExit(1)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tabs',type=int,choices=(5,20),default=5)
    args=parser.parse_args()
    asyncio.run(smoke(args.tabs))
