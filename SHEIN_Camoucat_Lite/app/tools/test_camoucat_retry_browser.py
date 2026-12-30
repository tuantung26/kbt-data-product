"""Native-browser fixture proving failed answers reload the same existing tab."""
import asyncio
import json
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from playwright.async_api import async_playwright
from shein_assistant_service import AssistantServer
from shein_browser_backend import launch_context,add_ui_init_script,ui_evaluate
from tools.camoucat_native_trial import NativeTrial,HOOK,STATE
from tools.test_assistant_browser import FixtureWorker

HTML=r'''<!doctype html><meta charset="utf-8"><style>body{background:#555;font:16px sans-serif}.box{margin:40px auto;padding:20px;width:330px;background:white}.ck-canvas{display:block;width:286px;height:286px}.ck-legend-canvas{width:144px;height:30px}</style>
<div class=box><p>Please click the similar icons in the image from left to right in sequence</p><canvas class=ck-legend-canvas width=144 height=30></canvas><canvas class=ck-canvas width=286 height=286></canvas></div>
<script>
window.fixtureClicks=[];const points=[[50,50],[200,60],[80,200],[220,230]];
const c=document.querySelector('.ck-canvas'),x=c.getContext('2d');x.fillStyle='#172a49';x.fillRect(0,0,286,286);points.forEach(([a,b],i)=>{x.fillStyle=['cyan','orange','lime','pink'][i];x.fillRect(a-12,b-12,24,24);});
const h=document.querySelector('.ck-legend-canvas').getContext('2d');h.fillStyle='white';h.fillRect(0,0,144,30);h.fillStyle='black';for(let i=0;i<4;i++)h.fillRect(i*35+4,4,20,20);
c.onclick=async e=>{const b=c.getBoundingClientRect(),i=window.fixtureClicks.length;window.fixtureClicks.push({x:e.clientX-b.x,y:e.clientY-b.y,trusted:e.isTrusted});
if(i>=4||Math.abs(e.clientX-b.x-points[i][0])>1||Math.abs(e.clientY-b.y-points[i][1])>1)return;
if(i===3){const result=await(await fetch('/risk/verify/identity/validation/check',{method:'POST'})).json();
if(result.code===0){document.querySelector('.box').remove();const price=document.createElement('p');price.id='productMainPriceId';price.textContent='$1.00';document.body.append(price);const ld=document.createElement('script');ld.type='application/ld+json';ld.textContent='{"@type":"Product","name":"fixture"}';document.body.append(ld);}}};
</script>'''


async def main():
    result={'test':'camoucat_same_tab_retry_fixture','real_shein_requests':0,'captcha_images_saved':0}
    worker=FixtureWorker();token=secrets.token_urlsafe(32)
    server=AssistantServer({'port':0,'token':token},worker)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with TemporaryDirectory(prefix='camoucat-retry-fixture-') as temp:
            temp=Path(temp);config=temp/'model.json';config.write_text(json.dumps({'port':server.server_address[1],'token':token}))
            selection=temp/'selection.json';selection.write_text(json.dumps({'profile_plan':[{'profile':1,'proxy_slot':1,'goods_id':'1','url':'https://us.shein.com/fixture-p-1.html'}]}))
            proxy_config=ROOT.parent/'.shein-secrets.json';entry=json.loads(proxy_config.read_text(encoding='utf-8-sig'))['proxies'][0]
            host,port,user,password=entry.strip().split(':',3)
            args=SimpleNamespace(output=str(temp/'trial'),model_config=str(config),proxy_config=str(proxy_config),selection=str(selection),profiles=1,seconds=45,headless=True,profile_root=str(temp/'profiles'))
            trial=NativeTrial(args);page_requests=0;submissions=0
            async with async_playwright() as p:
                context=await launch_context(p,'camoucat',temp/'profiles/profile_01/firefox',{'server':f'http://{host}:{port}','username':user,'password':password},headless=True)
                try:
                    async def route(route):
                        nonlocal page_requests,submissions
                        if '/risk/verify/' in route.request.url:
                            submissions+=1
                            await route.fulfill(status=200,content_type='application/json',body=json.dumps({'code':9001 if submissions==1 else 0,'successful':submissions!=1}))
                        else:
                            page_requests+=1;await route.fulfill(status=200,content_type='text/html',body=HTML)
                    await context.route('https://us.shein.com/**',route)
                    await add_ui_init_script(context,'window.__sheinTrialRead='+STATE+';'+HOOK,'camoucat')
                    page=context.pages[0] if context.pages else await context.new_page();page._shein_browser_backend='camoucat'
                    await trial.worker(p,trial.plans[0],reuse_context=context)
                    row=trial.rows[1]
                    assert row['status']=='READY_AFTER_CAPTCHA',row['status']
                    assert page_requests==2 and submissions==2,'Exactly one reload after the failed puzzle is required'
                    assert len(context.pages)==1 and context.pages[0] is page,'Must keep the same browser tab'
                    assert [c.get('outcome') for c in row['cycles']]==['SERVER_REJECTED','SERVER_ACCEPTED']
                    assert all(c['trusted_and_within_one_css_pixel'] for cycle in row['cycles'] for c in cycle['clicks'])
                    result.update(ok=True,page_loads=page_requests,answer_submissions=submissions,refreshes=row['refreshes'],
                        same_tab=True,profile_restarted=False,outcomes=[c['outcome'] for c in row['cycles']],
                        click_coordinates_verified=True,model_calls=worker.calls)
                finally:await context.close()
    except Exception as error:result.update(ok=False,error_type=type(error).__name__,error=str(error)[:250])
    finally:server.shutdown();server.server_close();thread.join()
    output=ROOT/'outputs/assistant-checks/camoucat-retry-browser.json';output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True),flush=True)
    if not result.get('ok'):raise SystemExit(1)


if __name__=='__main__':asyncio.run(main())
