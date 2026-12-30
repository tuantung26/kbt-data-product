"""Authorized live trial: twenty Chromium profiles, one product and proxy each.

The installed extension alone recognizes and answers challenges. This runner
launches owned test profiles, opens the selected products, and reads outcomes.
It saves timing/status metadata only, never challenge screenshots or payloads.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
import html
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlparse
import urllib.request
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from playwright.async_api import async_playwright
from tools.package_assistant import state_expression


def now():return datetime.now(timezone.utc).isoformat()


def save(path,value):
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(5):
        try:os.replace(temporary,path);return
        except PermissionError:time.sleep(.05*(attempt+1))
    # A locked dashboard must not end all twenty browser workers.
    temporary.rename(path.with_name(path.stem+'.latest-'+uuid.uuid4().hex+path.suffix))


def error_code(error):
    message=str(error)
    network=re.search(r'net::(ERR_[A-Z_]+)',message)
    if network:return network.group(1)
    for code in ('ERR_PROXY_CONNECTION_FAILED','ERR_TUNNEL_CONNECTION_FAILED','ERR_INVALID_AUTH_CREDENTIALS',
                 'ERR_PROXY_AUTH_UNSUPPORTED','ERR_CONNECTION_TIMED_OUT','ERR_CONNECTION_RESET',
                 'ERR_NAME_NOT_RESOLVED','ERR_CONNECTION_CLOSED','ERR_TOO_MANY_RETRIES'):
        if code in message:return code
    return type(error).__name__


class LiveTrial:
    def __init__(self,args):
        self.args=args;self.output=Path(args.output).resolve()
        self.selection=json.loads((self.output/'selection.json').read_text(encoding='utf-8'))
        if len(self.selection['profile_plan'])!=20:raise ValueError('Expected exactly twenty profiles')
        if (self.output/'live-process.json').exists():raise ValueError('Trial directory already used')
        self.config=json.loads((self.output/'private.assistant.local.json').read_text(encoding='utf-8'))
        launch=json.loads((self.output/'live-launch.json').read_text(encoding='utf-8'))
        self.extension=Path(launch['extension_dir']);self.expression=state_expression()
        self.extension_version=json.loads((self.extension/'manifest.json').read_text(encoding='utf-8'))['version']
        self.profile_root=Path(args.profile_root).resolve() if args.profile_root else self.output/'profiles'
        self.proxies=json.loads(Path(args.proxy_config).read_text(encoding='utf-8-sig'))['proxies']
        if len(self.proxies)<20:raise ValueError('Twenty fixed proxy assignments are required')
        self.launch_slots=asyncio.Semaphore(3);self.nav_lock=asyncio.Lock();self.next_navigation=0
        self.contexts={};self.pages={};self.workers={};self.records={};self.started=time.monotonic();self.done=False
        for plan in self.selection['profile_plan']:
            self.workers[plan['profile']]={'profile':plan['profile'],'proxy_slot':plan['proxy_slot'],
                'goods_id':plan['goods_id'],'status':'WAITING_TO_START','captcha_seen':False}

    def stop(self):return (self.output/'STOP_TRIAL').exists() or (self.output/'CLOSE_PROFILES').exists()

    def log(self,event,**fields):
        row={'at':now(),'event':event,**fields}
        with (self.output/'live-events.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,ensure_ascii=True)+'\n')
        print(json.dumps(row,ensure_ascii=True),flush=True)

    def health(self):
        request=urllib.request.Request(f"http://127.0.0.1:{self.config['port']}/health",headers={'Authorization':'Bearer '+self.config['token']})
        with urllib.request.urlopen(request,timeout=5) as response:return json.load(response)

    async def wait_model(self):
        deadline=time.monotonic()+150
        while time.monotonic()<deadline and not self.stop():
            try:
                health=await asyncio.to_thread(self.health)
                if health.get('ready'):
                    save(self.output/'model-ready.json',{k:health[k] for k in ('version','ready','max_inference','max_pending','metrics')})
                    self.log('MODEL_READY',max_inference=health['max_inference'],max_pending=health['max_pending']);return
            except Exception:pass
            await asyncio.sleep(1)
        raise RuntimeError('Local model service was not ready before the trial')

    async def navigation_turn(self):
        async with self.nav_lock:
            wait=max(0,self.next_navigation-time.monotonic())
            if wait:await asyncio.sleep(wait)
            self.next_navigation=time.monotonic()+3

    async def extension_state(self,worker):
        return await worker.evaluate("async () => (await chrome.storage.session.get('assistantStatus')).assistantStatus || null")

    async def observe(self,page):
        return await page.evaluate('''() => {
          const state=('''+self.expression+''')();
          const price=document.querySelector('#productMainPriceId');
          const product=!!price&&price.getClientRects().length>0&&[...document.querySelectorAll('script[type="application/ld+json"]')].some(e=>/"@type"\\s*:\\s*"Product(?:Group)?"/.test(e.textContent));
          const oops=[...document.images].some(e=>e.getClientRects().length&&/error_img-071b96b14b/.test(e.src));
          return {kind:state.kind,human:state.human,loaded:state.loaded,timeout:state.timeout,feedback:state.feedback,product,oops};
        }''')

    async def worker(self,playwright,plan):
        slot=plan['profile'];row=self.workers[slot];context=None;history={};http_status=None;navigation_error=None
        opened=time.monotonic();row['started_at']=now()
        try:
            entry=self.proxies[plan['proxy_slot']-1]
            host,port,username,password=entry.strip().split(':',3)
            proxy={'server':f'http://{host}:{port}','username':username,'password':password,'bypass':'127.0.0.1,localhost'}
            profile=self.profile_root/f'profile_{slot:02}'
            async with self.launch_slots:
                if self.stop():return
                row['status']='OPENING_PROFILE';self.export()
                context=await playwright.chromium.launch_persistent_context(str(profile),channel='chromium',headless=False,
                    proxy=proxy,viewport={'width':1200,'height':900},
                    ignore_default_args=['--enable-automation'],
                    args=[f'--disable-extensions-except={self.extension}',f'--load-extension={self.extension}',
                          '--no-first-run','--no-default-browser-check',f'--window-position={20+(slot-1)%5*100},{20+(slot-1)//5*65}'])
                self.contexts[slot]=context
                page=context.pages[0] if context.pages else await context.new_page();self.pages[slot]=page
                await page.goto('about:blank')
                await page.set_content(f'<!doctype html><meta charset="utf-8"><title>Profile {slot} — extension trial</title><style>body{{font:22px system-ui;padding:45px;background:#eef3f8;color:#183650}}</style><h1>Profile {slot}/20</h1><p>Extension {self.extension_version} · Proxy slot {slot}</p><p>Đang chuẩn bị fingerprint rồi mới mở sản phẩm.</p>')
                worker=context.service_workers[0] if context.service_workers else await context.wait_for_event('serviceworker',timeout=20000)
                manifest=await worker.evaluate('chrome.runtime.getManifest()')
                if manifest.get('version')!=self.extension_version:raise RuntimeError('EXTENSION_VERSION_MISMATCH')
                tabs=await worker.evaluate('chrome.tabs.query({}).then(t=>t.sort((a,b)=>a.index-b.index).map(t=>({id:t.id,index:t.index})))')
                if len(tabs)!=1:raise RuntimeError('TRIAL_EXPECTED_ONE_TAB')
                row['tab_id']=tabs[0]['id']
                row['fingerprint_before']=await page.evaluate('() => ({hardwareConcurrency:navigator.hardwareConcurrency,timezone:Intl.DateTimeFormat().resolvedOptions().timeZone,language:navigator.language,screenWidth:screen.width,screenHeight:screen.height,webdriver:navigator.webdriver})')
                for _ in range(100):
                    if await worker.evaluate('!!globalThis.sheinAssistantControl'):break
                    await asyncio.sleep(.05)
                prepared=await worker.evaluate('async a=>globalThis.sheinAssistantControl.prepareForShein(a.id,a.url,a.preset)',{'id':row['tab_id'],'url':plan['url'],'preset':slot-1})
                row['fingerprint_prepared']=prepared['tab']['applied']
                row['fingerprint_changed']=prepared['tab']['changed']
                row['fingerprint_profile']=prepared['profile']
                row['fingerprint_pre_navigation']=prepared['tab']['observed']
                row['fingerprint_capabilities']=prepared['tab']['capabilities']
                row['extension_loaded']=True;row['extension_version']=manifest['version'];row['status']='WAITING_NAVIGATION_TURN'
                self.log('PROFILE_READY',profile=slot,proxy_slot=slot,extension_version=manifest['version'],fingerprint_applied=row['fingerprint_prepared'],fingerprint_changed=row['fingerprint_changed'])
            await self.navigation_turn()
            if self.stop():return
            row['status']='LOADING_PRODUCT';row['navigation_started_at']=now();row['url']=plan['url'];self.export()
            self.log('PRODUCT_OPENED',profile=slot,goods_id=plan['goods_id'])
            for attempt in range(2):
                try:
                    response=await page.goto(plan['url'],wait_until='domcontentloaded',timeout=45000)
                    http_status=response.status if response else None
                    break
                except Exception as error:
                    navigation_error=error_code(error)
                    row['navigation_attempts']=attempt+1
                    if attempt==0 and navigation_error in ('ERR_TUNNEL_CONNECTION_FAILED','ERR_INVALID_AUTH_CREDENTIALS','ERR_CONNECTION_RESET','ERR_CONNECTION_CLOSED'):
                        await asyncio.sleep(2);continue
                    if navigation_error not in ('TimeoutError','Error','ERR_ABORTED'):row['status']='PROXY_OR_NETWORK_ERROR';row['error']=navigation_error;return
            row['http_status']=http_status
            deadline=time.monotonic()+self.args.seconds;stable_product=0;timeout_reloads=0;login_since=None;fingerprint_checked_generation=0
            while time.monotonic()<deadline and not self.stop():
                if page.is_closed():row['status']='BROWSER_CLOSED';break
                parsed=urlparse(page.url)
                row['current_path']=parsed.path
                if parsed.path.rstrip('/').lower()=='/user/auth/login':
                    login_since=login_since or time.monotonic();row['login_seen']=True;row['status']='WAITING_LOGIN_RECOVERY'
                    if time.monotonic()-login_since>=40:row['status']='LOGIN_REQUIRED';break
                    await asyncio.sleep(.5);continue
                login_since=None
                try:
                    state=await self.observe(page)
                    extension=await self.extension_state(worker)
                except Exception as error:
                    row['last_observation_error']=error_code(error);await asyncio.sleep(.7);continue
                row.update(challenge_kind=state['kind'],extension_active=(extension or {}).get('active',0),extension_queued=(extension or {}).get('queued',0))
                row['fingerprint_current_profile']=(extension or {}).get('fingerprint',{}).get('profile')
                profile_now=row.get('fingerprint_current_profile') or row['fingerprint_profile']
                row['fingerprint_rotation_count']=profile_now['generation']-row['fingerprint_profile']['generation']
                if fingerprint_checked_generation!=profile_now['generation'] and parsed.hostname=='us.shein.com':
                    try:
                        actual=await page.evaluate('() => ({hardwareConcurrency:navigator.hardwareConcurrency,timezone:Intl.DateTimeFormat().resolvedOptions().timeZone,language:navigator.language,screenWidth:screen.width,screenHeight:screen.height,webdriver:navigator.webdriver})')
                    except Exception as error:
                        row['last_observation_error']=error_code(error);await asyncio.sleep(.3);continue
                    row['fingerprint_observed_on_shein']=actual
                    row['fingerprint_verified_on_shein']=actual['hardwareConcurrency']==profile_now['hardwareConcurrency'] and actual['timezone']==profile_now['timezone']
                    row['fingerprint_observed_hash']=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
                    if row['fingerprint_verified_on_shein']:
                        fingerprint_checked_generation=profile_now['generation']
                        row.setdefault('fingerprint_first_observed_hash',row['fingerprint_observed_hash'])
                if state['kind']!='none' or state['human'] or parsed.path.startswith('/risk/'):
                    row['captcha_seen']=True
                for cycle in (extension or {}).get('history',[]):
                    if cycle.get('id')!=row['tab_id']:continue
                    key=(cycle.get('id'),cycle.get('at'),cycle.get('status'),cycle.get('error'))
                    history[key]=cycle
                row['extension_history']=list(history.values())
                row['extension_last_status']=(extension or {}).get('tabs',[])
                finals=[event for cycle in history.values() for event in cycle.get('finalChecks',[])]
                row['final_checks']=len(finals)
                row['final_accepts']=sum(str(e.get('code'))=='0' and e.get('successful') is True and e.get('answerSubmission') is True for e in finals)
                row['verified_cycles']=sum(c.get('status')=='Đã xác minh' for c in history.values())
                row['final_codes']=dict(Counter(str(event.get('code')) for event in finals))
                if state['oops'] and not state['product']:row['status']='UNAVAILABLE_PAGE';break
                if state['timeout'] and not (extension or {}).get('active') and timeout_reloads<1:
                    timeout_reloads+=1;row['access_timeout_reload_count']=timeout_reloads
                    with suppress(Exception):await page.reload(wait_until='domcontentloaded',timeout=45000)
                    await asyncio.sleep(.5);continue
                expected=bool(re.search(r'-p-'+re.escape(plan['goods_id'])+r'\.html',parsed.path))
                ready=state['product'] and state['kind']=='none' and not state['human'] and not state['feedback'] and not parsed.path.startswith('/risk/') and expected
                stable_product=stable_product+1 if ready else 0
                if stable_product>=3:
                    if row['captcha_seen']:
                        row['status']='READY_AFTER_CAPTCHA' if row['final_accepts'] else 'READY_WITHOUT_ATTRIBUTED_FINAL'
                    else:row['status']='READY_DIRECT'
                    break
                if http_status in (403,429) and time.monotonic()-opened>15 and not row['captcha_seen']:
                    row['status']='HTTP_ACCESS_BLOCKED';break
                row['status']='CAPTCHA_IN_PROGRESS' if row['captcha_seen'] else 'WAITING_PRODUCT_RENDER'
                await asyncio.sleep(.8)
            else:
                row['status']='STOPPED' if self.stop() else 'CAPTCHA_NOT_SOLVED' if row['captcha_seen'] else 'PAGE_NOT_READY'
        except Exception as error:
            row['status']='TECHNICAL_ERROR';row['error']=error_code(error)
        finally:
            if row['status'] in ('OPENING_PROFILE','WAITING_TO_START','WAITING_NAVIGATION_TURN','LOADING_PRODUCT'):
                row['status']='STOPPED' if self.stop() else 'INCOMPLETE'
            row['elapsed_seconds']=round(time.monotonic()-opened,3);row['finished_at']=now()
            inference=[cycle['inference'] for cycle in history.values() if cycle.get('inference')]
            row['inference_seconds']=[r.get('compute_seconds') for r in inference]
            row['gpu_queue_seconds']=[r.get('queue_seconds') for r in inference]
            row['inference_devices']=dict(Counter(r.get('device') for r in inference))
            self.records[slot]=dict(row);save(self.output/f'profile-{slot:02}-result.json',row)
            self.log('PROFILE_FINISHED',profile=slot,status=row['status'],captcha_seen=row['captcha_seen'],final_accepts=row.get('final_accepts',0))
            self.export()

    def export(self):
        statuses=Counter(row['status'] for row in self.workers.values())
        result={'at':now(),'done':self.done,'profiles':20,'tabs_per_profile':1,'finished_profiles':len(self.records),
            'status_counts':dict(statuses),'captcha_profiles':sum(r['captcha_seen'] for r in self.workers.values()),
            'ready_direct':sum(r['status']=='READY_DIRECT' for r in self.workers.values()),
            'ready_after_captcha':sum(r['status']=='READY_AFTER_CAPTCHA' for r in self.workers.values()),
            'elapsed_seconds':round(time.monotonic()-self.started,1),'images_saved':False,
            'browser':'Playwright Chromium headed; twenty isolated test profile directories',
            'extension_version':self.extension_version,'model_shared':True,'navigation_gap_seconds':3,
            'fingerprint_prepared':sum(r.get('fingerprint_prepared',False) for r in self.workers.values()),
            'fingerprint_changed':sum(r.get('fingerprint_changed',False) for r in self.workers.values()),
            'fingerprint_verified_on_shein':sum(r.get('fingerprint_verified_on_shein',False) for r in self.workers.values()),
            'fingerprint_rotations':sum(r.get('fingerprint_rotation_count',0) for r in self.workers.values()),
            'fingerprint_mode':'CDP emulation of selected fields; native GPU, Canvas/Audio, TLS, IP unchanged',
            'launch_note':'Headed Chromium with Playwright --enable-automation omitted; this launch flag is not an extension capability',
            'proxy_policy':'One fixed user-provided proxy slot per profile; no automatic rotation',
            'workers':list(self.workers.values())}
        save(self.output/'progress.json',result)
        if self.done:save(self.output/'final-results.json',result)
        e=lambda x:html.escape(str(x));table=''
        for row in self.workers.values():
            table+=f'<tr><td>{row["profile"]}</td><td>{e(row["goods_id"])}</td><td>{e(row["status"])}</td><td>{e(row.get("challenge_kind",""))}</td><td>{e(row.get("final_accepts",0))}</td><td>{e(row.get("inference_seconds",[]))}</td><td>{e(row.get("error",""))}</td></tr>'
        refresh='' if self.done else '<meta http-equiv="refresh" content="5">'
        report='<!doctype html><html lang="vi"><meta charset="utf-8">'+refresh+'<title>Extension 0.3 — live 20 profile</title><style>body{font:15px/1.5 system-ui;margin:24px;color:#183047}table{width:100%;border-collapse:collapse}td,th{padding:9px;border:1px solid #ccd4df}th{background:#eef3f8}</style><h1>Extension 0.3 — 20 profile thật</h1><p>Chromium có cửa sổ · mỗi profile một tab và một proxy cố định · không lưu ảnh CAPTCHA</p><p>Đã kết thúc '+str(len(self.records))+'/20 · Mở thẳng '+str(result['ready_direct'])+' · Có phản hồi cuối chấp nhận và trang sẵn sàng '+str(result['ready_after_captcha'])+' · Đã gặp CAPTCHA ở '+str(result['captcha_profiles'])+' profile.</p><p>READY_DIRECT không phải CAPTCHA pass. Chỉ READY_AFTER_CAPTCHA mới có phản hồi kiểm tra cuối code 0 + successful=true và sản phẩm hiển thị. Lỗi proxy, login và OOPS được tách riêng.</p><table><tr><th>Profile</th><th>Sản phẩm</th><th>Trạng thái</th><th>CAPTCHA</th><th>Final chấp nhận</th><th>Nhận diện, giây</th><th>Lỗi kỹ thuật</th></tr>'+table+'</table><p><a href="progress.json">Dữ liệu tiến độ</a> · Tạo CLOSE_PROFILES trong thư mục đợt thử để đóng riêng 20 profile của đợt này.</p></html>'
        try:(self.output/'report.html').write_text(report,encoding='utf-8')
        except PermissionError:pass

    async def run(self):
        save(self.output/'live-process.json',{'pid':os.getpid(),'started_at':now(),'profiles':20,'tabs_per_profile':1,'images_saved':False})
        await self.wait_model()
        async with async_playwright() as playwright:
            tasks=[asyncio.create_task(self.worker(playwright,plan)) for plan in self.selection['profile_plan']]
            while not all(task.done() for task in tasks):self.export();await asyncio.sleep(2)
            await asyncio.gather(*tasks,return_exceptions=True)
            self.done=True;self.export();self.log('LIVE_TRIAL_FINISHED',status_counts=dict(Counter(r['status'] for r in self.records.values())))
            while self.contexts and not (self.output/'CLOSE_PROFILES').exists():
                await asyncio.sleep(1)
                self.contexts={slot:context for slot,context in self.contexts.items() if context.pages}
            for context in self.contexts.values():
                with suppress(Exception):await context.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);parser.add_argument('--proxy-config',required=True)
    parser.add_argument('--profile-root',help='Reuse an already closed set of owned trial profile directories')
    parser.add_argument('--seconds',type=int,default=150)
    args=parser.parse_args()
    if not 30<=args.seconds<=300:parser.error('--seconds must be 30..300')
    asyncio.run(LiveTrial(args).run())
