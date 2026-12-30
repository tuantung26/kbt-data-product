"""Native Camoucat comparison with the same loopback GPU model service.

Only timing, native identity fields, pointer checks and verdict metadata persist.
No CAPTCHA screenshot, image URL, model input, cookies or proxy credentials save.
"""
import argparse
import asyncio
import base64
from collections import Counter
from contextlib import suppress
import hashlib
import html
import io
import json
import re
from pathlib import Path
import sys
from statistics import median
import time
from urllib.parse import urlparse
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from playwright.async_api import async_playwright
from PIL import Image,ImageStat
from shein_browser_backend import launch_context,ui_evaluate,add_ui_init_script
from tools.package_assistant import state_expression
from tools.live_extension20_trial import now,save,error_code

STATE='() => ('+state_expression()+')()'
HOOK='''(()=>{
window.__sheinVisibleRoots=[];window.__sheinTrialPointers=[];
const attach=Element.prototype.attachShadow;
Element.prototype.attachShadow=function(...args){const root=Reflect.apply(attach,this,args);window.__sheinVisibleRoots.push(root);return root;};
for(const type of ['pointerdown','click'])addEventListener(type,e=>{
if(type==='pointerdown'&&!window.__sheinLocalAutomaticInput&&window.__sheinTrialRead?.().kind!=='none')window.__sheinLocalManualInput=true;
if(window.__sheinLocalAutomaticInput){window.__sheinTrialPointers.push({type,x:e.clientX,y:e.clientY,trusted:e.isTrusted});if(window.__sheinTrialPointers.length>80)window.__sheinTrialPointers.shift();}
},true);
})()'''
IDENTITY='''() => {
let renderer=null;const c=document.createElement('canvas');const gl=c.getContext('webgl');
if(gl){const d=gl.getExtension('WEBGL_debug_renderer_info');renderer=gl.getParameter(d?d.UNMASKED_RENDERER_WEBGL:gl.RENDERER);gl.getExtension('WEBGL_lose_context')?.loseContext();}
return {userAgent:navigator.userAgent,platform:navigator.platform,hardwareConcurrency:navigator.hardwareConcurrency,
language:navigator.language,timezone:Intl.DateTimeFormat().resolvedOptions().timeZone,screenWidth:screen.width,screenHeight:screen.height,dpr:devicePixelRatio,webdriver:navigator.webdriver,webglRenderer:renderer};}'''


def same_sequence(before,after,completed=()):
    if before['kind']!=after['kind'] or before['instruction']!=after['instruction'] or not after['loaded'] or after['feedback'] or after.get('manualInteraction'):return False
    def box(a,b):return a and b and all(abs(a[k]-b[k])<=.5 for k in ('x','y','width','height'))
    if before['kind']=='ordered_icons':return before['assetKey']==after['assetKey'] and box(before['image'],after['image'])
    if before.get('referenceAsset')!=after.get('referenceAsset') or len(after.get('tileAssets',[]))!=9:return False
    return all(box(a,b) and (i+1 in completed or before['tileAssets'][i]==after['tileAssets'][i]) for i,(a,b) in enumerate(zip(before['tiles'],after['tiles'])))


def native_pixel_key(raw,state):
    # Decode the viewport once, including grids with ten separate regions.
    with Image.open(io.BytesIO(raw)) as source:image=source.convert('RGB')
    digest=hashlib.sha256();digest.update(state['kind'].encode());digest.update(state['instruction'].encode())
    for box in state['boxes']:
        crop=image.crop((box['x'],box['y'],box['x']+box['width'],box['y']+box['height']))
        if max(ImageStat.Stat(crop).stddev)<7:return None
        digest.update(str(crop.size).encode());digest.update(crop.tobytes())
    return digest.hexdigest()


def sequence_difference(before,after,completed=()):
    return {'kind_changed':before['kind']!=after['kind'],'instruction_changed':before['instruction']!=after['instruction'],
        'loaded':after['loaded'],'feedback':bool(after['feedback']),'manual':bool(after.get('manualInteraction')),
        'reference_changed':before.get('referenceAsset')!=after.get('referenceAsset'),
        'changed_unselected_tiles':[i+1 for i,(a,b) in enumerate(zip(before.get('tileAssets',[]),after.get('tileAssets',[]))) if i+1 not in completed and a!=b],
        'completed_tiles':list(completed)}


def automatic_retry_status(status):
    return status in ('CAPTCHA_NOT_SOLVED','RETRYABLE_NAVIGATION','WAITING_MODEL_SERVICE')


class NativeTrial:
    def __init__(self,args):
        self.args=args;self.output=Path(args.output).resolve();self.output.mkdir(parents=True,exist_ok=True)
        if (self.output/'progress.json').exists():raise ValueError('Choose a new trial directory')
        self.config=json.loads(Path(args.model_config).read_text(encoding='utf-8'))
        proxies=json.loads(Path(args.proxy_config).read_text(encoding='utf-8-sig'))['proxies']
        available=json.loads(Path(args.selection).read_text(encoding='utf-8'))['profile_plan']
        if not 1<=args.profiles<=20:raise ValueError('Profile concurrency must be 1..20')
        if args.profiles>len(available):raise ValueError('Add enough product/profile entries to config/selection.json')
        selection=available[:args.profiles]
        if any(not 1<=p['proxy_slot']<=len(proxies) for p in selection):raise ValueError('A selected profile has no configured proxy slot')
        self.plans=selection;self.proxies=proxies;self.contexts={};self.rows={};self.started=time.monotonic();self.done=False
        self.launch_slots=asyncio.Semaphore(args.profiles);self.capture_slots=asyncio.Semaphore(args.profiles)
        for p in self.plans:self.rows[p['profile']]={'profile':p['profile'],'goods_id':p['goods_id'],'proxy_slot':p['proxy_slot'],'status':'WAITING','captcha_seen':False,'cycles':[],'checks':[]}
    def stop(self):return (self.output/'STOP_TRIAL').exists() or (self.output/'CLOSE_PROFILES').exists()
    def log(self,event,**fields):
        row={'at':now(),'event':event,**fields}
        with (self.output/'events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=True)+'\n')
        print(json.dumps(row,ensure_ascii=True),flush=True)
    def rpc(self,path,payload=None):
        data=json.dumps(payload).encode() if payload is not None else None
        request=urllib.request.Request(f"http://127.0.0.1:{self.config['port']}{path}",data=data,
            headers={'Authorization':'Bearer '+self.config['token'],'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=110 if payload is not None else 5) as response:return json.load(response)
    async def evaluate_read(self,page,expression):
        end=time.monotonic()+8
        while time.monotonic()<end and not self.stop():
            if page.is_closed():raise RuntimeError('BROWSER_CLOSED')
            try:
                value=await ui_evaluate(page,expression)
                if value is not None:return value
            except Exception as error:
                if not any(t in str(error).lower() for t in ('execution context was destroyed','interrupted by a navigation','cannot find context')):raise
            await asyncio.sleep(.1)
        raise RuntimeError('PAGE_NAVIGATION_PENDING')
    async def read(self,page):return await self.evaluate_read(page,STATE)
    async def ready(self,page,goods_id,state=None):
        if '/risk/' in page.url or not f'-p-{goods_id}.html' in urlparse(page.url).path:return False
        state=state or await self.read(page)
        if state['kind']!='none' or state['human'] or state['feedback']:return False
        return await self.evaluate_read(page,r'''() => {const p=document.querySelector('#productMainPriceId');return !!p&&!!p.getClientRects().length&&[...document.querySelectorAll('script[type="application/ld+json"]')].some(e=>/"@type"\s*:\s*"Product(?:Group)?"/.test(e.textContent));}''')
    async def capture(self,page,state):
        async with self.capture_slots:raw=await page.screenshot(scale='css',timeout=15000)
        return raw,await asyncio.to_thread(native_pixel_key,raw,state)
    async def click(self,page,point,verify=True):
        await ui_evaluate(page,'() => {window.__sheinTrialPointers=[];window.__sheinLocalAutomaticInput=true;}')
        try:
            started=time.monotonic();await page.mouse.click(point['x'],point['y'])
            valid=False
            while time.monotonic()-started<.4:
                observed=await ui_evaluate(page,'() => window.__sheinTrialPointers') or []
                valid=all(any(e['type']==kind and e['trusted'] and abs(e['x']-point['x'])<=1 and abs(e['y']-point['y'])<=1 for e in observed) for kind in ('pointerdown','click'))
                if valid and time.monotonic()-started>=.04:break
                await asyncio.sleep(.01)
            if verify and not valid:raise RuntimeError('CLICK_COORDINATES_NOT_CONFIRMED')
            return {'x':point['x'],'y':point['y'],'trusted_and_within_one_css_pixel':valid,'at':now()}
        finally:
            with suppress(Exception):await ui_evaluate(page,'() => {window.__sheinLocalAutomaticInput=false;}')
    async def stable(self,page,deadline,blocked,blocked_hint=None):
        previous=None;end=min(deadline,time.monotonic()+18);last_capture=0;unchanged_since=None
        while time.monotonic()<end and not self.stop():
            state=await self.read(page)
            if state['timeout']:return {'timeout':True}
            if state['kind']=='none':return {'state':state}
            if blocked_hint==state.get('changeKey'):
                unchanged_since=unchanged_since or time.monotonic()
                if time.monotonic()-unchanged_since>=3:return {'unchanged':True}
            if state['loaded'] and not state['feedback']:
                if blocked_hint==state.get('changeKey') and time.monotonic()-last_capture<3:
                    await asyncio.sleep(.25);continue
                raw,key=await self.capture(page,state)
                last_capture=time.monotonic()
                if key and key!=blocked:
                    blocked_hint=None
                    if previous and previous[0]==key and previous[1]==state['assetKey'] and time.monotonic()-previous[2]>=.65:return {'state':state,'raw':raw,'key':key}
                    if not previous or previous[0]!=key or previous[1]!=state['assetKey']:previous=(key,state['assetKey'],time.monotonic())
            await asyncio.sleep(.35)
        return {}
    async def worker(self,p,plan,reuse_context=None):
        row=self.rows[plan['profile']];page=None;context=None;pending=set();requests={};current={'attempt':None,'total':0,'clicked':0};cycle=None
        on_request=None;on_response=None;row.pop('finished_at',None)
        for field in ('error','error_type','error_detail'):row.pop(field,None)
        opened=time.monotonic()
        try:
            host,port,user,password=self.proxies[plan['proxy_slot']-1].strip().split(':',3)
            proxy={'server':f'http://{host}:{port}','username':user,'password':password}
            profile_root=Path(self.args.profile_root).resolve() if self.args.profile_root else self.output/'profiles'
            directory=profile_root/f'profile_{plan["profile"]:02}'/'firefox'
            async with self.launch_slots:
                row['status']='OPENING_NATIVE_CAMOUCAT';self.export()
                context=reuse_context or await launch_context(p,'camoucat',directory,proxy,headless=self.args.headless)
                self.contexts[plan['profile']]=context
                if reuse_context is None:await add_ui_init_script(context,'window.__sheinTrialRead='+STATE+';'+HOOK,'camoucat')
                page=context.pages[0] if context.pages else await context.new_page();page._shein_browser_backend='camoucat'
                if reuse_context is None and page.url!='about:blank':await page.goto('about:blank')
                row['native_identity']=await self.evaluate_read(page,IDENTITY)
                info=json.loads((directory.parent/'browser_backend.json').read_text(encoding='utf-8'))
                row['native_fingerprint_sha256']=info['fingerprint_sha256'];row['geoip_from_proxy']=info['geoip_from_proxy']
                self.log('NATIVE_PROFILE_READY',profile=row['profile'],proxy_slot=row['proxy_slot'],webdriver=row['native_identity']['webdriver'])
            if reuse_context is not None and await self.ready(page,row['goods_id']):
                accepted=any(e.get('answerSubmission') and e['path'].endswith('/identity/validation/check') and str(e.get('code'))=='0' and e.get('successful') is True for e in row['checks'])
                row['status']='READY_AFTER_CAPTCHA' if accepted else 'READY_WITHOUT_ATTRIBUTED_FINAL' if row['captcha_seen'] else 'READY_DIRECT'
                return
            def on_request(request):
                u=urlparse(request.url)
                if u.hostname=='us.shein.com' and u.path.startswith('/risk/verify/'):
                    requests[request]={'path':u.path,'attempt':current['attempt'],'answerClick':current['clicked'],
                        'answerSubmission':bool(current['total'] and current['clicked']>=current['total'])}
            async def body(response):
                u=urlparse(response.url)
                if u.hostname!='us.shein.com' or not u.path.startswith('/risk/verify/'):return
                event=requests.pop(response.request,{'path':u.path,'answerSubmission':False})
                with suppress(Exception):
                    raw=await response.body()
                    if len(raw)>16384:return
                    data=json.loads(raw);event.update(code=data.get('code'),successful=data.get('successful'),httpStatus=response.status,at=now())
                    row['checks'].append(event);self.export()
            def on_response(response):
                task=asyncio.create_task(body(response));pending.add(task);task.add_done_callback(pending.discard)
            page.on('request',on_request);page.on('response',on_response)
            row['status']='OPENING_PRODUCT';self.log('NATIVE_PRODUCT_OPENED',profile=row['profile'],goods_id=row['goods_id'])
            try:
                response=await page.goto(plan['url'],wait_until='domcontentloaded',timeout=45000)
                row['http_status']=response.status if response else None
                if row['http_status'] in (403,429):row['status']='HTTP_ACCESS_BLOCKED';return
            except Exception as error:
                code=error_code(error)
                if code not in ('TimeoutError','ERR_ABORTED','Error'):row['status']='NETWORK_ERROR';row['error']=code;return
            row['identity_on_shein']=await self.evaluate_read(page,IDENTITY)
            deadline=time.monotonic()+self.args.seconds;blocked=None;blocked_hint=None;attempt=len(row['cycles']);reloads=0
            async def refresh_same_tab(reason):
                nonlocal blocked,blocked_hint
                current.update(attempt=None,total=0,clicked=0)
                if await self.ready(page,row['goods_id']):return True
                row['refreshes']=row.get('refreshes',0)+1
                row['status']='RELOADING_CURRENT_CHALLENGE';self.export()
                self.log('REFRESH_SAME_TAB',profile=row['profile'],reason=reason,refreshes=row['refreshes'])
                await asyncio.sleep(min(2+row['refreshes']*.5,12))
                try:
                    response=await page.reload(wait_until='domcontentloaded',timeout=45000)
                    if response and response.status in (403,429):row['status']='HTTP_ACCESS_BLOCKED';return False
                except Exception as error:
                    if 'NS_BINDING_ABORTED' not in str(error) and 'ERR_ABORTED' not in str(error) and 'Timeout' not in type(error).__name__:raise
                blocked=None;blocked_hint=None;return True
            while time.monotonic()<deadline and not self.stop():
                if page.is_closed():row['status']='BROWSER_CLOSED';break
                path=urlparse(page.url).path;row['current_path']=path
                if path.rstrip('/').lower()=='/user/auth/login':row['status']='LOGIN_REQUIRED';break
                state=await self.read(page)
                if state['kind']!='none' or state['human'] or path.startswith('/risk/'):row['captcha_seen']=True
                if await self.ready(page,row['goods_id'],state):
                    accepted=any(e.get('answerSubmission') is True and e['path'].endswith('/identity/validation/check') and str(e.get('code'))=='0' and e.get('successful') is True for e in row['checks'])
                    row['status']='READY_AFTER_CAPTCHA' if row['captcha_seen'] and accepted else 'READY_WITHOUT_ATTRIBUTED_FINAL' if row['captcha_seen'] else 'READY_DIRECT';break
                if state.get('manualInteraction'):
                    row['status']='WAITING_FOR_USER_INPUT';await asyncio.sleep(.5);continue
                if state['timeout'] and reloads<1:
                    reloads+=1;await page.reload(wait_until='domcontentloaded',timeout=45000);blocked=None;continue
                if state['kind']=='none' and state['human']:
                    target=await ui_evaluate(page,'''() => {for(const root of [document,...(window.__sheinVisibleRoots||[])])for(const e of root.querySelectorAll('*')){if(!e.childElementCount&&(e.textContent||'').trim()==='I am human'){const b=e.getBoundingClientRect();if(b.width&&b.height)return {x:b.x+b.width/2,y:b.y+b.height/2};}}return null;}''')
                    if target:await self.click(page,target)
                    await asyncio.sleep(.25);continue
                if state['kind']=='none':
                    row['status']='WAITING_PRODUCT_OR_CHALLENGE';await asyncio.sleep(.4);continue
                row['status']=('WAITING_MODEL_REVIEW' if row['cycles'] and row['cycles'][-1].get('outcome')=='MODEL_UNCERTAIN' else 'WAITING_NEW_CHALLENGE') if blocked else 'WAITING_STABLE_IMAGE';self.export()
                snap=await self.stable(page,deadline,blocked,blocked_hint)
                if snap.get('unchanged'):
                    if not await refresh_same_tab('unchanged_after_failed_or_uncertain_attempt'):break
                    continue
                if 'raw' not in snap:await asyncio.sleep(.5);continue
                state=snap['state'];blocked=snap['key'];blocked_hint=state.get('changeKey');attempt+=1
                cycle={'attempt':attempt,'kind':state['kind'],'started_at':now(),'clicks':[]};row['cycles'].append(cycle);row['status']='MODEL_INFERENCE';self.export()
                try:
                    prediction=await asyncio.to_thread(self.rpc,'/infer',{'png':base64.b64encode(snap['raw']).decode(),'state':state,'viewport':state['viewport']})
                except urllib.error.HTTPError as error:
                    if error.code in (425,429,503):cycle['outcome']='MODEL_SERVICE_TRANSIENT';blocked=None;await asyncio.sleep(1);continue
                    raise
                cycle['inference']=prediction.get('timing');cycle['model']=prediction.get('model');cycle['prediction_status']=prediction['status']
                if prediction['status']!='answer' or not prediction.get('points'):
                    cycle['outcome']='MODEL_UNCERTAIN';row['status']='WAITING_MODEL_REVIEW';self.export();current.update(attempt=None,total=0,clicked=0)
                    if not await refresh_same_tab('model_uncertain'):break
                    continue
                fresh=await self.read(page)
                if not same_sequence(state,fresh):cycle['outcome']='CHALLENGE_REPLACED';continue
                _,key=await self.capture(page,fresh)
                if key!=snap['key']:cycle['outcome']='PIXELS_REPLACED';continue
                current.update(attempt=attempt,total=len(prediction['points']),clicked=0);completed=[];row['status']='CLICKING_CURRENT_CHALLENGE';changed=False
                for point in prediction['points']:
                    fresh=await self.read(page)
                    if not same_sequence(state,fresh,completed):
                        cycle['sequence_difference']=sequence_difference(state,fresh,completed);changed=True;break
                    count=len(row['checks']);current['clicked']+=1
                    cycle['clicks'].append(await self.click(page,point))
                    if point.get('tile'):
                        completed.append(point['tile']);end=time.monotonic()+3
                        while time.monotonic()<end:
                            after=await self.read(page)
                            # Per-tile replies can arrive before the replacement
                            # image decodes. Loading alone is not a new puzzle.
                            if after['kind']=='none' and current['clicked']<current['total']:
                                if await self.ready(page,row['goods_id'],after):break
                                await asyncio.sleep(.05);continue
                            if not after['loaded'] and after['kind']!='none':await asyncio.sleep(.05);continue
                            if after['kind']=='none' or after['feedback'] or not same_sequence(state,after,completed):break
                            relevant=any(e.get('attempt')==attempt and e.get('answerClick')==current['clicked'] for e in row['checks'][count:])
                            if relevant:break
                            await asyncio.sleep(.05)
                if changed:cycle['outcome']='CHALLENGE_REPLACED_DURING_CLICKS';current.update(attempt=None,total=0,clicked=0);continue
                fresh=await self.read(page)
                if state['kind']=='ordered_icons' and fresh.get('confirm') and same_sequence(state,fresh):
                    box=fresh['confirm'];await self.click(page,{'x':box['x']+box['width']/2,'y':box['y']+box['height']/2})
                row['status']='WAITING_SERVER_VERDICT';end=min(deadline,time.monotonic()+15)
                while time.monotonic()<end and not self.stop():
                    finals=[e for e in row['checks'] if e.get('attempt')==attempt and e.get('answerSubmission') and e['path'].endswith('/identity/validation/check')]
                    if finals:
                        cycle['final_codes']=[e.get('code') for e in finals]
                        cycle['outcome']='SERVER_ACCEPTED' if any(str(e.get('code'))=='0' and e.get('successful') is True for e in finals) else 'SERVER_REJECTED';break
                    if await self.ready(page,row['goods_id']):cycle['outcome']='PRODUCT_READY_WITHOUT_FINAL';break
                    await asyncio.sleep(.2)
                else:cycle['outcome']='NO_CONFIRMED_FINAL_RESULT'
                current.update(attempt=None,total=0,clicked=0);self.export()
            else:row['status']='STOPPED' if self.stop() else 'CAPTCHA_NOT_SOLVED' if row['captcha_seen'] else 'PAGE_NOT_READY'
        except Exception as error:
            row['status']='TECHNICAL_ERROR';row['error']=error_code(error);row['error_type']=type(error).__name__
            detail=str(error)
            for value in (password,user,host,self.config['token']):detail=detail.replace(value,'<redacted>')
            detail=re.sub(r'https?://\S+','<url>',detail)
            row['error_detail']=detail[:400]
            native=re.search(r'\b(?:NS_ERROR|SSL_ERROR)_[A-Z_]+',str(error))
            if native:row['error']=native.group()
            if any(t in str(error).lower() for t in ('execution context was destroyed','page_navigation_pending','interrupted by a navigation')):row['status']='RETRYABLE_NAVIGATION'
            if 'BROWSER_CLOSED' in str(error) or (page and page.is_closed()):row['status']='BROWSER_CLOSED'
            self.log('NATIVE_TECHNICAL_ERROR',profile=row['profile'],error=row['error'])
        finally:
            if pending:
                with suppress(asyncio.TimeoutError):await asyncio.wait_for(asyncio.gather(*pending,return_exceptions=True),timeout=2)
            row['elapsed_seconds']=round(time.monotonic()-opened,3);row['finished_at']=now()
            if page:
                if on_request:page.remove_listener('request',on_request)
                if on_response:page.remove_listener('response',on_response)
            row['final_answer_checks']=[e for e in row['checks'] if e.get('answerSubmission') and e['path'].endswith('/identity/validation/check')]
            row['final_accepted']=sum(str(e.get('code'))=='0' and e.get('successful') is True for e in row['final_answer_checks'])
            save(self.output/f'profile-{row["profile"]:02}.json',row);self.export()
            self.log('NATIVE_PROFILE_FINISHED',profile=row['profile'],status=row['status'],captcha_seen=row['captcha_seen'],accepted=row['final_accepted'])
    def export(self):
        rows=list(self.rows.values());r={'at':now(),'done':self.done,'browser':'Camoucat native, library launch_context, GeoIP from same fixed proxy slots',
            'profiles':len(rows),'finished_profiles':sum('finished_at'in w for w in rows),'status_counts':dict(Counter(w['status'] for w in rows)),
            'ready_direct':sum(w['status']=='READY_DIRECT' for w in rows),'ready_after_captcha':sum(w['status']=='READY_AFTER_CAPTCHA' for w in rows),
            'captcha_profiles':sum(w['captcha_seen'] for w in rows),'images_saved':False,'model_service_shared':True,
            'elapsed_seconds':round(time.monotonic()-self.started,2),'workers':rows}
        save(self.output/'progress.json',r)
        if self.done:save(self.output/'final-results.json',r)
        timings=[c['inference'] for w in rows for c in w['cycles'] if c.get('inference')]
        compute=median(t.get('compute_seconds',0) for t in timings) if timings else 0
        queue=median(t.get('queue_seconds',0) for t in timings) if timings else 0
        e=lambda x:html.escape(str(x));table=''.join('<tr>'+''.join(f'<td>{e(v)}</td>' for v in [w['profile'],w['goods_id'],w['status'],w.get('native_identity',{}).get('webdriver'),w.get('final_accepted',0),w.get('error','')])+'</tr>' for w in rows)
        refresh='' if self.done else '<meta http-equiv="refresh" content="2">'
        report=f'<!doctype html><html lang="vi"><meta charset="utf-8">{refresh}<title>Camoucat — thử native</title><style>body{{font:16px system-ui;margin:30px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:10px}}</style><h1>Camoucat native — {len(rows)} profile</h1><p>Mở thẳng: {r["ready_direct"]}; giải CAPTCHA có phản hồi cuối và đúng trang sản phẩm: {r["ready_after_captcha"]}; gặp kiểm tra: {r["captcha_profiles"]}. Không lưu ảnh CAPTCHA.</p><p>Các profile xử lý độc lập. Nhận diện trung vị {compute:.3f}s; chờ GPU trung vị {queue:.6f}s. Chờ ảnh hoặc model chưa chắc không phải đang nhận diện.</p><p>Cùng model GPU local và proxy của các sản phẩm tương ứng. Profile thử Camoucat riêng, không xóa hoặc chuyển cookie Chrome; đây không phải A/B cô lập duy nhất browser.</p><table><tr><th>Profile</th><th>Sản phẩm</th><th>Kết quả</th><th>webdriver native</th><th>Final chấp nhận</th><th>Lỗi</th></tr>{table}</table><p><a href="progress.json">Số liệu</a></p></html>'
        with suppress(PermissionError):(self.output/'report.html').write_text(report,encoding='utf-8')
    async def run(self):
        health=await asyncio.to_thread(self.rpc,'/health')
        if not health.get('ready'):raise RuntimeError('Model service is not ready')
        async with async_playwright() as p:
            tasks={plan['profile']:asyncio.create_task(self.worker(p,plan)) for plan in self.plans}
            retry_after={};last_export=0;last_done=None
            while not (self.output/'CLOSE_PROFILES').exists():
                self.contexts={i:c for i,c in self.contexts.items() if c.pages}
                pending_retry=False
                for plan in self.plans:
                    number=plan['profile'];marker=self.output/f'RETRY_PROFILE_{number:02}'
                    if not tasks[number].done() or number not in self.contexts:continue
                    automatic=automatic_retry_status(self.rows[number]['status']) and not self.stop()
                    if marker.exists() or automatic:
                        pending_retry=True;due=retry_after.setdefault(number,time.monotonic()+3)
                        if marker.exists() or time.monotonic()>=due:
                            if marker.exists():marker.unlink()
                            retry_after.pop(number,None);self.done=False
                            self.rows[number]['same_context_retries']=self.rows[number].get('same_context_retries',0)+1
                            tasks[number]=asyncio.create_task(self.worker(p,plan,self.contexts[number]))
                            self.log('RETRY_SAME_NATIVE_CONTEXT',profile=number)
                self.done=all(task.done() for task in tasks.values()) and not pending_retry
                if self.done!=last_done:
                    self.log('NATIVE_TRIAL_IDLE' if self.done else 'NATIVE_TRIAL_ACTIVE',statuses=dict(Counter(w['status'] for w in self.rows.values())));last_done=self.done
                if time.monotonic()-last_export>=1:self.export();last_export=time.monotonic()
                if all(task.done() for task in tasks.values()) and not self.contexts:break
                await asyncio.sleep(.25)
            for task in tasks.values():
                if not task.done():task.cancel()
            await asyncio.gather(*tasks.values(),return_exceptions=True)
            for context in self.contexts.values():
                with suppress(Exception):await context.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);parser.add_argument('--selection',required=True)
    parser.add_argument('--proxy-config',required=True);parser.add_argument('--model-config',default=str(ROOT/'.assistant.local.json'))
    parser.add_argument('--profiles',type=int,default=5);parser.add_argument('--seconds',type=int,default=150)
    parser.add_argument('--profile-root');parser.add_argument('--headless',action='store_true');args=parser.parse_args()
    asyncio.run(NativeTrial(args).run())
