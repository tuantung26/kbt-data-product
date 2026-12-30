"""Solve the current tab in place, routing afresh from a stable captured challenge."""
import asyncio
from contextlib import suppress
import io,json,re,time
from pathlib import Path
from PIL import Image
import torch
import os
from shein_embedding_cache import EmbeddingCache,install_embedding_cache

from shein_browser_backend import ui_evaluate
from shein_challenge_snapshot import STATE,crop_bytes,pixel_key,wait_snapshot
from shein_live25_models import load,predict,match_ordered_icons
from shein_pair_router import create_pair_matcher,match_reference_embedding
from shein_mobileclip_grid import MobileClipTextGrid
from shein_model_config import ACTIVE_MODELS
from shein_click_geometry import screenshot_pixel_to_css,require_stable_box
from shein_verdicts import checked_attempts,accepted
from shein_validation_wait import wait_for_validation_result
from shein_inference_device import device_choice,place_encoder
from shein_view_cache import install_view_cache

ORDERED_ADAPTER=Path(os.environ.get('SHEIN_ORDERED_ADAPTER','models/ordered_adapter'))


class SharedCaptchaModels:
    def __init__(self):
        self.slots=asyncio.Semaphore(3);self.grid_lock=asyncio.Lock();self.capture_slots=asyncio.Semaphore(5);self.engine=None
        self.ordered=None;self.reference=None;self.text=None;self.load_locks={}
        self.reference_key='mobileclip2_s0';self.text_reference=None
        self.device=device_choice();self.device_reports={}
    async def load(self):
        torch.set_num_threads(4)
        print('CAPTCHA_ROUTER_READY_LAZY_MODELS',flush=True)
        print('MODEL_RUNTIME '+json.dumps({'torch':torch.__version__,'cuda_build':torch.version.cuda,
            'cuda_available':torch.cuda.is_available(),'device':self.device}),flush=True)
    async def ensure(self,name):
        if not hasattr(self,'load_locks'):self.load_locks={}
        async with self.load_locks.setdefault(name,asyncio.Lock()):
            if getattr(self,name,None) is None:
                if name=='engine':self.engine=await asyncio.to_thread(load,ACTIVE_MODELS[0])
                elif name=='ordered':self.ordered=await asyncio.to_thread(create_pair_matcher,'dinov3_small_adapted',str(ORDERED_ADAPTER))
                elif name=='reference':
                    config=Path('shein_runtime_reference_model.json')
                    key=json.loads(config.read_text(encoding='utf-8')).get('reference_model','mobileclip2_s0') if config.exists() else 'mobileclip2_s0'
                    if key not in ('mobileclip2_s0','mobileclip2_s2'):raise ValueError('Unapproved reference model')
                    self.reference_key=key;self.reference=await asyncio.to_thread(create_pair_matcher,key)
                elif name=='text':
                    await self.ensure('reference')
                    # S0 text weights must stay paired with their own S0 visual.
                    visual=self.reference
                    if getattr(self,'reference_key','mobileclip2_s0')!='mobileclip2_s0':
                        self.text_reference=await asyncio.to_thread(create_pair_matcher,'mobileclip2_s0');visual=self.text_reference
                    self.text=await asyncio.to_thread(MobileClipTextGrid,visual)
            engine=getattr(self,name,None)
            if name in ('reference','ordered') and name not in self.device_reports:
                self.device_reports[name]=await asyncio.to_thread(place_encoder,engine,self.device,4)
                print('MODEL_DEVICE '+json.dumps({'route':name,**self.device_reports[name]}),flush=True)
            if name in ('reference','ordered') and engine is not None and hasattr(engine,'encode') and not isinstance(engine.encode,EmbeddingCache):
                install_embedding_cache(engine,capacity=1024,batch_size=getattr(engine,'inference_batch_size',4))
            if name=='ordered' and engine is not None:
                for child in (engine.base,engine.adapted):
                    child.inference_batch_size=16 if self.device=='cuda' else 4
                    if getattr(child,'_view_feature_cache',None) is None:install_view_cache(child,capacity=4096)
            return engine
    async def infer(self,snapshot):
        state=snapshot['state'];raw=snapshot['raw'];kind=state['kind'];queued=time.perf_counter()
        async with self.slots:
            started=time.perf_counter()
            if kind=='ordered_icons':
                await self.ensure('ordered')
                image=snapshot.get('decoded_image')
                if image is None:image=Image.open(io.BytesIO(raw)).convert('RGB')
                def encoded_crop(box):
                    buffer=io.BytesIO();image.crop((box['x'],box['y'],box['x']+box['width'],box['y']+box['height'])).save(buffer,format='PNG');return buffer.getvalue()
                body=encoded_crop(state['image']);hint=encoded_crop(state['hint'])
                detail,points=await asyncio.to_thread(match_ordered_icons,self.engine or (None,None,None),body,hint,self.ordered,'ink',None,None,'recovered')
                result={'model':'dinov3_small_adapted','detail':detail,'points':points,'body_size':Image.open(io.BytesIO(body)).size}
            else:
                image=snapshot.get('decoded_image')
                if image is None:image=Image.open(io.BytesIO(raw)).convert('RGB')
                def image_crop(box):return image.crop((box['x'],box['y'],box['x']+box['width'],box['y']+box['height']))
                images=[image_crop(box) for box in state['tiles']]
                if kind=='reference_grid':
                    await self.ensure('reference')
                    reference=image_crop(state['reference'])
                    detail,picks=await asyncio.to_thread(match_reference_embedding,self.reference,images,reference);model=self.reference_key
                else:
                    await self.ensure('engine')
                    target=re.sub(r'^(?:please )?select(?: the)? (?:3|three) images containing\s+','',state['instruction'],flags=re.I).strip(' .!?')
                    detail,picks=await asyncio.to_thread(predict,self.engine,images,target);model=ACTIVE_MODELS[0]
                    if len(picks)!=3:
                        await self.ensure('text')
                        async with self.grid_lock:detail,picks,_=await asyncio.to_thread(self.text.predict,images,target,detail)
                        model=self.text.name
                result={'model':model,'detail':detail,'picks':picks}
            result['inference_timing']={'queue_seconds':started-queued,'compute_seconds':time.perf_counter()-started,
                'device':self.device if kind in ('ordered_icons','reference_grid') else 'cpu'}
            return result


async def product_ready(page):
    if '/risk/' in page.url:return False
    state=await ui_evaluate(page,STATE)
    if state['kind']!='none' or state['human'] or state['feedback']:return False
    return await ui_evaluate(page,r"""() => !!document.querySelector('#productMainPriceId') && [...document.querySelectorAll('script[type="application/ld+json"]')].some(e=>/"@type"\s*:\s*"Product(?:Group)?"/.test(e.textContent))""")


async def solve_in_place(page,models,folder,profile_lock,seconds=150,max_attempts=None,stop_requested=lambda:False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    async with profile_lock:
        if not hasattr(models,'capture_slots'):models.capture_slots=asyncio.Semaphore(5)
        async def capture(**kwargs):
            async with models.capture_slots:
                return await page.screenshot(**{'scale':'css','timeout':20000,**kwargs})
        if await product_ready(page):return True
        events=[];requests={};single_pending=set();attempt=None;signal=asyncio.Event();pointer=[];history=[]
        async def log(response):
            if '/risk/verify/' not in response.url:return
            number=requests.pop(response.request,None)
            single_pending.discard(response.request)
            with suppress(Exception):
                data=await response.json()
                event={'time':time.time(),'path':response.url.split('?')[0].split('us.shein.com')[-1],
                    'attempt':number,'http_status':response.status,'code':data.get('code'),'message':data.get('msg'),'successful':data.get('successful')}
                events.append(event);(folder/'events.json').write_text(json.dumps(events,indent=2),encoding='utf-8');signal.set()
        def request(req):
            if '/risk/verify/' in req.url:
                requests[req]=attempt
                if '/single/check' in req.url:single_pending.add(req)
        def on_pointer(source,event):pointer.append(event)
        binding='__sheinPointer_'+str(int(time.time()*1000000))
        await page.expose_binding(binding,on_pointer)
        await page.add_init_script(f"for(const type of ['pointerdown','click'])window.addEventListener(type,e=>window['{binding}']({{type,x:e.clientX,y:e.clientY,isTrusted:e.isTrusted}}),true)")
        await page.evaluate(f"() => {{for(const type of ['pointerdown','click'])window.addEventListener(type,e=>window['{binding}']({{type,x:e.clientX,y:e.clientY,isTrusted:e.isTrusted}}),true)}}")
        page.on('request',request);page.on('response',log)
        deadline=time.monotonic()+seconds;blocked=None;number=0;uncertain_refreshes=0
        try:
            while time.monotonic()<deadline and not stop_requested() and (max_attempts is None or number<max_attempts):
                attempt=None
                snap=await wait_snapshot(page,lambda:product_ready(page),timeout=min(20,max(0,deadline-time.monotonic())),blocked_key=blocked,stop=stop_requested,capture=capture)
                if snap.get('product_ready'):
                    history.append({'product_ready':True,'after_attempt':number});break
                if snap.get('load_timeout'):
                    await page.reload(wait_until='domcontentloaded',timeout=45000);blocked=None;continue
                if 'raw' not in snap:
                    history.append({k:v for k,v in snap.items() if k!='raw'})
                    if snap.get('wait_timeout'):break
                    continue
                number+=1;state=snap['state'];original=folder/f'challenge_{number:04}.png';original.write_bytes(snap['raw'])
                meta={k:v for k,v in snap.items() if k!='raw'}
                (folder/f'snapshot_{number:04}.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
                prediction=await models.infer(snap)
                (folder/f'prediction_{number:04}.json').write_text(json.dumps(prediction,indent=2),encoding='utf-8')
                if stop_requested():
                    history.append({'attempt':number,'status':'cancelled_before_click'});break
                points=prediction.get('points',[]);picks=prediction.get('picks',[])
                if not points and len(picks)!=3:
                    history.append({'attempt':number,'kind':state['kind'],'status':'uncertain_not_clicked'})
                    if uncertain_refreshes<1:
                        uncertain_refreshes+=1
                        await page.reload(wait_until='domcontentloaded',timeout=45000);blocked=None
                    else:break
                    continue
                # A pending model result can never be applied to a new or half-loaded puzzle.
                current=await ui_evaluate(page,STATE)
                if current['kind']!=state['kind'] or current['assetKey']!=state['assetKey'] or not current['loaded'] or current['feedback']:
                    history.append({'attempt':number,'status':'challenge_changed_before_click'});continue
                check=await capture()
                if pixel_key(check,current)!=snap['pixel_key']:
                    history.append({'attempt':number,'status':'pixels_changed_before_click'});continue
                attempt=number;trace=[];changed=False
                targets=points if points else picks
                for index,target in enumerate(targets,1):
                    current=await ui_evaluate(page,STATE)
                    if current['kind']!=state['kind'] or current['assetKey']!=state['assetKey'] or current['feedback']:
                        (folder/f'changed_state_{number:04}.json').write_text(json.dumps({'before':state,'after':current,'clicks_completed':len(trace)},indent=2),encoding='utf-8')
                        changed=True
                        history.append({'attempt':number,'kind':state['kind'],'status':'challenge_changed_during_sequence','clicks_completed':len(trace)})
                        break
                    if points:
                        require_stable_box(state['image'],current['image'])
                        mapped=screenshot_pixel_to_css(target,prediction['body_size'],current['image'])
                    else:
                        box=current['tiles'][target-1];require_stable_box(state['tiles'][target-1],box);mapped={'x':box['x']+box['width']/2,'y':box['y']+box['height']/2}
                    start=len(pointer);clicked=time.monotonic();await page.mouse.click(mapped['x'],mapped['y'])
                    # Wait for the actual input event, with a small spacing floor.
                    # This replaces a fixed 400 ms delay on every click.
                    while time.monotonic()-clicked<.45:
                        observed=pointer[start:]
                        if time.monotonic()-clicked>=.12 and any(e['type']=='click' for e in observed):break
                        await asyncio.sleep(.025)
                    observed=pointer[start:];good=all(any(e['type']==t and e['isTrusted'] and max(abs(e['x']-mapped['x']),abs(e['y']-mapped['y']))<=1 for e in observed) for t in ['pointerdown','click'])
                    trace.append({'index':index,'mapped':mapped,'observed':observed,'confirmed':good})
                    (folder/f'clicks_{number:04}.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
                    if not good:raise RuntimeError('CLICK_COORDINATES_NOT_CONFIRMED')
                    if not points:
                        # Some grids update a tile after each server-side click check.
                        # Wait for that response, not for an arbitrary sleep interval.
                        response_deadline=time.monotonic()+2.5
                        while single_pending and time.monotonic()<response_deadline and not stop_requested():
                            await asyncio.sleep(.025)
                if changed:
                    # Read and recognize the new puzzle; never continue old coordinates.
                    with suppress(Exception):await capture(path=str(folder/f'changed_{number:04}.png'),timeout=5000)
                    blocked=None;attempt=None;continue
                if points:
                    current=await ui_evaluate(page,STATE)
                    if current.get('confirm'):
                        b=current['confirm'];await page.mouse.click(b['x']+b['width']/2,b['y']+b['height']/2)
                verdict=await wait_for_validation_result(events,number,lambda:product_ready(page),signal,timeout=15)
                (folder/f'verdict_{number:04}.json').write_text(json.dumps(verdict,indent=2),encoding='utf-8')
                with suppress(Exception):await capture(path=str(folder/f'after_{number:04}.png'),timeout=5000)
                history.append({'attempt':number,'kind':state['kind'],'model':prediction['model'],'outcome':verdict['outcome'],'final_code':verdict['final_code']})
                print('INLINE_CAPTCHA '+json.dumps({'folder':str(folder),'attempt':number,'kind':state['kind'],'code':verdict['final_code']}),flush=True)
                blocked=snap['pixel_key'];attempt=None
                # Re-enter wait_snapshot: type, visible assets, feedback and pixels are all read anew.
                if await product_ready(page):break
            ok=await product_ready(page)
            (folder/'result.json').write_text(json.dumps({'product_ready':ok,'attempts':number,'final_submissions':len(checked_attempts(events)),'history':history,
                'profile_restarted':False,'original_image_saved_before_every_prediction':True,'type_reread_after_each_submission':True},indent=2),encoding='utf-8')
            return ok
        finally:
            if not (folder/'result.json').exists():
                (folder/'result.json').write_text(json.dumps({'product_ready':False,'attempts':number,'final_submissions':len(checked_attempts(events)),
                    'history':history,'interrupted':True,'profile_restarted':False},indent=2),encoding='utf-8')
            page.remove_listener('request',request);page.remove_listener('response',log)
