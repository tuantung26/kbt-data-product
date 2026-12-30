"""Read the currently visible challenge, wait for loaded stable pixels, then freeze it."""
import asyncio
import hashlib
import io
import json
import time

from PIL import Image,ImageStat
from shein_browser_backend import ui_evaluate

STATE=r'''() => {
 const roots=[document,...(window.__sheinVisibleRoots||[])];
 for(let i=0;i<roots.length;i++)for(const e of roots[i].querySelectorAll('*'))if(e.shadowRoot&&!roots.includes(e.shadowRoot))roots.push(e.shadowRoot);
 const visible=e=>{const b=e.getBoundingClientRect();if(b.width<=0||b.height<=0)return false;for(let p=e;p;){const s=getComputedStyle(p);if(s.display==='none'||s.visibility==='hidden'||s.opacity==='0')return false;p=p.parentElement||p.getRootNode()?.host;}return true;};
 const all=sel=>roots.flatMap(r=>[...r.querySelectorAll(sel)]).filter(visible);
 const texts=all('*').filter(e=>!e.childElementCount).map(e=>(e.textContent||'').trim());
 const feedback=texts.filter(t=>/^(verification failed|verification successful|verification success|please try again)[.!]?$/i.test(t));
 const timeout=texts.some(t=>/access timed out[\s\S]*refresh the page/i.test(t));
 const orderedText=texts.find(t=>/^please click.*(?:icons|image)/i.test(t));
 const gridText=texts.find(t=>/^(?:please )?select(?: the)? (?:3|three) images/i.test(t));
 const rect=e=>e.getBoundingClientRect().toJSON();
 const ck=all('.ck-canvas')[0],hint=all('.ck-legend-canvas')[0];
 const imgs=all('img');
 const tiles=imgs.filter(e=>{const b=rect(e);return b.width>=70&&b.width<=125&&b.height>=70&&b.height<=125}).sort((a,b)=>Math.round(rect(a).y/10)-Math.round(rect(b).y/10)||rect(a).x-rect(b).x);
 const ref=tiles.length===9?imgs.find(e=>{const b=rect(e),f=rect(tiles[0]);return b.width>=20&&b.width<=70&&b.height>=20&&b.height<=70&&b.y<f.y&&b.x>f.x}):null;
 const kind=orderedText&&ck&&hint?'ordered_icons':gridText&&tiles.length===9?(ref?'reference_grid':'text_grid'):'none';
 const elements=kind==='ordered_icons'?[ck,hint]:kind!=='none'?[...tiles,...(ref?[ref]:[])]:[];
 let loaded=elements.length>0;
 const asset=[];const cache=window.__sheinAssetReady||(window.__sheinAssetReady=new Map());
 for(const e of elements){
  const children=[e,...e.querySelectorAll('img,canvas')];
  for(const node of children){
   if(node.tagName==='IMG'){loaded=loaded&&node.complete&&node.naturalWidth>0;asset.push(node.currentSrc||node.src);}
   if(node.tagName==='CANVAS')loaded=loaded&&node.width>0&&node.height>0;
   const style=getComputedStyle(node);const urls=[...style.backgroundImage.matchAll(/url\(["']?(.*?)["']?\)/g)].map(m=>m[1]);
   for(const url of urls){asset.push(url);if(!cache.has(url)){const im=new Image();const item={ready:false};cache.set(url,item);im.onload=()=>{item.ready=true};im.onerror=()=>{item.failed=true};im.src=url;if(im.complete&&im.naturalWidth)item.ready=true;}loaded=loaded&&cache.get(url).ready;}
  }
 }
 loaded=loaded&&document.fonts.status==='loaded';
 const boxes=elements.map(rect);
 return {kind,instruction:orderedText||gridText||'',feedback,timeout,loaded,boxes,
  image:kind==='ordered_icons'?rect(ck):null,hint:kind==='ordered_icons'?rect(hint):null,
  tiles:kind.endsWith('grid')?tiles.map(rect):[],reference:ref?rect(ref):null,
  confirm:all('.ck-confirm-btn,.ck-confirm,.ck-submit-btn')[0]?rect(all('.ck-confirm-btn,.ck-confirm,.ck-submit-btn')[0]):null,
  assetKey:JSON.stringify([kind,orderedText||gridText||'',asset,boxes.map(b=>[b.x,b.y,b.width,b.height])]),
  human:texts.some(t=>/^I am human$/i.test(t))};
}'''


def crop_bytes(raw,box):
    image=Image.open(io.BytesIO(raw)).convert('RGB')
    result=image.crop((box['x'],box['y'],box['x']+box['width'],box['y']+box['height']))
    buffer=io.BytesIO();result.save(buffer,format='PNG');return buffer.getvalue()


def pixel_key(raw,state):
    digest=hashlib.sha256();digest.update(state['kind'].encode());digest.update(state['instruction'].encode())
    for box in state['boxes']:
        image=Image.open(io.BytesIO(crop_bytes(raw,box))).convert('RGB')
        if max(ImageStat.Stat(image).stddev)<7:return None
        digest.update(str(image.size).encode());digest.update(image.tobytes())
    return digest.hexdigest()


class Stability:
    def __init__(self,minimum_seconds=1.0):self.minimum=minimum_seconds;self.key=None;self.since=0;self.samples=0
    def observe(self,state,key,clock):
        if state['kind']=='none' or not state['loaded'] or state['feedback'] or not key:
            self.key=None;self.samples=0;return False
        current=(state['kind'],state['assetKey'],key)
        if current!=self.key:self.key=current;self.since=clock;self.samples=1;return False
        self.samples+=1
        return self.samples>=3 and clock-self.since>=self.minimum


async def wait_snapshot(page,ready_product,timeout=90,blocked_key=None,stop=lambda:False,capture=None):
    deadline=time.monotonic()+timeout;gate=Stability();last_capture=0.;transitions=[];previous_kind=None
    while time.monotonic()<deadline and not stop():
        if page.is_closed():raise RuntimeError('PRODUCT_TAB_CLOSED')
        if await ready_product():return {'product_ready':True,'transitions':transitions}
        state=await ui_evaluate(page,STATE)
        if state['kind']!=previous_kind:
            transitions.append({'kind':state['kind'],'at':time.time()});previous_kind=state['kind'];gate=Stability()
        if state['timeout']:return {'load_timeout':True,'transitions':transitions}
        if state['human'] and state['kind']=='none':
            human=page.get_by_text('I am human',exact=True)
            if await human.count() and await human.first.is_visible():await human.first.click()
        if state['kind']!='none' and state['loaded'] and not state['feedback'] and time.monotonic()-last_capture>=.5:
            raw=await capture() if capture else await page.screenshot(scale='css',timeout=20000)
            last_capture=time.monotonic();key=pixel_key(raw,state)
            if key==blocked_key:key=None
            if gate.observe(state,key,time.monotonic()):
                fresh=await ui_evaluate(page,STATE)
                if fresh['kind']==state['kind'] and fresh['assetKey']==state['assetKey'] and fresh['loaded'] and not fresh['feedback']:
                    return {'state':fresh,'raw':raw,'pixel_key':key,'stable_samples':gate.samples,'stable_seconds':time.monotonic()-gate.since,'transitions':transitions}
        elif state['feedback'] or not state['loaded']:gate.observe(state,None,time.monotonic())
        await asyncio.sleep(.25)
    return {'wait_timeout':True,'transitions':transitions}
