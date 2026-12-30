"""Bounded proxy profiles with explicit local model routing and evidence capture."""
import asyncio,csv,io,json,re,time,argparse,itertools,hashlib,shutil
from pathlib import Path
from contextlib import suppress
import torch,timm
from PIL import Image,ImageStat
from timm.data import ImageNetInfo,infer_imagenet_subset,create_transform,resolve_model_data_config
from playwright.async_api import async_playwright
from shein_verify import proxy_config,SHADOW_DIAGNOSTICS,CK_STATE,now,image_changed
from shein_model_config import ACTIVE_MODELS,require_active_model
from shein_pair_router import PAIR_MATCHERS,create_pair_matcher,match_reference_embedding
from shein_wordnet_labels import match_pretrained_label,require_wordnet
from shein_verdicts import is_final_validation_check,checked_attempts,accepted
from shein_captcha_archive import archive_profile,rebuild_index
from shein_resource_monitor import ResourceMonitor
from shein_pool_control import maintain_workers
from shein_recovery_policy import RecoveryBackoff,wait_with_stop,resolve_profile_directory
from shein_inference_scheduler import infer_with_timing
from shein_embedding_cache import install_embedding_cache
from shein_validation_wait import wait_for_validation_result
from shein_attempt_transition import refresh_rejected_challenge
from shein_challenge_lifecycle import CHALLENGE_FEEDBACK,ready_for_recognition
from shein_evidence_policy import full_evidence_enabled,save_outcome_image
from shein_browser_backend import launch_context,profile_directory,ui_evaluate,add_ui_init_script
MODELS=list(ACTIVE_MODELS)
from shein_click_geometry import screenshot_pixel_to_css,validate_component_point,require_stable_box

ROOT=Path('shein_smoke_vit_small')
GRID="""() => { const roots=[document,...(window.__sheinVisibleRoots||[])];
const text=roots.flatMap(r=>[...r.querySelectorAll('*')]).filter(e=>e.childElementCount===0).map(e=>e.textContent?.trim()||'').find(t=>/^Select the 3 images containing /i.test(t))||'';
const boxes=roots.flatMap(r=>[...r.querySelectorAll('img')]).map(e=>e.getBoundingClientRect().toJSON()).filter(b=>b.width>=70&&b.width<=125&&b.height>=70&&b.height<=125).sort((a,b)=>Math.round(a.y/10)-Math.round(b.y/10)||a.x-b.x);
const ready=roots.flatMap(r=>[...r.querySelectorAll('img')]).filter(e=>{const b=e.getBoundingClientRect();return b.width>=70&&b.width<=125&&b.height>=70&&b.height<=125;}).every(e=>e.complete&&e.naturalWidth>0);
const refs=roots.flatMap(r=>[...r.querySelectorAll('img')]).map(e=>e.getBoundingClientRect().toJSON()).filter(b=>b.width>=20&&b.width<=70&&b.height>=20&&b.height<=70&&boxes.length&&b.y<boxes[0].y&&b.x>boxes[0].x);
return {text,boxes,ready,reference:refs[0]||null}; }"""
ACCESS_TIMEOUT=r"""() => [document,...(window.__sheinVisibleRoots||[])].flatMap(r=>[...r.querySelectorAll('*')]).some(e=>{
 const b=e.getBoundingClientRect();return b.width>0&&b.height>0&&typeof e.innerText==='string'&&/access timed out[\s\S]*refresh the page/i.test(e.innerText);})"""


async def product_is_ready(page,info):
 if not await info.count() or not await info.is_visible():return False
 state=await ui_evaluate(page,CK_STATE)
 if state['image']:return False
 captions=await ui_evaluate(page,"""() => [document,...(window.__sheinVisibleRoots||[])].flatMap(r=>[...r.querySelectorAll('*')]).some(e=>{
  const b=e.getBoundingClientRect();return !e.childElementCount&&b.width>0&&b.height>0&&/^(select(?: the)? 3 images|please click|i am human$)/i.test(e.textContent.trim());})""")
 return not captions

def load(name):
 require_active_model(name)
 torch.set_num_threads(4);m=timm.create_model('hf-hub:timm/'+name,pretrained=True).eval()
 return m,ImageNetInfo(infer_imagenet_subset(m)),create_transform(**resolve_model_data_config(m),is_training=False)

def predict(engine,images,target):
 model,info,transform=engine
 with torch.inference_mode():scores=model(torch.stack([transform(im) for im in images])).softmax(-1)
 rows=[];picks=[]
 # Preserve the pretrained top-one label; interpret its original noun hierarchy.
 # No class list is added and no top-three forcing is allowed.
 for n,row in enumerate(scores,1):
  values,indices=row.topk(5);top=[{'label':info.index_to_description(i),'wnid':info.index_to_label_name(i),'probability':v} for i,v in zip(indices.tolist(),values.tolist())]
  evidence=match_pretrained_label(top[0]['wnid'],top[0]['label'],target)
  match=evidence['matched']
  if match:picks.append(n)
  rows.append({'tile':n,'top5':top,'target_match':match,'target_match_evidence':evidence})
 return rows,picks


def match_reference(engine,images,reference):
 model,info,transform=engine
 with torch.inference_mode():
  batch=torch.stack([transform(reference)]+[transform(im) for im in images])
  features=model.forward_head(model.forward_features(batch),pre_logits=True)
  features=torch.nn.functional.normalize(features,dim=-1)
  similarities=(features[1:]@features[0]).tolist()
 order=sorted(range(9),key=lambda i:similarities[i],reverse=True)
 rows=[{'tile':i+1,'reference_similarity':value} for i,value in enumerate(similarities)]
 return rows,sorted(i+1 for i in order[:3])

def match_ordered_icons(engine,body,hint,pair_matcher=None,recognition_view='binary',diagnostic_dir=None,diagnostic_attempt=None,localization_recovery='original'):
 import numpy as np
 import cv2
 from shein_local_vision import reference_symbols,normalize
 from shein_icon_segmentation import contrast_components_v2
 from shein_localization_gate import assess_localization
 model,info,transform=engine
 answer=Image.open(io.BytesIO(body)).convert('RGB');reference=Image.open(io.BytesIO(hint)).convert('RGB')
 refs=reference_symbols(np.uint8(cv2.cvtColor(np.array(reference),cv2.COLOR_RGB2GRAY)<100)*255)
 targets=contrast_components_v2(np.array(answer))
 recovery=None
 if localization_recovery=='recovered':
  from shein_localization_repair import recovered_components
  targets,recovery=recovered_components(np.array(answer),len(refs))
 elif localization_recovery!='original':raise ValueError('Unknown localization recovery policy')
 gate=assess_localization(targets,len(refs),answer.size)
 details=[{k:v for k,v in target.items() if k!='mask'} for target in targets]
 if not gate['eligible_for_further_review']:
  return {'status':'components_uncertain','references':len(refs),'targets':len(targets),'localization_gate':gate,'components':details},[]
 if pair_matcher is not None:
  viewed=targets
  if recognition_view=='ink':
   from shein_recognition_masks import recognition_mask
   from shein_recognition_views import normalized_ink,symbol_view
   viewed=[]
   for index,target in enumerate(targets):
    recovered,detail=recognition_mask(np.array(answer),target)
    box=detail.get('recognition_box',target['box'])
    recognition_image=normalized_ink(np.array(answer),recovered,box)
    value={**target,'recognition_mask':recovered,'recognition_image':recognition_image}
    viewed.append(value);details[index]['recognition_recovery']=detail
    if diagnostic_dir is not None:
     Image.fromarray(symbol_view({'mask':recovered,'recognition_image':recognition_image})).save(Path(diagnostic_dir)/f'model_input_{diagnostic_attempt}_{index+1}.png')
  evidence=pair_matcher.match(refs,viewed)
  if evidence.get('status')!='candidate':return {'status':'pair_match_ambiguous','evidence':evidence,'localization_gate':gate,'components':details},[]
  chosen=evidence['assignment']
  if sorted(chosen)!=list(range(len(targets))):raise ValueError('Pair matcher did not return a one-to-one assignment')
  for target in targets:validate_component_point(target)
  points=[{'x':targets[j]['click_point'][0],'y':targets[j]['click_point'][1],'clearance_px':targets[j]['click_clearance_px']} for j in chosen]
  return {**evidence,'status':'experimental_candidate','reference_count':len(refs),'target_count':len(targets),
    'points':points,'segmentation':'contrast_components_v2','localization_gate':gate,'localization_recovery':recovery,'components':details,'calibrated':False},points
 def black_symbol(mask):
  canvas=normalize(mask,side=128)
  return Image.fromarray(255-canvas).convert('RGB')
 images=[black_symbol(r['mask']) for r in refs]
 for target in targets:
  image=black_symbol(target['mask'])
  for angle in range(0,360,45):images.append(image.rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor='white'))
 features=[]
 with torch.inference_mode():
  for start in range(0,len(images),8):
   batch=torch.stack([transform(im) for im in images[start:start+8]])
   f=model.forward_head(model.forward_features(batch),pre_logits=True)
   features.append(torch.nn.functional.normalize(f,dim=-1))
 f=torch.cat(features);similarities=f[:len(refs)]@f[len(refs):].T
 scores=similarities.reshape(len(refs),len(targets),8).max(-1).values.cpu().numpy()
 options=sorted(((sum(scores[i,j] for i,j in enumerate(choice)),choice)
   for choice in itertools.permutations(range(len(targets)),len(refs))),reverse=True)
 chosen=options[0][1];margin=float((options[0][0]-options[1][0])/len(refs)) if len(options)>1 else 1
 for target in targets:validate_component_point(target)
 points=[{'x':targets[j]['click_point'][0],'y':targets[j]['click_point'][1],
          'clearance_px':targets[j]['click_clearance_px']} for j in chosen]
 return {'status':'experimental_candidate','method':'pretrained_features_on_segmented_icons_rotation_bank',
         'reference_count':len(refs),'target_count':len(targets),'scores':scores.tolist(),'assignment_margin':margin,
         'points':points,'all_points_inside_segmented_foreground':True,
         'segmentation':'contrast_components_v2','localization_gate':gate,'components':details,
         'calibrated':False},points

async def run():
 ROOT.mkdir(exist_ok=True)
 if (ROOT/'run_protocol.json').exists() or (ROOT/'results.json').exists():
  raise RuntimeError('Output already contains a run. Choose a new output directory to preserve original evidence.')
 if not (ROOT/'runtime_control.json').exists():
  (ROOT/'runtime_control.json').write_text(json.dumps({'evidence_level':'minimal'},indent=2),encoding='utf-8')
 require_wordnet()
 snapshot=ROOT/'frozen_source';snapshot.mkdir(exist_ok=True)
 sources=['shein_live25_models.py','shein_pair_router.py','shein_pair_fusion.py','shein_icon_matchers.py',
          'shein_icon_segmentation.py','shein_click_geometry.py','shein_localization_gate.py',
          'shein_model_config.py','shein_wordnet_labels.py','shein_verdicts.py','shein_local_vision.py',
          'shein_captcha_archive.py','shein_mobileclip_grid.py','shein_resource_monitor.py','shein_pool_control.py',
          'shein_small_embedding_matchers.py','shein_dino_adapter.py','shein_recognition_masks.py','shein_recognition_views.py',
          'shein_recovery_policy.py','shein_inference_scheduler.py','shein_embedding_cache.py','shein_localization_repair.py','shein_validation_wait.py','shein_attempt_transition.py','shein_challenge_lifecycle.py','shein_evidence_policy.py','shein_browser_backend.py']
 hashes={}
 for filename in sources:
  shutil.copyfile(filename,snapshot/filename);hashes[filename]=hashlib.sha256((snapshot/filename).read_bytes()).hexdigest()
 protocol={'mode':'continuous_proxy_worker_pool' if ARGS.continuous else 'bounded_shared_session_local_models','grid_classifier':MODELS[0],
   'browser_backend':ARGS.browser,
   'pair_matcher':ARGS.pair_matcher,'reference_encoder':ARGS.reference_matcher,
   'profiles_per_round':ARGS.profiles_per_round,'rounds':ARGS.rounds,'max_submissions':None if ARGS.continuous else ARGS.max_submissions,
   'source_snapshot_dir':snapshot.name,'source_sha256':hashes,'wordnet_version':require_wordnet(),
   'final_check_filter':'/identity/validation/check only; single/check excluded',
   'response_attribution':'attempt captured when request was sent',
   'load_recovery_policy':{'wait_seconds':[0,5,10,20,40,60],'maximum_wait_seconds':60,
     'reset_only_after_rendered_challenge_ready':True,'preserve_profile_storage_and_proxy':True,
     'load_failures_count_as_answer_submissions':False,'recycle_after_consecutive_load_failures':ARGS.recycle_unready_after},
   'arguments':vars(ARGS)}
 (ROOT/'run_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 proxies=json.loads(Path('.shein-secrets.json').read_text(encoding='utf-8-sig'))['proxies']
 selected_proxies=[number-1 for number in ARGS.proxy_indices] if ARGS.proxy_indices else list(range(len(proxies)))
 if len(set(selected_proxies))!=len(selected_proxies) or any(i<0 or i>=len(proxies) for i in selected_proxies):
  raise ValueError('Proxy indices must be distinct configured1-basedslots')
 protocol['selected_proxy_slots']=[i+1 for i in selected_proxies]
 with open('SHEIN_US_fashion_campaigns_Q1_spring_2027.csv',encoding='utf-8-sig',newline='') as fp:
  target_urls=[r['shein_us_url'] for r in csv.DictReader(fp) if r['shein_us_url'].startswith('https://us.shein.com/')]
 if not target_urls:raise RuntimeError('No SHEIN US product URLs in the input CSV')
 if ARGS.product_urls_file:
  target_urls=json.loads(Path(ARGS.product_urls_file).read_text(encoding='utf-8-sig'))
  if not isinstance(target_urls,list) or not target_urls or any(not isinstance(url,str) or not url.startswith('https://us.shein.com/') for url in target_urls):
   raise ValueError('Comparison URLs must be an explicit list of SHEINUSproduct URLs')
  protocol['product_urls_sha256']=hashlib.sha256(Path(ARGS.product_urls_file).read_bytes()).hexdigest()
 resumed={}
 if ARGS.resume_from:
  previous=Path(ARGS.resume_from).resolve()
  if not previous.is_relative_to(Path.cwd().resolve()):raise ValueError('Resume source must be a task directory in this workspace')
  previous_rows=json.loads((previous/'results.json').read_text())
  for prior in sorted(previous_rows,key=lambda r:r['profile']):
   if prior.get('product_visible'):continue
   try:directory=resolve_profile_directory(previous,prior,Path.cwd())
   except ValueError as exc:
    print('RESUME_STORAGE_ERROR '+str(prior['profile'])+' '+str(exc),flush=True);continue
   resumed[prior['proxy_index']-1]={'directory':str(directory),'profile':prior['profile'],
    'product_url':prior['product_url'],'previous_submissions':prior['visual_submissions']}
  protocol['resumed_proxy_slots']={str(i+1):{'source_profile':v['profile'],'previous_submissions':v['previous_submissions']} for i,v in resumed.items()}
 engines={};locks={};results={};contexts=[];batch_results=[];launch_slots=asyncio.Semaphore(ARGS.launch_parallelism)
 run_started=time.perf_counter()
 icon_slots=asyncio.Semaphore(ARGS.inference_workers)
 resources=ResourceMonitor(ROOT,ARGS.reserve_ram_gib);resources.start()
 protocol['resource_policy']={'requested_concurrent_profiles':ARGS.profiles_per_round,
   'reserve_ram_gib':resources.reserve_gib,'launch_parallelism':ARGS.launch_parallelism,
   'hold_completed_profiles_until_batch_end':ARGS.hold_profiles,'configured_proxy_count':len(proxies)}
 for name in MODELS:
  print('Loading '+name,flush=True);engines[name]=await asyncio.to_thread(load,name);locks[name]=asyncio.Lock()
 pair_engine=None
 if ARGS.pair_matcher!='vit_small':
  print('Loading shared pair matcher '+ARGS.pair_matcher,flush=True)
  pair_engine=await asyncio.to_thread(create_pair_matcher,ARGS.pair_matcher,ARGS.pair_artifact or None)
 if pair_engine is not None:
  image_engines=([pair_engine.adapted,pair_engine.base] if hasattr(pair_engine,'adapted') else [pair_engine])
  for image_engine in image_engines:
   if hasattr(image_engine,'encode'):
    image_engine.inference_batch_size=ARGS.inference_batch_size
    if ARGS.embedding_cache:install_embedding_cache(image_engine,ARGS.embedding_cache,ARGS.inference_batch_size)
 protocol['inference_policy']={'ordered_icon_workers':ARGS.inference_workers,'image_batch_size':ARGS.inference_batch_size,
   'embedding_cache_capacity_per_encoder':ARGS.embedding_cache,'cache_identity':'exact_preprocessed_pixels_and_immutable_encoder_instance',
   'grid_prediction_lock_preserved':True,'queue_and_compute_timing_saved_per_attempt':True,
   'torch_cpu_threads':ARGS.torch_threads}
 protocol['validation_wait_policy']={'maximum_seconds':15,'poll_interval_seconds':.25,
   'wake_on_attributed_final_response':True,'exit_on_final_rejection':True,
   'accepted_response_still_requires_product_visibility':True,'click_delay_ms':400}
 protocol['bounded_trial_policy']={'profile_timeout_seconds':ARGS.profile_timeout,
   'challenge_ready_timeout_seconds':ARGS.challenge_ready_timeout,
   'close_completed_profiles_without_fixed_delay':True,'archive_index_rebuilt_at_run_end':True,
   'refresh_same_profile_before_retry_after_final_rejection':not ARGS.retry_in_same_session}
 protocol['continuous_profile_policy']={'maximum_allocated_profiles':ARGS.max_profiles,
   'answer_attempt_limit_per_profile':None,'total_profile_timeout_seconds':None,
   'replace_only_after_product_access':True,'full_page_reload_after_rejection':False,
   'full_page_reload_only_on_visible_access_timeout_or_resource_load_failure':True,
   'wait_for_feedback_overlay_before_recognition':True}
 protocol['evidence_policy']={'default':'minimal','control_file':'runtime_control.json',
   'original_challenge_and_model_inputs_retained':True,'click_coordinates_logged_as_json':True,
   'per_click_and_intermediate_model_images':'full mode only',
   'repeated_error_screenshot':'first occurrence of each final code only',
   'product_photo_required_for_pass':True}
 reference_engine=pair_engine
 reference_name=getattr(pair_engine,'reference_name',ARGS.pair_matcher)
 if ARGS.reference_matcher!='pair_matcher':
  reference_name=ARGS.reference_matcher
  if ARGS.reference_matcher==ARGS.pair_matcher:reference_engine=pair_engine
  elif ARGS.reference_matcher=='mobileclip2_s0' and hasattr(pair_engine,'left'):reference_engine=pair_engine.left
  else:reference_engine=await asyncio.to_thread(create_pair_matcher,ARGS.reference_matcher)
 protocol['reference_encoder']=reference_name
 if ARGS.pair_artifact:
  model_snapshot=ROOT/'frozen_model';model_snapshot.mkdir(exist_ok=True)
  artifact=Path(ARGS.pair_artifact);model_hashes={}
  for relative in ['protocol.json','promotion.json','reference_domain.json','reference_domain.npz',
                   'best_adapter/adapter_config.json','best_adapter/adapter_model.safetensors']:
   source=artifact/relative;destination=model_snapshot/relative;destination.parent.mkdir(parents=True,exist_ok=True)
   shutil.copyfile(source,destination);model_hashes[relative]=hashlib.sha256(destination.read_bytes()).hexdigest()
  protocol['model_snapshot_dir']=model_snapshot.name;protocol['model_artifact_sha256']=model_hashes
 text_fallback=None
 if ARGS.text_grid_fallback=='mobileclip2_s0':
  from shein_mobileclip_grid import MobileClipTextGrid
  shared_s0=reference_engine if reference_name=='mobileclip2_s0' else None
  if shared_s0 is None and hasattr(pair_engine,'left'):shared_s0=pair_engine.left
  if shared_s0 is None:shared_s0=await asyncio.to_thread(create_pair_matcher,'mobileclip2_s0')
  print('Loading shared MobileCLIP2-S0 contrastive text-grid fallback',flush=True)
  text_fallback=await asyncio.to_thread(MobileClipTextGrid,shared_s0)
  protocol['text_fallback']={'name':text_fallback.name,'parameters':text_fallback.parameters,
    'shared_visual_parameters':text_fallback.visual_parameters,
    'additional_text_parameters':text_fallback.parameters-text_fallback.visual_parameters}
 torch.set_num_threads(ARGS.torch_threads)
 (ROOT/'run_protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 if ARGS.handover_gate:
  (ROOT/'handover_plan.json').write_text(json.dumps({'ready':True,'proxy_slots':{str(i+1):v for i,v in resumed.items()}},indent=2),encoding='utf-8')
 def save():
  rows=[results[n] for n in sorted(results)]
  (ROOT/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
  (ROOT/'trial_progress.json').write_text(json.dumps({'requested_rounds':ARGS.rounds,
    'profiles_per_round':ARGS.profiles_per_round,'requested_profiles':ARGS.max_profiles if ARGS.continuous else ARGS.rounds*ARGS.profiles_per_round,
    'allocated_profiles':len(rows),'completed_profiles':sum(bool(r.get('product_visible')) if ARGS.continuous else bool(r.get('finished_at')) for r in rows),
    'completed_rounds':sum(bool(r.get('product_visible')) for r in rows)//ARGS.profiles_per_round if ARGS.continuous else len(batch_results),'elapsed_seconds':time.perf_counter()-run_started,
    'confirmed_passes':sum(bool(r.get('passed')) for r in rows),
    'direct_access':sum(bool(r.get('product_visible')) and not r.get('passed') for r in rows)},indent=2),encoding='utf-8')
  if rows:
   with (ROOT/'results.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 last_index_update=0
 pool_stopped=lambda:(ROOT/'STOP_POOL').exists() or (ROOT/'TARGET_REACHED').exists()
 async with async_playwright() as pw:
  async def test(n,proxy_slot=None):
   name=MODELS[n%len(MODELS)];selection_index=((n if proxy_slot is None else proxy_slot)+ARGS.proxy_offset)%len(selected_proxies)
   pindex=selected_proxies[selection_index];folder=ROOT/f'profile_{n+1:02}';folder.mkdir(exist_ok=True)
   product_index=selection_index if ARGS.product_urls_file else n
   target_url=target_urls[product_index%len(target_urls)] if ARGS.rotate_products or ARGS.product_urls_file else target_urls[0]
   prior=resumed.get(pindex) if n<ARGS.profiles_per_round else None
   user_data_dir=str(profile_directory(folder,ARGS.browser))
   if prior:user_data_dir=prior['directory'];target_url=prior['product_url']
   row={'profile':n+1,'round':n//ARGS.profiles_per_round+1,'model':name,'pair_matcher':ARGS.pair_matcher,'answer_engine':'','proxy_index':pindex+1,'proxy_reused':n>=len(selected_proxies),'status':'starting','visual_submissions':0,'passed':False,'product_visible':False,'challenge_visible':False,'final_code':'','reason':'','product_url':target_url,'browser_backend':ARGS.browser,
     'resumed_from_profile':prior['profile'] if prior else None,'previous_model_submissions':prior['previous_submissions'] if prior else 0,
     'browser_profile_dir':str(Path(user_data_dir).resolve()),'recycle_for_load_failure':False,
     'started_at':now(),'finished_at':'','elapsed_seconds':None,'evidence_level':'minimal'}
   profile_started=time.perf_counter()
   if (folder/'result.json').exists():
    row.update(json.loads((folder/'result.json').read_text()));row['status']='recovering_same_profile';row['reason']=''
   results[n]=row;save();page=None;context=None;attempt=None;pointer_events=[];request_attempts={};request_started={}
   final_response_signal=asyncio.Event()
   read_previous=lambda filename:json.loads((folder/filename).read_text()) if (folder/filename).exists() else []
   events=read_previous('events.json');click_trace=read_previous('click_trace.json');grid_click_trace=read_previous('grid_click_trace.json')
   recovery=RecoveryBackoff();resource_failure_pending=False;blocked_body=None;blocked_grid=None
   full_evidence=full_evidence_enabled(ROOT);saved_outcome_codes=set()
   first_round=max((int(p.stem.split('_')[-1]) for p in folder.glob('challenge_*.png')),default=0)
   async def prepare_bounded_retry(number):
    nonlocal attempt
    if ARGS.continuous or ARGS.retry_in_same_session:return
    async def refresh():
     nonlocal attempt
     attempt=None
     await page.reload(wait_until='domcontentloaded',timeout=60000)
    transition=await refresh_rejected_challenge(events,number,refresh,number<ARGS.max_submissions)
    (folder/f'challenge_transition_{number}.json').write_text(json.dumps(transition,indent=2),encoding='utf-8')
   async def checkpoint(number,reason=''):
    nonlocal attempt,last_index_update
    row['visual_submissions']=len(checked_attempts(events))
    checked=[e for e in events if is_final_validation_check(e) and e.get('attempt') is not None]
    if checked:row['final_code']=str(checked[-1]['code'])
    row['status']='retrying_same_session';row['reason']=reason
    (folder/'result.json').write_text(json.dumps(row,indent=2));save()
    archive_profile(folder,ROOT,{number})
    if time.monotonic()-last_index_update>60:
     rebuild_index();last_index_update=time.monotonic()
   try:
    async with asyncio.timeout(None if ARGS.continuous else ARGS.profile_timeout):
     if ARGS.handover_gate and n<ARGS.profiles_per_round:
      ready=ROOT/f'PROXY_READY_{pindex+1:02}'
      row['status']='waiting_for_profile_handover';save()
      while not ready.exists():
       if pool_stopped():row['status']='stopped_before_handover';return row
       await asyncio.sleep(.2)
     async with launch_slots:
      await resources.wait_for_launch_memory()
      context=await launch_context(pw,ARGS.browser,user_data_dir,proxy_config(proxies[pindex]),background=ARGS.background_profiles)
      contexts.append(context);resources.opened(context);await add_ui_init_script(context,SHADOW_DIAGNOSTICS,ARGS.browser)
      page=context.pages[0] if context.pages else await context.new_page();page.set_default_timeout(12000)
      page._shein_browser_backend=ARGS.browser
      await page.expose_binding('__sheinAuditPointer',lambda source,event:pointer_events.append(event))
      await page.add_init_script("for(const type of ['pointerdown','click'])window.addEventListener(type,e=>window.__sheinAuditPointer({type,x:e.clientX,y:e.clientY,isTrusted:e.isTrusted,time:Date.now()}),true)")
     print(f'OPEN {n+1:02} text_model={name} ordered_model={ARGS.pair_matcher} reference_model={reference_name} proxy={pindex+1}',flush=True)
     (ROOT/f'PROFILE_OPEN_{pindex+1:02}.json').write_text(json.dumps({'profile':n+1,'proxy_index':pindex+1,'browser_profile_dir':str(Path(user_data_dir).resolve()),'opened_at':now()}),encoding='utf-8')
     def track_request(request):
      if '/risk/verify/' in request.url:
       request_attempts[request]=attempt;request_started[request]=time.perf_counter()
     async def log(response):
      nonlocal resource_failure_pending
      if '/risk/verify/' not in response.url:return
      sent_attempt=request_attempts.pop(response.request,None)
      started=request_started.pop(response.request,None)
      with suppress(Exception):
       try:d=await response.json()
       except Exception:d={}
       event={'time':now(),'path':response.url.split('?')[0].split('us.shein.com')[-1],'attempt':sent_attempt,
         'http_status':response.status,'request_seconds':time.perf_counter()-started if started is not None else None,
         'code':d.get('code'),'message':d.get('msg'),'successful':d.get('successful')};events.append(event)
       (folder/'events.json').write_text(json.dumps(events,indent=2))
       if event['path'].endswith('/identity/validation/resources'):
        resource_failure_pending=str(event['code'])!='0'
       if sent_attempt is not None and is_final_validation_check(event):
        final_response_signal.set()
        if full_evidence:
         safe_code=re.sub('[^a-zA-Z0-9_-]','_',str(event['code']))[:20]
         await page.screenshot(path=str(folder/f'response_{sent_attempt}_{len(events)}_code_{safe_code}.png'),scale='css')
     page.on('request',track_request);page.on('response',log)
     proxy_check={'proxy_index':pindex+1,'checked_at':now(),'source':'same_browser_page','direct_fallback':False}
     proxy_started=time.perf_counter()
     try:
      await page.goto('https://api.ipify.org?format=json',wait_until='domcontentloaded',timeout=12000)
      proxy_check.update(ok=True,egress_ip=json.loads(await page.locator('body').inner_text())['ip'])
     except Exception as exc:
      proxy_check.update(ok=False,error_type=type(exc).__name__)
     proxy_check['seconds']=time.perf_counter()-proxy_started
     (folder/'proxy_check.json').write_text(json.dumps(proxy_check,indent=2),encoding='utf-8')
     print('BROWSER_PROXY '+json.dumps(proxy_check),flush=True)
     await page.goto(target_url,wait_until='domcontentloaded',timeout=60000);await page.wait_for_timeout(3000)
     rounds=itertools.count(first_round) if ARGS.continuous else range(ARGS.max_submissions)
     for round_no in rounds:
      full_evidence=full_evidence_enabled(ROOT);row['evidence_level']='full' if full_evidence else 'minimal'
      if ARGS.continuous and pool_stopped():row['status']='stopped_by_marker';break
      attempt=None
      info=page.get_by_role('region',name='Product information',exact=True)
      if await product_is_ready(page,info):break
      human=page.get_by_text('I am human',exact=True)
      if await human.count() and await human.first.is_visible():await human.first.click()
      grid=None;challenge_ready=False
      human_clicked=False
      ready_deadline=time.monotonic()+ARGS.challenge_ready_timeout
      while time.monotonic()<ready_deadline:
       if ARGS.continuous and pool_stopped():break
       await page.wait_for_timeout(500)
       try:
        if await ui_evaluate(page,ACCESS_TIMEOUT):
         delay=recovery.failed_load()
         timeout_event={'time':now(),'next_attempt':round_no+1,'reason':'access_timed_out_visible','action':'refresh_same_profile',
           'cooldown_seconds':delay,'consecutive_load_failures':recovery.consecutive_failures}
         timeout_path=folder/'access_timeouts.json'
         timeout_log=json.loads(timeout_path.read_text()) if timeout_path.exists() else []
         timeout_log.append(timeout_event);timeout_path.write_text(json.dumps(timeout_log,indent=2))
         await page.screenshot(path=str(folder/f'access_timeout_{round_no+1}_{int(time.time())}.png'),scale='css')
         if recovery.should_recycle(ARGS.recycle_unready_after):
          row['recycle_for_load_failure']=True;row['status']='load_session_recycle_requested'
          row['reason']=f'{recovery.consecutive_failures} consecutive page-load failures; retained all evidence; not a model pass.'
          break
         row['status']='waiting_before_timeout_refresh';row['reason']=f'Load timeout; retry in {delay} seconds in the same browser profile.';save()
         if not await wait_with_stop(delay,pool_stopped):break
         attempt=None
         resource_failure_pending=False
         await page.reload(wait_until='domcontentloaded',timeout=60000)
         human_clicked=False;grid=None
         await page.wait_for_timeout(2000)
         continue
        if await product_is_ready(page,info):break
        feedback=await ui_evaluate(page,CHALLENGE_FEEDBACK)
        if feedback:
         if row['status']!='waiting_for_challenge_transition' or row['reason']!=feedback[0]:
          row['status']='waiting_for_challenge_transition';row['reason']=feedback[0];save()
         continue
        human=page.get_by_text('I am human',exact=True)
        if not human_clicked and await human.count() and await human.first.is_visible():
         await human.first.click();human_clicked=True
        grid=await ui_evaluate(page,GRID)
       except Exception:
        if page.is_closed():raise
        continue
       if len(grid['boxes'])==9 and grid['ready']:
        candidate=await page.screenshot(scale='css')
        if blocked_grid and not image_changed(blocked_grid,candidate):continue
        recovery.ready()
        await page.wait_for_timeout(1500)
        challenge_ready=True;blocked_grid=None
        break
       ck=await ui_evaluate(page,CK_STATE)
       if ck['image'] and ck['hint']:
        clip=lambda b:{k:b[k] for k in ('x','y','width','height')}
        body=await page.screenshot(scale="css",clip=clip(ck['image']));hint=await page.screenshot(scale="css",clip=clip(ck['hint']))
        has_content=min(max(ImageStat.Stat(Image.open(io.BytesIO(v)).convert('RGB')).stddev) for v in [body,hint])>12
        unchanged=bool(blocked_body and not image_changed(blocked_body,body))
        if ready_for_recognition(feedback,has_content,unchanged):
         recovery.ready()
         challenge_ready=True;blocked_body=None
         break
       if resource_failure_pending:
        delay=recovery.failed_load();resource_failure_pending=False
        event={'time':now(),'next_attempt':round_no+1,'reason':'challenge_resources_not_available',
          'action':'refresh_same_profile','cooldown_seconds':delay,'consecutive_load_failures':recovery.consecutive_failures}
        path=folder/'resource_load_recovery.json';history=json.loads(path.read_text()) if path.exists() else []
        history.append(event);path.write_text(json.dumps(history,indent=2))
        await page.screenshot(path=str(folder/f'resource_load_error_{round_no+1}_{int(time.time())}.png'),scale='css')
        if recovery.should_recycle(ARGS.recycle_unready_after):
         row['recycle_for_load_failure']=True;row['status']='load_session_recycle_requested'
         row['reason']=f'{recovery.consecutive_failures} consecutive challenge-resource failures; not a model pass.'
         break
        row['status']='waiting_before_resource_refresh';row['reason']=f'Challenge resource load failed; retry in {delay} seconds.';save()
        if not await wait_with_stop(delay,pool_stopped):break
        attempt=None
        await page.reload(wait_until='domcontentloaded',timeout=60000);human_clicked=False;grid=None
        await page.wait_for_timeout(2000)
      if ARGS.continuous and pool_stopped():row['status']='stopped_by_marker';break
      if row['recycle_for_load_failure']:break
      if await product_is_ready(page,info):break
      if ARGS.continuous and not challenge_ready:
       await checkpoint(round_no+1,'Waiting in the same profile for a new rendered challenge; no page reload.')
       continue
      raw=await page.screenshot(scale="css");(folder/f'challenge_{round_no+1}.png').write_bytes(raw)
      ck=await ui_evaluate(page,CK_STATE)
      (folder/f'ui_state_{round_no+1}.json').write_text(json.dumps({'grid':grid,'ordered_ui':ck,'captured_before_recognition':True},indent=2))
      if ck['image'] and ck['hint']:
       clip=lambda b:{k:b[k] for k in ('x','y','width','height')}
       body=await page.screenshot(scale="css",clip=clip(ck['image']));hint=await page.screenshot(scale="css",clip=clip(ck['hint']))
       (folder/f'body_{round_no+1}.png').write_bytes(body);(folder/f'hint_{round_no+1}.png').write_bytes(hint)
       row['answer_engine']=name if pair_engine is None else ARGS.pair_matcher;row['model']=row['answer_engine']
       inference,timing=await infer_with_timing(icon_slots,match_ordered_icons,engines[name],body,hint,pair_engine,ARGS.recognition_view,folder if full_evidence else None,round_no+1,ARGS.localization_recovery)
       prediction,points=inference
       (folder/f'prediction_{round_no+1}.json').write_text(json.dumps({'model':row['answer_engine'],'target':'ordered_icons','evidence_level':row['evidence_level'],'source':'local_pair_matching_no_assistant','image_box':ck['image'],'reference_box':ck['hint'],'body_png_size':Image.open(io.BytesIO(body)).size,'predictions':prediction,'points':points,'inference_timing':timing},indent=2))
       if not points:
        blocked_body=body
        row['status']='recognition_uncertain';row['reason']='Icon segmentation did not yield a valid assignment.'
        if ARGS.continuous:await checkpoint(round_no+1,row['reason']);continue
        break
       if ARGS.capture_only or not ARGS.submit_ordered_icons:
        row['status']='localization_review_required'
        row['reason']='Foreground-interior points saved, but automatic ordered-icon clicks are disabled until live localization is validated.'
        if ARGS.continuous:await checkpoint(round_no+1,row['reason']);continue
        break
       if image_changed(body,await page.screenshot(scale="css",clip=clip(ck['image']))):
        if ARGS.continuous:await checkpoint(round_no+1,'Icon puzzle changed before submission');continue
        raise RuntimeError('Icon puzzle changed before submission')
       if full_evidence:await page.screenshot(path=str(folder/f'before_submit_{round_no+1}.png'),scale='css')
       attempt=round_no+1
       for point_index,point in enumerate(points,1):
        current=await ui_evaluate(page,CK_STATE)
        require_stable_box(ck['image'],current.get('image'))
        mapped=screenshot_pixel_to_css(point,Image.open(io.BytesIO(body)).size,current['image'])
        observation_start=len(pointer_events)
        await page.mouse.click(mapped['x'],mapped['y']);await page.wait_for_timeout(400)
        observed=[e for e in pointer_events[observation_start:] if e['type']=='pointerdown']
        observed_clicks=[e for e in pointer_events[observation_start:] if e['type']=='click']
        error=min((max(abs(e['x']-mapped['x']),abs(e['y']-mapped['y'])) for e in observed),default=None)
        click_error=min((max(abs(e['x']-mapped['x']),abs(e['y']-mapped['y'])) for e in observed_clicks),default=None)
        pixels=Image.open(io.BytesIO(body)).convert('RGB')
        click_trace.append({'attempt':attempt,'point_index':point_index,'source_point':point,'expected_css':mapped,
          'observed_pointerdowns':observed,'coordinate_error_css':error,'observed_clicks':observed_clicks,'click_coordinate_error_css':click_error,'source_pixel_rgb':pixels.getpixel((round(point['x']),round(point['y'])))})
        (folder/'click_trace.json').write_text(json.dumps(click_trace,indent=2))
        if full_evidence:await page.screenshot(path=str(folder/f'clicked_{attempt}_{point_index}.png'),scale='css')
        if error is None or error>1 or click_error is None or click_error>1:raise RuntimeError('Mouse coordinate event not confirmed; stopped before next point')
       state=await ui_evaluate(page,CK_STATE)
       if state['confirm']:
        b=state['confirm'];await page.mouse.click(b['x']+b['width']/2,b['y']+b['height']/2)
       wait_timing=await wait_for_validation_result(events,attempt,lambda:product_is_ready(page,info),final_response_signal,
         stop=pool_stopped if ARGS.continuous else None)
       (folder/f'validation_wait_{attempt}.json').write_text(json.dumps(wait_timing,indent=2),encoding='utf-8')
       final_checks=checked_attempts(events).get(attempt,[])
       if save_outcome_image(events,attempt,saved_outcome_codes,full_evidence):
        await page.screenshot(path=str(folder/f'after_submit_{round_no+1}.png'),scale='css')
       if final_checks:
        row['visual_submissions']+=1
       else:
        row['status']='clicks_without_server_submission';row['reason']='Clicks produced no check response; not counted as submitted CAPTCHA.'
        if ARGS.continuous:await checkpoint(round_no+1,row['reason']);continue
        break
       if ARGS.continuous:await checkpoint(round_no+1)
       await prepare_bounded_retry(round_no+1)
       continue
      if not grid or len(grid['boxes'])!=9 or not grid['ready'] or not (grid['text'] or grid['reference']):
       row['status']='unsupported_or_not_ready';row['reason']='No supported challenge became ready. Original screenshot saved; no visual answer submitted.'
       if ARGS.continuous:await checkpoint(round_no+1,row['reason']);continue
       break
      target=re.sub(r'^Select the 3 images containing\s+','',grid['text'],flags=re.I).strip(' .!?')
      im=Image.open(io.BytesIO(raw)).convert('RGB');boxes=grid['boxes'];images=[im.crop((b['x'],b['y'],b['x']+b['width'],b['y']+b['height'])) for b in boxes]
      if full_evidence:
       for tile,image in enumerate(images,1):image.save(folder/f'tile_{round_no+1}_{tile}.png')
      fallback_details=None;initial_prediction=None;grid_queued=time.perf_counter()
      async with locks[name]:
       grid_started=time.perf_counter()
       if grid['text']:
        row['answer_engine']=name;row['model']=name
        pred,picks=await asyncio.to_thread(predict,engines[name],images,target)
        if len(picks)!=3 and text_fallback is not None:
         initial_prediction={'model':name,'predictions':pred,'picks':picks}
         pred,picks,fallback_details=await asyncio.to_thread(text_fallback.predict,images,target,pred)
         row['answer_engine']=text_fallback.name;row['model']=text_fallback.name
       else:
        b=grid['reference'];reference=im.crop((b['x'],b['y'],b['x']+b['width'],b['y']+b['height']))
        if reference_engine is not None and hasattr(reference_engine,'encode'):
         pred,picks=await asyncio.to_thread(match_reference_embedding,reference_engine,images,reference)
         row['answer_engine']=reference_name;row['model']=row['answer_engine']
        else:
         pred,picks=await asyncio.to_thread(match_reference,engines[name],images,reference)
         row['answer_engine']=name;row['model']=name
        target='visual_reference_from_page'
      grid_finished=time.perf_counter()
      grid_timing={'queue_seconds':grid_started-grid_queued,'compute_seconds':grid_finished-grid_started,'total_seconds':grid_finished-grid_queued}
      (folder/f'prediction_{round_no+1}.json').write_text(json.dumps({'model':row['answer_engine'],'target':target,'evidence_level':row['evidence_level'],'predictions':pred,'picks':picks,'inference_timing':grid_timing,
        'source':'local_mobileclip_text_contrast_experimental' if fallback_details else 'unchanged_model_top1_wordnet_noun_ancestry' if grid['text'] else 'local_image_reference_similarity_experimental',
        'grid_boxes':boxes,'reference_box':grid['reference'],'initial_prediction':initial_prediction,'fallback_details':fallback_details},indent=2))
      if ARGS.capture_only:
       row['status']='capture_only';row['reason']='Prediction saved without clicking an answer.';break
      if len(picks)!=3:
       blocked_grid=raw
       row['status']='recognition_uncertain';row['reason']=f'Model matched {len(picks)} tiles; exactly 3 required. No forced answer.'
       if ARGS.continuous:await checkpoint(round_no+1,row['reason']);continue
       break
      before_submit=await page.screenshot(scale='css')
      if full_evidence:(folder/f'before_submit_{round_no+1}.png').write_bytes(before_submit)
      if image_changed(raw,before_submit):
       if ARGS.continuous:await checkpoint(round_no+1,'Grid changed before submission');continue
       raise RuntimeError('Puzzle changed before submission')
      attempt=round_no+1
      for pick in picks:
       current=await ui_evaluate(page,GRID)
       if len(current['boxes'])!=9:raise RuntimeError('Grid disappeared before click')
       require_stable_box(boxes[pick-1],current['boxes'][pick-1])
       b=current['boxes'][pick-1];mapped={'x':b['x']+b['width']/2,'y':b['y']+b['height']/2}
       observation_start=len(pointer_events)
       await page.mouse.click(mapped['x'],mapped['y']);await page.wait_for_timeout(400)
       observed=[e for e in pointer_events[observation_start:] if e['type']=='pointerdown']
       observed_clicks=[e for e in pointer_events[observation_start:] if e['type']=='click']
       error=min((max(abs(e['x']-mapped['x']),abs(e['y']-mapped['y'])) for e in observed),default=None)
       click_error=min((max(abs(e['x']-mapped['x']),abs(e['y']-mapped['y'])) for e in observed_clicks),default=None)
       grid_click_trace.append({'attempt':attempt,'tile':pick,'box':b,'expected_css':mapped,'observed_pointerdowns':observed,
         'observed_clicks':observed_clicks,'coordinate_error_css':error,'click_coordinate_error_css':click_error})
       (folder/'grid_click_trace.json').write_text(json.dumps(grid_click_trace,indent=2))
       if error is None or error>1 or click_error is None or click_error>1:raise RuntimeError('Grid mouse event did not match expected position')
      wait_timing=await wait_for_validation_result(events,attempt,lambda:product_is_ready(page,info),final_response_signal,
        stop=pool_stopped if ARGS.continuous else None)
      (folder/f'validation_wait_{attempt}.json').write_text(json.dumps(wait_timing,indent=2),encoding='utf-8')
      if save_outcome_image(events,attempt,saved_outcome_codes,full_evidence):
       await page.screenshot(path=str(folder/f'after_submit_{round_no+1}.png'),scale='css')
      if checked_attempts(events).get(attempt):row['visual_submissions']+=1
      else:
       row['status']='clicks_without_server_submission';row['reason']='No final validation response; not counted as a submitted CAPTCHA.'
       if ARGS.continuous:await checkpoint(round_no+1,row['reason']);continue
       break
      if ARGS.continuous:await checkpoint(round_no+1)
      await prepare_bounded_retry(round_no+1)
     info=page.get_by_role('region',name='Product information',exact=True)
     final_ck=await ui_evaluate(page,CK_STATE)
     caption_visible=await ui_evaluate(page,"""() => [document,...(window.__sheinVisibleRoots||[])].flatMap(r=>[...r.querySelectorAll('*')]).some(e=>{
      const b=e.getBoundingClientRect();return !e.childElementCount&&b.width>0&&b.height>0&&/^(select(?: the)? 3 images|please click|i am human$)/i.test(e.textContent.trim());})""")
     row['challenge_visible']=bool(final_ck['image'] or caption_visible)
     row['product_visible']=bool(await info.count() and await info.is_visible() and not row['challenge_visible'])
     checks=[e for e in events if is_final_validation_check(e) and e['attempt'] is not None]
     if checks:row['final_code']=str(checks[-1]['code'])
     row['passed']=bool(row['product_visible'] and row['visual_submissions'] and checks and accepted(checks[-1]))
     if row['passed']:row['status']='model_visual_pass_confirmed'
     elif row['product_visible']:row['status']='accessible_without_model_visual_pass'
     elif row['status']=='starting':row['status']='not_passed'
     await page.screenshot(path=str(folder/'final.png'))
   except TimeoutError:
    row['status']='profile_timeout';row['reason']=f'Profile exceeded {ARGS.profile_timeout:g} seconds; evidence retained.'
    if page:
     with suppress(Exception):await page.screenshot(path=str(folder/'final.png'),timeout=5000)
   except Exception as exc:
    row['status']='error';row['reason']=type(exc).__name__+': '+str(exc).splitlines()[0][:180]
    if page:
     with suppress(Exception):await page.screenshot(path=str(folder/'final.png'))
   finally:
    row['visual_submissions']=len(checked_attempts(events))
    row['finished_at']=now();row['elapsed_seconds']=time.perf_counter()-profile_started
    (folder/'result.json').write_text(json.dumps(row,indent=2));save();print('RESULT '+json.dumps(row),flush=True)
    review_failed=ARGS.keep_failed_open and not row['product_visible'] and n//ARGS.profiles_per_round==ARGS.rounds-1
    if context and (ARGS.continuous or not review_failed and not ARGS.hold_profiles and (not ARGS.keep_open or n//ARGS.profiles_per_round<ARGS.rounds-1)):
     with suppress(Exception):await resources.close(context)
     with suppress(ValueError):contexts.remove(context)
    try:
     await asyncio.to_thread(archive_profile,folder,ROOT)
     if ARGS.continuous:rebuild_index()
    except Exception as exc:print('ARCHIVE_ERROR '+type(exc).__name__+': '+str(exc),flush=True)
   return row
  if ARGS.continuous:
   print(f'CONTINUOUS_POOL {ARGS.profiles_per_round} workers; proxy belongs to worker; replace completed profiles only',flush=True)
   await maintain_workers(test,ARGS.profiles_per_round,ROOT,ARGS.target_passes,max_profiles=ARGS.max_profiles)
  for batch in ([] if ARGS.continuous else range(ARGS.rounds)):
   if pool_stopped():break
   batch_started=time.perf_counter()
   print(f'BATCH {batch+1}/{ARGS.rounds}: {ARGS.profiles_per_round} profiles sharing local encoders',flush=True)
   batch_rows=await asyncio.gather(*(test(n) for n in range(batch*ARGS.profiles_per_round,(batch+1)*ARGS.profiles_per_round)))
   if ARGS.hold_profiles and (not ARGS.keep_open or batch<ARGS.rounds-1):
    await asyncio.gather(*(resources.close(c) for c in list(resources.active)),return_exceptions=True)
    contexts[:]=[c for c in contexts if c in resources.active]
   batch_results.append({'round':batch+1,'profiles':len(batch_rows),'elapsed_seconds':time.perf_counter()-batch_started,
     'confirmed_passes':sum(r['passed'] for r in batch_rows),
     'direct_access':sum(r['product_visible'] and not r['passed'] for r in batch_rows),
     'submissions':sum(r['visual_submissions'] for r in batch_rows)})
   (ROOT/'batch_results.json').write_text(json.dumps(batch_results,indent=2),encoding='utf-8');save()
   print('BATCH_RESULT '+json.dumps(batch_results[-1]),flush=True)
  if not ARGS.continuous:await asyncio.to_thread(rebuild_index)
  summary=[{'model':engine,'profiles':sum((r['answer_engine'] or 'no_visual_answer')==engine for r in results.values()),'visual_passes':sum(r['passed'] for r in results.values() if r['answer_engine']==engine),'submissions':sum(r['visual_submissions'] for r in results.values() if r['answer_engine']==engine),'accessible':sum(r['product_visible'] for r in results.values() if (r['answer_engine'] or 'no_visual_answer')==engine)} for engine in sorted({r['answer_engine'] or 'no_visual_answer' for r in results.values()})]
  (ROOT/'summary.json').write_text(json.dumps(summary,indent=2));print('SUMMARY '+json.dumps(summary),flush=True)
  if ARGS.keep_open or ARGS.keep_failed_open and contexts:
   (ROOT/'BROWSER_REVIEW_ONLY.json').write_text(json.dumps({'recorded_at':now(),'automated_attempts_finished':True,'open_profiles':len(contexts),'automatic_retry':False},indent=2),encoding='utf-8')
   print('Automated attempts finished; remaining browser windows are held for review.',flush=True)
   await asyncio.gather(*(c.wait_for_event('close',timeout=0) for c in contexts[-ARGS.profiles_per_round:]),return_exceptions=True)
  else:
   print('All bounded attempts finished; screenshots and verdicts saved; browsers closed.',flush=True)
 await resources.stop()
 print('RESOURCE_SUMMARY '+json.dumps({k:v for k,v in resources.sample().items() if k!='samples'}),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--browser',choices=('chrome','camoucat'),default='chrome')
 parser.add_argument('--retry-in-same-session',action='store_true',help='Wait for the next rendered challenge after rejection without a full-page reload')
 parser.add_argument('--models',nargs='+',choices=ACTIVE_MODELS,default=MODELS)
 parser.add_argument('--rounds',type=int,default=5)
 parser.add_argument('--profiles-per-round',type=int,default=5)
 parser.add_argument('--profile-timeout',type=float,default=420,help='Total seconds per bounded profile, including load recovery')
 parser.add_argument('--challenge-ready-timeout',type=float,default=90,help='Maximum seconds waiting for each rendered challenge')
 parser.add_argument('--inference-workers',type=int,default=5,help='Concurrent read-only ordered-icon inference jobs, independent of network waits')
 parser.add_argument('--inference-batch-size',type=int,default=16)
 parser.add_argument('--torch-threads',type=int,default=4,help='CPU threads per local model, selected by offline throughput measurement')
 parser.add_argument('--embedding-cache',type=int,default=4096,help='Bounded exact-image feature cache per immutable encoder; zero disables')
 parser.add_argument('--launch-parallelism',type=int,default=6,help='Concurrent Chrome startup slots; inference weights are still shared')
 parser.add_argument('--reserve-ram-gib',type=float,default=0,help='RAM reserve; zero means max(4 GiB, 10 percent of physical RAM)')
 parser.add_argument('--recycle-unready-after',type=int,default=0,help='Opt-in only: replace a profile after this many consecutive load failures; zero keeps unsuccessful profiles indefinitely')
 parser.add_argument('--hold-profiles',action='store_true',help='Keep completed profile windows until all profiles in this batch finish')
 parser.add_argument('--continuous',action='store_true',help='Keep unsuccessful profiles solving; immediately replace completed profiles until STOP_POOL is created')
 parser.add_argument('--target-passes',type=int,default=0,help='Optional continuous-pool pass target; zero runs until STOP_POOL')
 parser.add_argument('--max-profiles',type=int,default=0,help='Stop allocating after this many profiles; every unsuccessful profile continues until access or explicit stop')
 parser.add_argument('--background-profiles',action='store_true',help='Start task-owned Chrome windows minimized')
 parser.add_argument('--resume-from',default='',help='Reuse paused task-owned profiles on their original proxy slots')
 parser.add_argument('--handover-gate',action='store_true',help='Wait for per-proxy handover markers before opening the initial resumed browsers')
 parser.add_argument('--proxy-offset',type=int,default=0,help='Start from this zero-based position in the configured proxy list')
 parser.add_argument('--proxy-indices',nargs='+',type=int,default=[],help='Explicit distinct1-basedconfiguredproxy slots for a controlled cohort')
 parser.add_argument('--product-urls-file',default='',help='JSON list of explicit SHEINUSproductURLs; bind one URL to each selected proxy slot')
 parser.add_argument('--pair-matcher',choices=PAIR_MATCHERS,default='vit_small',help='Explicit experimental matcher for icon pairs and, when supported, image-reference grids')
 parser.add_argument('--pair-artifact',default='',help='Validated local artifact for the domain-aware DINOv3 adapter')
 parser.add_argument('--recognition-view',choices=('binary','ink'),default='binary',help='Preserve internal icon shades for the trained matching adapter')
 parser.add_argument('--localization-recovery',choices=('original','recovered'),default='original',help='Optional offline-validated pixel recovery only for puzzles rejected by the original geometry gate')
 parser.add_argument('--reference-matcher',choices=('pair_matcher','vit_small','mobileclip2_s0'),default='pair_matcher',help='Separate model for image-reference grids; reuse an existing encoder when possible')
 parser.add_argument('--text-grid-fallback',choices=('none','mobileclip2_s0'),default='none',help='Experimental contrastive text encoder when ViT top1 matches do not yield exactly three tiles')
 parser.add_argument('--rotate-products',action='store_true',help='Use successive SHEIN US URLs from the existing CSV across profiles')
 parser.add_argument('--capture-only',action='store_true',help='Save model predictions without clicking visual answers')
 parser.add_argument('--max-submissions',type=int,default=2)
 parser.add_argument('--output',default=str(ROOT))
 parser.add_argument('--keep-open',action='store_true')
 parser.add_argument('--keep-failed-open',action='store_true',help='Hold failed final profiles for inspection after bounded testing; close successful profiles')
 parser.add_argument('--submit-ordered-icons',action='store_true',help='Explicitly enable ordered-icon submissions after localization validation')
 ARGS=parser.parse_args()
 MODELS=ARGS.models
 if len(MODELS)!=1 or not 1<=ARGS.rounds<=50 or not 1<=ARGS.max_submissions<=5 or not 1<=ARGS.profiles_per_round<=5 or ARGS.proxy_offset<0 or not 1<=ARGS.launch_parallelism<=20 or ARGS.reserve_ram_gib<0 or ARGS.target_passes<0 or ARGS.recycle_unready_after<0 or not 1<=ARGS.inference_workers<=5 or not 1<=ARGS.inference_batch_size<=64 or not 1<=ARGS.torch_threads<=16 or ARGS.embedding_cache<0 or not 0<ARGS.profile_timeout<=420 or not 0<ARGS.challenge_ready_timeout<=180:
  parser.error('one ViT-Small, rounds 1..50, submissions 1..5, profiles 1..5, inference workers 1..5, CPU threads 1..16, batch size 1..64, profile timeout (0,420], challenge timeout (0,180] and nonnegative memory/proxy/cache settings required')
 if ARGS.recycle_unready_after and not ARGS.continuous:
  parser.error('profile load-failure recycling is only available in explicit continuous mode')
 if ARGS.max_profiles<0 or ARGS.max_profiles and not ARGS.continuous:
  parser.error('max-profiles must be nonnegative and is only supported in continuous mode')
 if ARGS.continuous and (ARGS.hold_profiles or ARGS.keep_open or ARGS.keep_failed_open or ARGS.capture_only):
  parser.error('continuous mode manages each profile lifecycle; hold-profiles, keep-open and capture-only cannot be combined with it')
 if ARGS.pair_matcher=='dinov3_small_adapted' and (not ARGS.pair_artifact or ARGS.recognition_view!='ink'):
  parser.error('the trained DINOv3 matcher requires --pair-artifact and --recognition-view ink')
 ROOT=Path(ARGS.output)
 asyncio.run(run())
