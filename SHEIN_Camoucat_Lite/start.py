"""Entry point copied into a self-contained Windows Camoucat folder."""
import argparse
import asyncio
from datetime import datetime
import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import urllib.request

BUNDLE=Path(__file__).resolve().parent
APP=BUNDLE/'app'
LITE=(BUNDLE/'LITE_BUILD.json').is_file()
SOURCE_ONLY=(BUNDLE/'SOURCE_BUILD.json').is_file()


def configure():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8')
    os.chdir(APP);sys.path.insert(0,str(APP))
    settings={
        'HF_HUB_CACHE':BUNDLE/'models/hf_hub','HF_HOME':BUNDLE/'data/huggingface',
        'SHEIN_ORDERED_ADAPTER':BUNDLE/'models/ordered_adapter','NLTK_DATA':BUNDLE/'assets/nltk_data'}
    if not SOURCE_ONLY:settings.update({'LOCALAPPDATA':BUNDLE/'data/localappdata','APPDATA':BUNDLE/'data/appdata'})
    if not (LITE or SOURCE_ONLY):settings['SHEIN_CAMOUCAT_EXECUTABLE']=BUNDLE/'assets/camoucat/camoucat.exe'
    else:os.environ.pop('SHEIN_CAMOUCAT_EXECUTABLE',None)
    for key,value in settings.items():os.environ[key]=str(value)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['PYTHONUTF8']='1'
    for folder in ('data','data/localappdata','data/appdata','runs','private'):(BUNDLE/folder).mkdir(parents=True,exist_ok=True)


def health(config):
    request=urllib.request.Request(f"http://127.0.0.1:{config['port']}/health",headers={'Authorization':'Bearer '+config['token']})
    try:
        with urllib.request.urlopen(request,timeout=3) as response:return json.load(response)
    except Exception:return None


def model_config():
    path=BUNDLE/'private/model.local.json'
    if path.exists():
        config=json.loads(path.read_text(encoding='utf-8'))
        if health(config):return path,config
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    config={'port':port,'token':secrets.token_urlsafe(32)}
    path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    return path,config


def hashes(paths):
    count=0;total=0
    for item in paths:
        file=BUNDLE/item['path']
        if not file.is_file() or file.stat().st_size!=item['bytes']:raise RuntimeError('Missing or wrong-size file: '+item['path'])
        sha=hashlib.sha256()
        with file.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):sha.update(block)
        if sha.hexdigest()!=item['sha256']:raise RuntimeError('Hash mismatch: '+item['path'])
        count+=1;total+=file.stat().st_size
    return {'files':count,'bytes':total}


def check(full=False):
    import torch
    names=['torch','torchvision','camoucat','camoucore','fpgen','playwright','timm','open_clip','transformers','peft','nltk','cv2','numpy','PIL','psutil']
    modules={}
    for name in names:
        module=importlib.import_module(name);location=Path(module.__file__).resolve()
        if not SOURCE_ONLY and not location.is_relative_to(BUNDLE):raise RuntimeError('External dependency detected: '+name)
        modules[name]=str(location.relative_to(BUNDLE)) if location.is_relative_to(BUNDLE) else str(location)
    from nltk.corpus import wordnet
    from camoucat.fingerprints import generate_fingerprint
    generated=generate_fingerprint(os='windows')
    if not generated:raise RuntimeError('Fingerprint generator returned no identity')
    from camoucat.pkgman import launch_path
    browser=Path(os.environ['SHEIN_CAMOUCAT_EXECUTABLE']) if os.environ.get('SHEIN_CAMOUCAT_EXECUTABLE') else Path(launch_path())
    record={'ok':True,'python':sys.version.split()[0],'prefix_inside_bundle':Path(sys.prefix).resolve().is_relative_to(BUNDLE),
        'modules_inside_bundle':modules,'wordnet_version':wordnet.get_version(),'fingerprint_generator_ready':True,
        'torch':torch.__version__,'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
        'browser_exists':browser.is_file(),'package_mode':'source_and_models' if SOURCE_ONLY else 'install_once' if LITE else 'fully_bundled'}
    if torch.cuda.is_available():
        value=(torch.ones((32,32),device='cuda')@torch.ones((32,32),device='cuda')).mean().item()
        record.update(gpu=torch.cuda.get_device_name(0),cuda_operation_ok=value==32)
    if full:record['integrity']=hashes(json.loads((BUNDLE/'MANIFEST.json').read_text(encoding='utf-8'))['files'])
    (BUNDLE/'CHECK_RESULT.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record,ensure_ascii=True,indent=2),flush=True)
    return record


async def smoke():
    from playwright.async_api import async_playwright
    from shein_browser_backend import launch_context,ui_evaluate
    from shein_assistant_service import ModelWorker
    from PIL import Image
    import torch
    # CPU verification avoids displacing a live model service's GTX 1060 VRAM.
    os.environ['SHEIN_INFERENCE_DEVICE']='cpu'
    worker=ModelWorker(warm_start=True)
    try:
        await asyncio.to_thread(worker.startup.result,180)
        for route in ('engine','text'):
            future=asyncio.run_coroutine_threadsafe(worker.models.ensure(route),worker.loop)
            await asyncio.to_thread(future.result,180)
        engine=worker.models.engine
        with torch.inference_mode():
            classifier=engine[0](engine[2](Image.new('RGB',(224,224),'white')).unsqueeze(0))
            if classifier.shape[0]!=1:raise RuntimeError('ViT checkpoint did not run')
        text=worker.models.text
        if text.text_features(['object','background']).shape[0]!=2:raise RuntimeError('Text encoder did not run')
        from camoucat.pkgman import launch_path
        browser_used=Path(os.environ['SHEIN_CAMOUCAT_EXECUTABLE']) if os.environ.get('SHEIN_CAMOUCAT_EXECUTABLE') else Path(launch_path())
        # Explicit bundled executable is used; no installed global browser needed.
        async with async_playwright() as playwright:
            profile=BUNDLE/'data/selfcheck_native/profile_01/firefox'
            context=await launch_context(playwright,'camoucat',profile,None,headless=True)
            try:
                page=context.pages[0] if context.pages else await context.new_page();page._shein_browser_backend='camoucat'
                await page.set_content('<h1>Bundled Camoucat local check</h1>')
                identity=await ui_evaluate(page,'() => ({webdriver:navigator.webdriver,userAgent:navigator.userAgent,language:navigator.language})')
                if identity['webdriver'] is not False:raise RuntimeError('Native Camoucat identity was not observed')
            finally:await context.close()
        result={'ok':True,'models_loaded':['DINOv3 base + LoRA','MobileCLIP2-S2','ViT Small','MobileCLIP2-S0 text fallback'],
            'model_device_for_this_check':'cpu','native_browser_launched_from_bundle':browser_used.resolve().is_relative_to(BUNDLE),'identity':identity,
            'live_shein_requests':0,'captcha_images_saved':False}
        (BUNDLE/'SMOKE_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)
    finally:worker.loop.call_soon_threadsafe(worker.loop.stop);worker.thread.join(timeout=5)


def launch_service(config_path,config):
    current=health(config)
    if current and current.get('ready'):return None
    if not current:
        logs=BUNDLE/'runs/service';logs.mkdir(exist_ok=True)
        out=(logs/'stdout.log').open('ab');err=(logs/'stderr.log').open('ab')
        process=subprocess.Popen([sys.executable,'-I',str(BUNDLE/'start.py'),'service','--config',str(config_path)],
            cwd=APP,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        out.close();err.close()
    else:process=None
    print('Dang nap model local...',flush=True)
    deadline=time.monotonic()+240
    while time.monotonic()<deadline:
        if process and process.poll() is not None:raise RuntimeError('Model service stopped; see runs/service/stderr.log')
        status=health(config)
        if status and status.get('ready'):return process
        time.sleep(.5)
    raise RuntimeError('Models did not become ready within four minutes')


async def run(profiles,seconds):
    from tools.camoucat_native_trial import NativeTrial
    from types import SimpleNamespace
    path,config=model_config();launch_service(path,config)
    output=BUNDLE/'runs'/datetime.now().strftime('test_%Y%m%d_%H%M%S');output.mkdir()
    (BUNDLE/'runs/latest.json').write_text(json.dumps({'output':str(output.relative_to(BUNDLE))},indent=2),encoding='utf-8')
    args=SimpleNamespace(output=str(output),selection=str(BUNDLE/'config/selection.json'),
        model_config=str(path),proxy_config=str(BUNDLE/'private/proxies.json'),profile_root=str(BUNDLE/'profiles'),
        profiles=profiles,seconds=seconds,headless=False)
    # NativeTrial creates the output itself; an existing empty directory is fine.
    print('Camoucat: '+str(profiles)+' profile x 1 tab. Ket qua: '+str(output/'report.html'),flush=True)
    await NativeTrial(args).run()


def stop(close=True):
    pointer=BUNDLE/'runs/latest.json'
    if pointer.exists():
        output=BUNDLE/json.loads(pointer.read_text(encoding='utf-8'))['output']
        if not output.resolve().is_relative_to(BUNDLE/'runs'):raise RuntimeError('Invalid run pointer')
        output.mkdir(parents=True,exist_ok=True);(output/('CLOSE_PROFILES' if close else 'STOP_TRIAL')).touch()
    print('Da gui lenh dung cho luot thu cua goi nay.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','check','verify','smoke','stop','pause','service'))
    parser.add_argument('--profiles',type=int,default=5);parser.add_argument('--seconds',type=int,default=90)
    parser.add_argument('--full',action='store_true');parser.add_argument('--config')
    args=parser.parse_args();configure()
    if not 1<=args.profiles<=20:parser.error('--profiles must be 1..20')
    if args.action=='check':check(args.full)
    elif args.action=='verify':print(json.dumps(hashes(json.loads((BUNDLE/'MANIFEST.json').read_text(encoding='utf-8'))['files']),ensure_ascii=True,indent=2))
    elif args.action=='smoke':asyncio.run(smoke())
    elif args.action=='run':asyncio.run(run(args.profiles,args.seconds))
    elif args.action in ('stop','pause'):stop(args.action=='stop')
    elif args.action=='service':
        from shein_assistant_service import main as service_main
        sys.argv=['shein_assistant_service.py','--config',args.config,'--max-pending','24'];service_main()


if __name__=='__main__':main()
