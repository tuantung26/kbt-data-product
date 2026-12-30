"""Explicit browser backend selection, with separate persistent profile storage."""
import asyncio
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path


def profile_directory(folder,backend):
    if backend not in ('chrome','camoucat'):raise ValueError('Unknown browser backend')
    return Path(folder)/('firefox' if backend=='camoucat' else 'chrome')


async def ui_evaluate(page,expression):
    prefix='mw:' if getattr(page,'_shein_browser_backend','chrome')=='camoucat' else ''
    return await page.evaluate(prefix+expression)


async def add_ui_init_script(context,expression,backend):
    await context.add_init_script(('mw:' if backend=='camoucat' else '')+expression)


async def native_fingerprint(directory):
    """Create an identity for any new profile; keep existing sessions stable."""
    from camoucat.fingerprints import generate_fingerprint
    directory=Path(directory).resolve()
    directory.parent.mkdir(parents=True,exist_ok=True)
    identity=directory.parent/'camoucat_fingerprint.json'
    created=not identity.exists()
    if created:
        fingerprint=await asyncio.to_thread(generate_fingerprint,os='windows')
        temporary=identity.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(fingerprint,indent=2),encoding='utf-8')
        temporary.replace(identity)
    else:fingerprint=json.loads(identity.read_text(encoding='utf-8'))
    return fingerprint,identity,created


async def launch_context(playwright,backend,directory,proxy,background=False,headless=False,addons=None):
    directory=Path(directory).resolve()
    if backend=='chrome':
        args=['--disable-blink-features=AutomationControlled','--disable-background-timer-throttling','--disable-renderer-backgrounding']
        if background:args.append('--start-minimized')
        return await playwright.chromium.launch_persistent_context(str(directory),channel='chrome',headless=headless,
            proxy=proxy,locale='en-US',viewport={'width':1365,'height':1000},
            ignore_default_args=['--enable-automation'],args=args)
    if backend!='camoucat':raise ValueError('Unknown browser backend')
    if directory.name=='chrome' or (directory/'Local State').exists():
        raise ValueError('Camoucat requires separate Firefox storage; existing Chrome data cannot be reused')
    from camoucat import DefaultAddons
    from camoucat.async_api import AsyncNewBrowser
    fingerprint,identity,created=await native_fingerprint(directory)
    portable_options={}
    if os.environ.get('SHEIN_CAMOUCAT_EXECUTABLE'):
        executable=Path(os.environ['SHEIN_CAMOUCAT_EXECUTABLE']).resolve()
        if not executable.is_file():raise FileNotFoundError('Bundled Camoucat executable is missing')
        portable_options['executable_path']=str(executable)
    context=await AsyncNewBrowser(playwright,persistent_context=True,user_data_dir=str(directory),headless=headless,
        os='windows',fingerprint=fingerprint,geoip=True,proxy=proxy,locale='en-US',
        addons=addons or [],exclude_addons=[DefaultAddons.UBO],enable_cache=True,telemetry=False,main_world_eval=True,**portable_options)
    info={'backend':'camoucat','packages':{n:metadata.version(n) for n in ['camoucat','camoucore','fpgen','playwright']},
        'fingerprint_source':'Library-generated Windows fingerprint; preserved for this profile',
        'fingerprint_generated_for_new_profile':created,
        'fingerprint_sha256':hashlib.sha256(identity.read_bytes()).hexdigest(),
        'profile_storage':str(directory),'geoip_from_proxy':True,'telemetry_enabled':False,
        'default_adblock_excluded_for_compatibility':True,'custom_chromium_arguments_used':False}
    (directory.parent/'browser_backend.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return context
