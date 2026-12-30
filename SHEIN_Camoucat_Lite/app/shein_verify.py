"""Verify SHEIN US colors and sizes in an independent Playwright browser.

Run with .venv-shein/Scripts/python.exe shein_verify.py --help.
"""
import argparse
import asyncio
import base64
import csv
import io
import json
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from PIL import ImageChops, ImageStat
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError

SHADOW_DIAGNOSTICS = """(() => {
    const attach = Element.prototype.attachShadow;
    window.__sheinVisibleRoots = [];
    Element.prototype.attachShadow = function(options) {
        const root = attach.call(this, options);
        window.__sheinVisibleRoots.push(root);
        return root;
    };
})()"""

CK_STATE = """() => {
    const roots=[document,...(window.__sheinVisibleRoots||[])];
    const find=selector=>roots.flatMap(r=>[...r.querySelectorAll(selector)]).find(e=>{
        const b=e.getBoundingClientRect();return b.width>0&&b.height>0;
    });
    const rect=e=>e?e.getBoundingClientRect().toJSON():null;
    return {image:rect(find('.ck-canvas')),hint:rect(find('.ck-legend-canvas')),
        confirm:rect(find('.ck-confirm-btn, .ck-confirm, .ck-submit-btn')),
        tip:find('.ck-tip')?.textContent};
}"""


def image_changed(before, after):
    original = Image.open(io.BytesIO(before)).convert('RGB')
    current = Image.open(io.BytesIO(after)).convert('RGB')
    if original.size != current.size:
        return True
    difference = ImageChops.difference(original, current)
    return max(ImageStat.Stat(difference).mean) > 2.0

def now():
    return datetime.now(timezone.utc).isoformat()


def product_id(url):
    match = re.search(r"-p-(\d+)(?:-cat-\d+)?\.html", urlsplit(url).path)
    return match.group(1) if match else ""


def connect(path):
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS products (
            id TEXT PRIMARY KEY, url TEXT NOT NULL, status TEXT NOT NULL,
            error TEXT NOT NULL DEFAULT '', checked_at TEXT NOT NULL DEFAULT '');
        CREATE TABLE IF NOT EXISTS variants (
            source_id TEXT NOT NULL, variant_id TEXT NOT NULL, color TEXT NOT NULL,
            size TEXT NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY(source_id,variant_id,color,size));
        CREATE TABLE IF NOT EXISTS captcha_tasks (
            id INTEGER PRIMARY KEY, task_id TEXT, cost REAL, status TEXT NOT NULL);
    """)
    return db


class Solver:
    def __init__(self, key, db, max_tasks, local_vision=True):
        self.key, self.db, self.max_tasks = key, db, max_tasks
        self.local_vision=True
        self.grid_classifier=None
        self.visual_attempts=0
        self.submissions=[]
        self.current_attempt=None

    def record_submission(self,kind,points,source,review=None):
        self.visual_attempts+=1
        entry={'attempt':self.visual_attempts,'submitted_at_utc':now(),'kind':kind,
               'coordinates':points,'answer_source':source,'review_file':str(review) if review else ''}
        self.current_attempt=entry['attempt']
        self.submissions.append(entry)
        folder=Path(self.db.execute('PRAGMA database_list').fetchone()[2]).parent
        with (folder/'submissions.jsonl').open('a',encoding='utf-8') as fp:
            fp.write(json.dumps(entry)+'\n')
        return entry

    async def local_grid(self,page,tiles):
        if not self.local_vision:
            return None
        instruction=await page.evaluate("""() => {
            const roots=[document,...(window.__sheinVisibleRoots||[])];
            return roots.flatMap(root=>[...root.querySelectorAll('*')])
                .filter(e=>e.childElementCount===0)
                .map(e=>e.textContent?.trim()||'')
                .find(text=>/^Select the 3 images containing /i.test(text)) || '';
        }""")
        target=re.search(r'^Select the 3 images containing ([\w\s-]+)',instruction,re.I)
        if not target:
            return None
        target=target.group(1).strip().lower()
        target={'apples':'apple','pizzas':'pizza','sandwiches':'sandwich',
                'watches':'wristwatch','guitars':'electric guitar','drums':'drum set',
                'bananas':'banana','oranges':'orange','pears':'pear'}.get(target,target)
        labels=['apple','pizza','sandwich','wristwatch','electric guitar','drum set',
                'banana','orange','pear']
        if target not in labels:
            return None
        from shein_local_vision import shared_grid_classifier, shared_grid_classify
        if self.grid_classifier is None:
            self.grid_classifier=await asyncio.to_thread(shared_grid_classifier,labels)
        images=[Image.open(io.BytesIO(await tile.screenshot())).convert('RGB') for tile in tiles]
        result=await asyncio.to_thread(shared_grid_classify,self.grid_classifier,images)
        matches=[row for row in result['tiles'] if row['label']==target and row['margin']>=.06]
        if len(matches)!=3:
            print('Local grid result did not meet count and margin checks',flush=True)
            return None
        return {'click':[row['tile'] for row in matches]}

    async def solve(self, task):
        # No external solver calls are permitted in model-only mode.
        raise RuntimeError("LOCAL_MODEL_UNCERTAIN_OR_UNSUPPORTED")

    async def archive(self, page, reason):
        folder=Path(self.db.execute("PRAGMA database_list").fetchone()[2]).parent/'captchas'
        folder.mkdir(parents=True,exist_ok=True)
        stem=folder/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')+'_'+uuid.uuid4().hex[:8])
        await page.screenshot(path=str(stem.with_suffix('.png')))
        state=await page.evaluate(CK_STATE)
        metadata={'time':now(),'url':page.url,'reason':reason,'visible_challenge':state}
        stem.with_suffix('.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')

    async def pass_gate(self, page):
        try:
            return await self._pass_gate(page)
        except Exception as exc:
            with suppress(Exception):
                await self.archive(page,str(exc).splitlines()[0][:200])
            raise

    async def _pass_gate(self, page):
        if "/risk/action/limit" in page.url:
            raise RuntimeError("RATE_LIMIT_STOPPED")
        async def active():
            if '/risk/' in page.url:
                return True
            human=page.get_by_text('I am human',exact=True)
            if await human.count() and await human.first.is_visible():
                return True
            return bool((await page.evaluate(CK_STATE))['image'])
        if not await active():
            return
        with suppress(Exception):
            await page.get_by_text("I am human", exact=True).first.wait_for(state="visible", timeout=20000)
        for _ in range(getattr(self,'rounds',3)):
            await page.wait_for_timeout(1500)
            human = page.get_by_text("I am human", exact=True)
            if await human.count() and await human.first.is_visible():
                await human.first.click()
                for _ in range(60):
                    await page.wait_for_timeout(1000)
                    if not await active():
                        return
                    if (await page.evaluate(CK_STATE))["image"]:
                        break
                    if await page.locator(".captcha_click_wrapper .pic_wrapper:visible, .nine-content-img:visible").count():
                        break
                    if await page.locator("iframe:visible").count():
                        frame = page.locator("iframe:visible").last
                        pixels = Image.open(io.BytesIO(await frame.screenshot())).convert("RGB")
                        if len(pixels.getcolors(maxcolors=1024) or []) == 0:
                            break
                    pixels = Image.open(io.BytesIO(await page.screenshot(scale="css"))).convert("RGB")
                    if pixels.getcolors(maxcolors=1024) is None:
                        break
            if not await active():
                return
            main = page.locator(".captcha_click_wrapper .pic_wrapper")
            hint = page.locator(".captcha_click_wrapper .pic_elg_wrapper")
            tiles = page.locator(".nine-content-img:visible")
            ck = await page.evaluate(CK_STATE)
            await self.archive(page,"challenge_before_local_attempt")
            if not ck['image'] and getattr(self,'vision_review',False):
                review_dir=Path(self.db.execute('PRAGMA database_list').fetchone()[2]).parent/'vision_review'
                review_dir.mkdir(exist_ok=True)
                review=review_dir/uuid.uuid4().hex
                await page.wait_for_timeout(2000)
                raw=await page.screenshot(scale="css")
                review.with_suffix('.png').write_bytes(raw)
                boxes=await page.evaluate("""() => [document,...(window.__sheinVisibleRoots||[])].flatMap(root=>[...root.querySelectorAll('img')]).map(e=>e.getBoundingClientRect().toJSON()).filter(b=>b.width>=70&&b.width<=125&&b.height>=70&&b.height<=125).sort((a,b)=>Math.round(a.y/10)-Math.round(b.y/10)||a.x-b.x)""")
                model_result=None
                if len(boxes)==9:
                    full=Image.open(io.BytesIO(raw)).convert('RGB')
                    crops=[full.crop((b['x'],b['y'],b['x']+b['width'],b['y']+b['height'])) for b in boxes]
                    if getattr(self,'review_classifier','mobileclip')=='imagenet21k':
                        from shein_pretrained_classify import classify_pretrained_tiles
                        model_result=await asyncio.to_thread(classify_pretrained_tiles,crops)
                    else:
                        from shein_local_vision import shared_grid_classifier, shared_grid_classify, AUDIT_GRID_LABELS
                        if getattr(self,'audit_grid_classifier',None) is None:
                            self.audit_grid_classifier=await asyncio.to_thread(shared_grid_classifier,AUDIT_GRID_LABELS)
                        classifier=self.audit_grid_classifier
                        model_result=await asyncio.to_thread(shared_grid_classify,classifier,crops)
                review.with_suffix('.json').write_text(json.dumps({'coordinate_space':'viewport','tile_boxes':boxes,'model':model_result},indent=2),encoding='utf-8')
                print(f'VISION_REVIEW_READY {review_dir.parent.name}/{review.name}',flush=True)
                decision=None
                for _ in range(120):
                    path=review.with_suffix('.decision.json')
                    if path.exists():
                        decision=json.loads(path.read_text(encoding='utf-8'))
                        break
                    await asyncio.sleep(1)
                source='assistant_visual_review'
                if decision and decision.get('use_model'):
                    target=decision.get('target_label')
                    picks=[t['tile'] for t in (model_result or {}).get('tiles',[]) if t['label']==target]
                    if len(picks)!=3 or sorted(picks)!=sorted(decision.get('reviewed_tiles',[])):
                        raise RuntimeError('MODEL_AND_ASSISTANT_REVIEW_DISAGREE')
                    decision['coordinates']=[{'x':boxes[i-1]['x']+boxes[i-1]['width']/2,
                                              'y':boxes[i-1]['y']+boxes[i-1]['height']/2} for i in picks]
                    decision['submitted_model_tiles']=picks
                    source='local_model_confirmed_by_assistant'
                    path.write_text(json.dumps(decision,indent=2),encoding='utf-8')
                if not decision or len(decision.get('coordinates',[]))!=3:
                    raise RuntimeError('VISION_REVIEW_MISSING_OR_UNCERTAIN')
                dimensions=Image.open(io.BytesIO(raw)).size
                points=decision['coordinates']
                if len({(float(p['x']),float(p['y'])) for p in points})!=3 or any(
                        not (0<=float(p['x'])<dimensions[0] and 0<=float(p['y'])<dimensions[1]) for p in points):
                    raise RuntimeError('VISION_REVIEW_COORDINATES_INVALID')
                if image_changed(raw,await page.screenshot(scale="css")):
                    raise RuntimeError('CAPTCHA_CHANGED_DURING_REVIEW')
                self.record_submission('image_grid',decision['coordinates'],source,review)
                for point in decision['coordinates']:
                    await page.mouse.click(float(point['x']),float(point['y']))
                    await page.wait_for_timeout(400)
                for _ in range(30):
                    await page.wait_for_timeout(500)
                    if not await active():
                        return
                await self.archive(page,'grid_submission_not_accepted_or_next_stage_pending')
                continue
            if ck["image"] and ck["hint"]:
                def clip(box):
                    return {key:box[key] for key in ("x","y","width","height")}
                for _ in range(30):
                    ck=await page.evaluate(CK_STATE)
                    body = await page.screenshot(scale="css",clip=clip(ck["image"]))
                    hint_png = await page.screenshot(scale="css",clip=clip(ck["hint"]))
                    main_variation=max(ImageStat.Stat(Image.open(io.BytesIO(body)).convert('RGB')).stddev)
                    hint_variation=max(ImageStat.Stat(Image.open(io.BytesIO(hint_png)).convert('RGB')).stddev)
                    if main_variation>12 and hint_variation>12:
                        break
                    await page.wait_for_timeout(500)
                else:
                    raise RuntimeError('CAPTCHA_CANVAS_NOT_PAINTED')
                diagnostic_dir=Path(self.db.execute("PRAGMA database_list").fetchone()[2]).parent
                (diagnostic_dir/'captcha_before.png').write_bytes(body)
                answer=None
                if self.local_vision:
                    from shein_local_vision import icon_matches
                    main_image=Image.open(io.BytesIO(body)).convert('RGB')
                    reference=Image.open(io.BytesIO(hint_png)).convert('RGB')
                    composite=Image.new('RGB',(max(main_image.width,reference.width),reference.height+main_image.height),'white')
                    composite.paste(reference,(0,0))
                    composite.paste(main_image,(0,reference.height))
                    buffer=io.BytesIO()
                    composite.save(buffer,format='PNG')
                    buffer.seek(0)
                    match=await asyncio.to_thread(icon_matches,buffer,[0,0,reference.width,reference.height],
                                       [0,reference.height,main_image.width,main_image.height])
                    (diagnostic_dir/'local_match_latest.json').write_text(json.dumps(match,indent=2),encoding='utf-8')
                    if getattr(self,'vision_review',False):
                        review_dir=diagnostic_dir/'vision_review'
                        review_dir.mkdir(exist_ok=True)
                        review=review_dir/uuid.uuid4().hex
                        composite.save(review.with_suffix('.png'))
                        review.with_suffix('.json').write_text(json.dumps({'model':match,
                            'reference_height':reference.height,'answer_size':[main_image.width,main_image.height],
                            'instruction':'Coordinates in answer image only, excluding reference strip.'},indent=2),encoding='utf-8')
                        print(f'VISION_REVIEW_READY {diagnostic_dir.name}/{review.name}',flush=True)
                        for _ in range(120):
                            decision_path=review.with_suffix('.decision.json')
                            if decision_path.exists():
                                decision=json.loads(decision_path.read_text(encoding='utf-8'))
                                if decision.get('coordinates'):
                                    answer={'coordinates':decision['coordinates']}
                                break
                            await asyncio.sleep(1)
                        if answer is None:
                            raise RuntimeError('VISION_REVIEW_MISSING_OR_UNCERTAIN')
                    if answer is None and (match.get('status')=='candidate' and 2<=match['reference_count']<=5
                            and min(point['similarity'] for point in match['points'])>=.48
                            and match['assignment_margin']>=.04):
                        answer={'coordinates':[{'x':point['x'],'y':point['y']-reference.height}
                                               for point in match['points']]}
                        print('Local silhouette matcher supplied candidate points',flush=True)
                if answer is None:
                    answer = await self.solve({"type":"CoordinatesTask",
                        "body":base64.b64encode(body).decode(),
                        "imgInstructions":base64.b64encode(hint_png).decode(),
                        "comment":"Click the symbols from the reference strip in the large image, in the same order left to right.",
                        "minClicks":3,"maxClicks":3})
                after=await page.screenshot(scale="css",clip=clip(ck["image"]))
                (diagnostic_dir/'captcha_after.png').write_bytes(after)
                if image_changed(body, after):
                    raise RuntimeError("CAPTCHA_CHANGED_DURING_SOLVE")
                width,height=Image.open(io.BytesIO(body)).size
                points=answer.get("coordinates",[])
                if len(points)!=match.get("reference_count"):
                    raise RuntimeError("CAPTCHA_INVALID_POINT_COUNT")
                if not getattr(self,'ordered_localization_validated',False):
                    raise RuntimeError('ORDERED_ICON_LOCALIZATION_REVIEW_REQUIRED')
                for point in points:
                    x,y=float(point["x"]),float(point["y"])
                    if not (0<=x<width and 0<=y<height):
                        raise RuntimeError("CAPTCHA_COORDINATES_OUT_OF_RANGE")
                self.record_submission('ordered_icons',points,
                    'assistant_visual_review' if getattr(self,'vision_review',False) else 'local_silhouette_matching',
                    review if getattr(self,'vision_review',False) else None)
                for point in points:
                    x,y=float(point["x"]),float(point["y"])
                    await page.mouse.click(ck["image"]["x"]+x*ck["image"]["width"]/width,
                                           ck["image"]["y"]+y*ck["image"]["height"]/height)
                    await page.wait_for_timeout(400)
                state=await page.evaluate(CK_STATE)
                if state["confirm"]:
                    box=state["confirm"]
                    await page.mouse.click(box["x"]+box["width"]/2,box["y"]+box["height"]/2)
                print("Applied candidate points to SHEIN symbol challenge",flush=True)
            elif await main.count() and await main.first.is_visible():
                body = await main.first.screenshot()
                instructions = await hint.first.screenshot()
                fingerprint = base64.b64encode(body).decode()
                answer = await self.solve({"type": "CoordinatesTask", "body": fingerprint,
                    "imgInstructions": base64.b64encode(instructions).decode(),
                    "comment": "Click the symbols in the order pictured in the small instruction strip."})
                # Do not apply a result to a different puzzle.
                if await main.first.screenshot() != body:
                    raise RuntimeError("CAPTCHA_CHANGED_DURING_SOLVE")
                box = await main.first.bounding_box()
                width, height = Image.open(io.BytesIO(body)).size
                for point in answer.get("coordinates", []):
                    x, y = float(point["x"]), float(point["y"])
                    if not (0 <= x < width and 0 <= y < height):
                        raise RuntimeError("CAPTCHA_COORDINATES_OUT_OF_RANGE")
                    await page.mouse.click(box["x"] + x * box["width"] / width,
                                           box["y"] + y * box["height"] / height)
                await page.locator(".captcha_click_confirm").click()
            elif await tiles.count() == 9:
                indexed=[(await tiles.nth(i).bounding_box(),tiles.nth(i)) for i in range(9)]
                indexed.sort(key=lambda pair:(round(pair[0]['y']/10),pair[0]['x']))
                boxes=[pair[0] for pair in indexed]
                left, top = min(b["x"] for b in boxes), min(b["y"] for b in boxes)
                right = max(b["x"] + b["width"] for b in boxes)
                bottom = max(b["y"] + b["height"] for b in boxes)
                body = await page.screenshot(scale="css",clip={"x": left, "y": top, "width": right-left, "height": bottom-top})
                answer=await self.local_grid(page,[pair[1] for pair in indexed])
                if answer is None:
                    hint=page.locator('.header-content-img:visible')
                    if not await hint.count():
                        raise RuntimeError('GRID_TEXT_INSTRUCTION_REQUIRES_REVIEW')
                    instructions = await hint.first.screenshot()
                    answer = await self.solve({"type": "GridTask", "rows": 3, "columns": 3,
                    "body": base64.b64encode(body).decode(),
                    "imgInstructions": base64.b64encode(instructions).decode(),
                    "comment": "Choose the three tiles that match the small reference picture.",
                    "minClicks": 3, "maxClicks": 3})
                picks = answer.get("click", [])
                if len(picks) != 3 or len(set(picks)) != 3 or any(n not in range(1, 10) for n in picks):
                    raise RuntimeError("CAPTCHA_GRID_ANSWER_INVALID")
                for number in picks:
                    box = boxes[number-1]
                    await page.mouse.click(box["x"] + box["width"]/2, box["y"] + box["height"]/2)
            elif await page.locator("iframe:visible").count():
                frame = page.locator("iframe:visible").last
                raw = await frame.screenshot()
                picture = Image.open(io.BytesIO(raw)).convert("RGB")
                if picture.getcolors(maxcolors=1024) is not None:
                    raise RuntimeError("CAPTCHA_IFRAME_STILL_LOADING")
                original_width, original_height = picture.size
                picture.thumbnail((1000, 1000))
                buffer = io.BytesIO()
                picture.save(buffer, format="JPEG", quality=85)
                answer = await self.solve({"type":"CoordinatesTask",
                    "body":base64.b64encode(buffer.getvalue()).decode(),
                    "comment":"Read the instruction at the top. Click the matching symbols in the large image in the specified order. Return clicks on answer symbols only, excluding instruction icons and controls."})
                if await frame.screenshot() != raw:
                    raise RuntimeError("CAPTCHA_CHANGED_DURING_SOLVE")
                box = await frame.bounding_box()
                points = answer.get("coordinates", [])
                if not points:
                    raise RuntimeError("CAPTCHA_EMPTY_COORDINATES")
                for point in points:
                    x, y = float(point["x"]), float(point["y"])
                    if not (0 <= x < picture.width and 0 <= y < picture.height):
                        raise RuntimeError("CAPTCHA_COORDINATES_OUT_OF_RANGE")
                    await page.mouse.click(box["x"] + x * box["width"] / picture.width,
                                           box["y"] + y * box["height"] / picture.height)
                    await page.wait_for_timeout(250)
            else:
                # Custom/closed shadow widgets still render in the page screenshot.
                raw = await page.screenshot(scale="css")
                picture = Image.open(io.BytesIO(raw)).convert("RGB")
                if picture.getcolors(maxcolors=1024) is not None:
                    raise RuntimeError("CAPTCHA_IMAGE_NOT_LOADED")
                original_width, original_height = picture.size
                # Crop the white challenge dialog away from the dimmed backdrop.
                from PIL import ImageChops
                white = picture.point(lambda v: 255 if v >= 245 else 0)
                red, green, blue = white.split()
                bounds = ImageChops.multiply(ImageChops.multiply(red, green), blue).getbbox()
                offset_x, offset_y = 0, 0
                if bounds and 150 <= bounds[2]-bounds[0] <= original_width * .8 and bounds[3]-bounds[1] >= 200:
                    offset_x, offset_y = bounds[:2]
                    picture = picture.crop(bounds)
                cropped_width, cropped_height = picture.size
                picture.thumbnail((1000, 1000))
                buffer = io.BytesIO()
                picture.save(buffer, format="JPEG", quality=85)
                answer = await self.solve({"type":"CoordinatesTask",
                    "body":base64.b64encode(buffer.getvalue()).decode(),
                    "comment":"Solve the visible captcha following the text above the picture. Click matching symbols inside the large answer picture in the order of the reference icons, left to right. Exclude reference icons and buttons from the answer."})
                if await page.screenshot(scale="css") != raw:
                    raise RuntimeError("CAPTCHA_CHANGED_DURING_SOLVE")
                points = answer.get("coordinates", [])
                if not points:
                    raise RuntimeError("CAPTCHA_EMPTY_COORDINATES")
                for point in points:
                    x, y = float(point["x"]), float(point["y"])
                    if not (0 <= x < picture.width and 0 <= y < picture.height):
                        raise RuntimeError("CAPTCHA_COORDINATES_OUT_OF_RANGE")
                    await page.mouse.click(offset_x + x * cropped_width / picture.width,
                                           offset_y + y * cropped_height / picture.height)
                    await page.wait_for_timeout(250)
            for _ in range(30):
                await page.wait_for_timeout(500)
                if not await active():
                    return
        raise RuntimeError("CAPTCHA_NOT_ACCEPTED")


async def settle(page):
    """Wait until visible price, selected controls and gallery stabilize."""
    previous, same = None, 0
    for _ in range(20):
        current = await page.evaluate("""() => {
            const visible = e => e.getBoundingClientRect().width > 0;
            const price = document.getElementById('productMainPriceId');
            return JSON.stringify({price:price?.innerText,
                selected:[...document.querySelectorAll('[role=radio][aria-checked=true]')].map(e=>e.getAttribute('aria-label') || e.textContent),
                images:[...document.querySelectorAll('img[alt*=" - View "]')].filter(visible).slice(0,8).map(e=>[e.alt,e.currentSrc])});
        }""")
        same = same + 1 if previous == current else 0
        if same >= 4:
            return
        previous = current
        await page.wait_for_timeout(350)
    raise RuntimeError("PAGE_DID_NOT_STABILIZE")


async def read_gallery(page, color):
    images = await page.get_by_role('region',name='Product images',exact=True).locator('img').evaluate_all("""es => es.map(e=>({alt:e.alt,url:e.currentSrc||e.src})).filter(x=>/ - View \\d+/.test(x.alt)&&x.url)""")
    matching = [image['url'] for image in images if not color or ' - '+color+' - ' in image['alt']]
    gallery = list(dict.fromkeys(matching))
    if not gallery:
        raise RuntimeError('NO_MATCHING_COLOR_IMAGES')
    return gallery


async def dismiss_cookie_banner(page):
    reject=page.get_by_text('Reject All',exact=True)
    for button in await reject.all():
        if await button.is_visible():
            await button.click()
            break
    close=page.locator('.popup-dialog-couponPackage .sui-dialog__closebtn')
    for button in await close.all():
        if await button.is_visible():
            await button.click()
            break


async def click_option(page, option):
    await dismiss_cookie_banner(page)
    try:
        await option.click(timeout=3500)
    except PlaywrightTimeoutError:
        await dismiss_cookie_banner(page)
        await option.click()


async def verify(page, item, db, solver, delay):
    await page.goto(item["url"], wait_until="domcontentloaded", timeout=45000)
    await solver.pass_gate(page)
    info = page.get_by_role("region", name="Product information", exact=True)
    await info.wait_for(timeout=20000)
    await settle(page)
    await dismiss_cookie_banner(page)
    more = page.get_by_role("button", name="Show More Colors", exact=True)
    if await more.count() and await more.is_visible():
        await more.click()
    colors_group = page.get_by_role("radiogroup", name="Color options", exact=True)
    colors = []
    if await colors_group.count():
        for radio in await colors_group.get_by_role("radio").all():
            label = await radio.get_attribute("aria-label")
            label = label or await radio.get_attribute("title") or (await radio.inner_text()).strip()
            if not label:
                image = radio.locator("img").first
                label = await image.get_attribute("alt") if await image.count() else ""
            if not label:
                raise RuntimeError("UNLABELED_COLOR")
            colors.append(label)
    if not colors:
        colors = [""]
    occurrences = {}
    for color in colors:
        occurrence = occurrences.get(color, 0)
        occurrences[color] = occurrence + 1
        if color:
            print(f"Product {item['id']}: selecting {color} option {occurrence+1}",flush=True)
            # Some color pages expose a different subset or ordering of sibling colors.
            # Return to the original page so duplicate color labels keep their index.
            if product_id(page.url) != item['id']:
                await page.goto(item['url'],wait_until='domcontentloaded',timeout=45000)
                await solver.pass_gate(page)
                await info.wait_for(timeout=20000)
                await settle(page)
                await dismiss_cookie_banner(page)
                more = page.get_by_role('button',name='Show More Colors',exact=True)
                if await more.count() and await more.is_visible():
                    await more.click()
            radio = page.get_by_role("radiogroup", name="Color options", exact=True).get_by_role("radio", name=color, exact=True).nth(occurrence)
            if not await radio.is_enabled():
                raise RuntimeError("COLOR_UNAVAILABLE_REQUIRES_REVIEW")
            await click_option(page,radio)
            await solver.pass_gate(page)
            await page.get_by_role("heading", name="Color " + color, exact=True).wait_for(timeout=30000)
            await settle(page)
            await dismiss_cookie_banner(page)
        selection = page.get_by_role("region", name="Product selection and purchase", exact=True)
        gallery_urls = await read_gallery(page,color)
        size_group = page.get_by_role("radiogroup", name="Size", exact=True)
        labels = []
        if await size_group.count():
            for radio in await size_group.get_by_role("radio").all():
                label = await radio.get_attribute("aria-label") or (await radio.inner_text()).strip()
                if not label:
                    raise RuntimeError("UNLABELED_SIZE")
                labels.append(label)
        if not labels:
            raise RuntimeError("SIZE_OPTIONS_MISSING")
        for size in labels:
            await dismiss_cookie_banner(page)
            radio = page.get_by_role("radiogroup", name="Size", exact=True).get_by_role("radio", name=size, exact=True)
            enabled = await radio.is_enabled()
            price, quantity, note, measurement = "", "", "Size disabled", ""
            if enabled:
                await click_option(page,radio)
                await solver.pass_gate(page)
                await settle(page)
                if await radio.get_attribute("aria-checked") != "true":
                    raise RuntimeError("SIZE_SELECTION_NOT_CONFIRMED")
                gallery_urls = await read_gallery(page,color)
                raw_price = await page.locator("#productMainPriceId").inner_text()
                match = re.fullmatch(r"\s*\$([\d,]+\.\d{2})\s*", raw_price)
                if not match:
                    raise RuntimeError("USD_PRICE_NOT_CONFIRMED")
                price = match.group(1).replace(",", "")
                text = await selection.inner_text()
                stock = re.search(r"Only (\d+) left!?|Almost sold out|Out of stock|Sold out", text, re.I)
                note = stock.group(0) if stock else "SELECTABLE"
                quantity = stock.group(1) or "" if stock else ""
                cart=selection.get_by_role('button',name='Add to Cart',exact=True)
                if not await cart.count() or not await cart.is_enabled():
                    note='SELECTED_PURCHASE_UNAVAILABLE'
                tip = page.get_by_role("tooltip")
                if await tip.count() and await tip.first.is_visible():
                    measurement = await tip.first.inner_text()
            row = dict(source_goods_id=item["id"], variant_goods_id=product_id(page.url),
                       variant_url=page.url, color=color, color_option_index=occurrence,
                       size=size, price_usd=price, stock_status=note, stock_count=quantity,
                       image_url=gallery_urls[0], gallery_urls=" | ".join(gallery_urls),
                       measurements=measurement, checked_at_utc=now(), evidence="PRODUCT_PAGE_SELECTED_VARIANT")
            row['image_scope']='SELECTED_VARIANT_GALLERY' if enabled else 'COLOR_GALLERY_SIZE_UNAVAILABLE'
            with db:
                db.execute("INSERT OR REPLACE INTO variants VALUES (?,?,?,?,?)",
                           (item["id"], row["variant_goods_id"], color + f" [{occurrence}]", size, json.dumps(row)))
        await asyncio.sleep(delay)
        print(f"Product {item['id']}: checked color {color}, {len(labels)} sizes", flush=True)


def export(db, folder):
    rows = [json.loads(r[0]) for r in db.execute("SELECT payload FROM variants ORDER BY source_id,variant_id,color,size")]
    for name, data in [("variants.csv", rows), ("progress.csv", [dict(zip(["goods_id","url","status","error","checked_at"], r)) for r in db.execute("SELECT * FROM products ORDER BY rowid")])]:
        if not data:
            continue
        target = folder / name
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=data[0].keys())
            writer.writeheader()
            for row in data:
                writer.writerow({k: "'" + v if isinstance(v, str) and re.match(r"^[=+@-]", v) else v for k,v in row.items()})
        temporary.replace(target)


def export_products(db, folder, originals):
    statuses = {r[0]: r[1:] for r in db.execute("SELECT id,status,error,checked_at FROM products")}
    variants = {}
    for source_id, payload in db.execute("SELECT source_id,payload FROM variants"):
        variants.setdefault(source_id, []).append(json.loads(payload))
    result = []
    for original in originals:
        row = dict(original)
        gid = row["shein_goods_id"]
        state, error, date = statuses[gid]
        observed = variants.get(gid, [])
        prices = [float(v["price_usd"]) for v in observed if v["price_usd"]]
        row.update(recheck_status=state, recheck_error=error, recheck_checked_at_utc=date,
                   observed_variant_count=len(observed),
                   verified_price_min_usd=f"{min(prices):.2f}" if prices else "",
                   verified_price_max_usd=f"{max(prices):.2f}" if prices else "",
                   variant_details_file="variants.csv")
        result.append(row)
    temporary = folder / "products.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)
    temporary.replace(folder / "products.csv")


def proxy_config(value):
    parts = value.strip().split(":", 3)
    if len(parts) != 4 or not parts[1].isdigit():
        raise ValueError("Proxy must have host:port:username:password format")
    host, port, username, password = parts
    return {"server": f"http://{host}:{port}", "username": username, "password": password}


async def run(args):
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}
    key = ""  # Paid solver disabled; saved API key is never loaded.
    proxies = config.get("proxies", []) if args.proxy else []
    if args.proxy and not proxies:
        raise ValueError("No proxies configured")
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    db = connect(folder / "checkpoint.sqlite")
    with open(args.input, encoding="utf-8-sig", newline="") as fp:
        products = list(csv.DictReader(fp))
    for row in products:
        url = row.get("shein_us_url", "")
        gid = row.get("shein_goods_id", "")
        if urlsplit(url).hostname != "us.shein.com" or product_id(url) != gid:
            raise ValueError("Input contains an invalid SHEIN US product URL")
        with db:
            db.execute("INSERT OR IGNORE INTO products(id,url,status) VALUES (?,?,'pending')", (gid,url))
    queue = asyncio.Queue()
    jobs = db.execute("SELECT id,url FROM products WHERE status != 'complete' ORDER BY rowid").fetchall()
    for gid, url in jobs[:args.limit or len(jobs)]:
        queue.put_nowait({"id":gid,"url":url})
    solver = Solver(key, db, args.max_solves,args.local_vision)
    stop = asyncio.Event()
    failures = []
    navigation_slots=asyncio.Semaphore(4)
    async with async_playwright() as pw:
        contexts=[]
        context_count=min(len(proxies),args.workers) if proxies else 1
        for n in range(context_count):
            proxy=proxy_config(proxies[(n+args.proxy_index)%len(proxies)]) if proxies else None
            profile=folder/f"profile_{'proxy' if proxy else 'direct'}_{n}"
            context=await pw.chromium.launch_persistent_context(str(profile),headless=not args.headed,
                proxy=proxy,locale="en-US",viewport={"width":1365,"height":1000},channel=args.channel,
                ignore_default_args=['--enable-automation'],
                args=['--disable-blink-features=AutomationControlled','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows']+(['--start-minimized'] if args.headed else []))
            await context.add_init_script(SHADOW_DIAGNOSTICS)
            contexts.append(context)
        async def worker(number):
            context=contexts[number%len(contexts)]
            page = await context.new_page()
            page.set_default_timeout(12000)
            async def log_verification(response):
                if '/risk/verify/' not in response.url:
                    return
                with suppress(Exception):
                    result=await response.json()
                    safe={"at":now(),"path":urlsplit(response.url).path,
                          "code":result.get('code'),"message":result.get('msg'),
                          "successful":result.get('successful')}
                    with (folder/f"verification_{number}.jsonl").open('a',encoding='utf-8') as fp:
                        fp.write(json.dumps(safe)+'\n')
            page.on('response',log_verification)
            try:
                while not stop.is_set():
                    try:
                        item = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    try:
                        attempt_started = now()
                        with db:
                            db.execute("UPDATE products SET status='running',error='' WHERE id=?", (item["id"],))
                        print(f"Worker {number+1}: checking {item['id']}", flush=True)
                        async with navigation_slots:
                            await verify(page,item,db,solver,args.delay)
                        with db:
                            db.execute("DELETE FROM variants WHERE source_id=? AND json_extract(payload,'$.checked_at_utc') < ?",
                                       (item["id"], attempt_started))
                        status, error = "complete", ""
                    except Exception as exc:
                        failures.append(item["id"])
                        status, error = "needs_review", type(exc).__name__ + ": " + str(exc).splitlines()[0][:180]
                        for secret in [key] + [p.rsplit(":",1)[-1] for p in proxies]:
                            if secret:
                                error=error.replace(secret,"[REDACTED]")
                        print(f"Worker {number+1}: {item['id']} {error}", flush=True)
                        detail=str(exc)
                        for secret in [key]+[p.rsplit(':',1)[-1] for p in proxies]:
                            if secret:
                                detail=detail.replace(secret,'[REDACTED]')
                        (folder/f"review_{item['id']}.txt").write_text(detail,encoding='utf-8')
                        if any(tag in error for tag in ("RATE_LIMIT", "CAPTCHA_TASK_LIMIT", "ERROR_ZERO_BALANCE", "ERROR_KEY")):
                            stop.set()
                        with suppress(Exception):
                            await page.screenshot(path=str(folder / f"review_{item['id']}.png"), full_page=False)
                            diagnostic = []
                            for frame in page.frames:
                                diagnostic.append({"host": urlsplit(frame.url).hostname,
                                    "elements": await frame.evaluate("""() => [...document.querySelectorAll('img,canvas,button,[class*=captcha],[class*=pic_]')].map(e=>({tag:e.tagName,cls:e.className,id:e.id,text:e.innerText?.slice(0,100),box:e.getBoundingClientRect().toJSON()})).filter(x=>x.box.width>0).slice(0,60)""")})
                            (folder / f"review_{item['id']}.json").write_text(json.dumps(diagnostic), encoding="utf-8")
                    with db:
                        db.execute("UPDATE products SET status=?,error=?,checked_at=? WHERE id=?", (status,error,now(),item["id"]))
                    export(db,folder)
                    export_products(db,folder,products)
                    queue.task_done()
            finally:
                await page.close()
        try:
            await asyncio.gather(*(worker(n) for n in range(args.workers)))
        finally:
            for context in contexts:
                await context.close()
            export(db, folder)
            export_products(db,folder,products)
            print(dict(db.execute("SELECT status,count(*) FROM products GROUP BY status")), flush=True)
            db.close()
    return 2 if failures or stop.is_set() else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="SHEIN_US_fashion_campaigns_Q1_spring_2027.csv")
    parser.add_argument("--output", default="shein_verified")
    parser.add_argument("--config", default=".shein-secrets.json")
    parser.add_argument("--workers", type=int, choices=range(1,6), default=5)
    parser.add_argument("--limit", type=int, default=0, help="0 means all unfinished products")
    parser.add_argument("--max-solves", type=int, default=0, help="Deprecated compatibility option; paid solver disabled")
    parser.add_argument("--delay", type=float, default=1)
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--channel", choices=['chrome','msedge'],default=None)
    parser.add_argument('--local-vision',action='store_true',default=True,help='Local-only vision (always enabled)')
    parser.add_argument("--proxy", action="store_true", help="Use configured sticky proxy per worker")
    parser.add_argument("--proxy-index",type=int,default=0,help="Starting proxy index, zero based")
    arguments = parser.parse_args()
    if arguments.limit < 0 or arguments.max_solves < 0 or arguments.delay < 0:
        parser.error("limit, max-solves and delay must be non-negative")
    sys.exit(asyncio.run(run(arguments)))
