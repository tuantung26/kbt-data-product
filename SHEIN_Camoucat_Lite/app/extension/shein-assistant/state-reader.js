// The extension installs its shadow-root registry at document_start. This reader
// only checks computed styles for relevant text and image elements, rather than
// every element and all of its ancestors on every model/click observation.
export function readChallengeState() {
  const roots = [document, ...(window.__sheinVisibleRoots || []).filter(r => r.host?.isConnected)];
  const visibility = new WeakMap();
  function visible(element) {
    if (visibility.has(element)) return visibility.get(element);
    const b = element.getBoundingClientRect();
    if (b.width <= 0 || b.height <= 0) { visibility.set(element, false); return false; }
    let ok = true;
    for (let p = element; p;) {
      const s = getComputedStyle(p);
      if (s.display === 'none' || s.visibility === 'hidden' || s.opacity === '0') { ok = false; break; }
      p = p.parentElement || p.getRootNode()?.host;
    }
    visibility.set(element, ok); return ok;
  }
  const all = selector => roots.flatMap(r => [...r.querySelectorAll(selector)]).filter(visible);
  const textPattern = /^(?:please click|(?:please )?select(?: the)? (?:3|three) images|I am human$|verification fail|verification success|authentication fail|please try again)|access timed out[\s\S]*refresh the page/i;
  const texts = [];
  for (const root of roots) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const text = node.nodeValue.trim();
      if (text && textPattern.test(text) && node.parentElement && visible(node.parentElement)) texts.push(text);
    }
  }
  const feedback = texts.filter(t => /^(verification failed|verification successful|verification success|authentication failed|please try again)[.!]?$/i.test(t));
  const timeout = texts.some(t => /access timed out[\s\S]*refresh the page/i.test(t));
  const orderedText = texts.find(t => /^please click.*(?:icons|image)/i.test(t));
  const gridText = texts.find(t => /^(?:please )?select(?: the)? (?:3|three) images/i.test(t));
  const human = texts.some(t => /^I am human$/i.test(t));
  const rect = e => e.getBoundingClientRect().toJSON();
  const ck = orderedText ? all('.ck-canvas')[0] : null;
  const hint = orderedText ? all('.ck-legend-canvas')[0] : null;
  const imgs = gridText ? all('img') : [];
  const tiles = imgs.filter(e => { const b=rect(e); return b.width>=70&&b.width<=125&&b.height>=70&&b.height<=125; })
    .sort((a,b) => Math.round(rect(a).y/10)-Math.round(rect(b).y/10)||rect(a).x-rect(b).x);
  const ref = tiles.length === 9 ? imgs.find(e => { const b=rect(e), f=rect(tiles[0]); return b.width>=20&&b.width<=70&&b.height>=20&&b.height<=70&&b.y<f.y&&b.x>f.x; }) : null;
  const kind = orderedText&&ck&&hint ? 'ordered_icons' : gridText&&tiles.length===9 ? (ref?'reference_grid':'text_grid') : 'none';
  const elements = kind==='ordered_icons' ? [ck,hint] : kind!=='none' ? [...tiles,...(ref?[ref]:[])] : [];
  let loaded = elements.length > 0;
  const assets=[]; const cache=window.__sheinAssetReady||(window.__sheinAssetReady=new Map());
  for (const element of elements) {
    for (const node of [element,...element.querySelectorAll('img,canvas')]) {
      if (node.tagName==='IMG') { loaded=loaded&&node.complete&&node.naturalWidth>0; assets.push(node.currentSrc||node.src); }
      if (node.tagName==='CANVAS') loaded=loaded&&node.width>0&&node.height>0;
      const urls=[...getComputedStyle(node).backgroundImage.matchAll(/url\(["']?(.*?)["']?\)/g)].map(m=>m[1]);
      for (const url of urls) {
        assets.push(url);
        if (!cache.has(url)) {
          const image=new Image(); const item={ready:false}; cache.set(url,item);
          image.onload=()=>{item.ready=true;}; image.onerror=()=>{item.failed=true;}; image.src=url;
          if (image.complete&&image.naturalWidth) item.ready=true;
        }
        loaded=loaded&&cache.get(url).ready;
      }
    }
  }
  loaded=loaded&&document.fonts.status==='loaded';
  const boxes=elements.map(rect);
  const confirm=kind==='ordered_icons' ? all('.ck-confirm-btn,.ck-confirm,.ck-submit-btn')[0] : null;
  return {kind,instruction:orderedText||gridText||'',feedback,timeout,loaded,boxes,
    image:kind==='ordered_icons'?rect(ck):null,hint:kind==='ordered_icons'?rect(hint):null,
    tiles:kind.endsWith('grid')?tiles.map(rect):[],reference:ref?rect(ref):null,
    confirm:confirm?rect(confirm):null,human,
    assetKey:JSON.stringify([kind,orderedText||gridText||'',assets,boxes.map(b=>[b.x,b.y,b.width,b.height])]),
    // Attaching the browser debugger can move a centered widget. Geometry is
    // essential for click validation, but must not masquerade as a new puzzle.
    changeKey:JSON.stringify([kind,orderedText||gridText||'',assets,human,timeout,loaded]),
    viewport:{width:innerWidth,height:innerHeight,scrollX,scrollY},manualInteraction:!!window.__sheinLocalManualInput,
    tileAssets:tiles.map(e=>e.currentSrc||e.src),referenceAsset:ref?(ref.currentSrc||ref.src):null};
}
