"""Rendered feedback must finish before another visual answer is recognized."""

CHALLENGE_FEEDBACK = r"""() => {
 const roots=[document,...(window.__sheinVisibleRoots||[])];
 return roots.flatMap(r=>[...r.querySelectorAll('*')]).filter(e=>{
  if(e.childElementCount)return false;
  const text=(e.textContent||'').trim();
  if(!/^(verification failed|verification successful|verification success|please try again)[.!]?$/i.test(text))return false;
  const b=e.getBoundingClientRect();if(!b.width||!b.height)return false;
  for(let p=e;p;p=p.parentElement){const s=getComputedStyle(p);if(s.display==='none'||s.visibility==='hidden'||s.opacity==='0')return false;}
  return true;
 }).map(e=>e.textContent.trim());
}"""


def ready_for_recognition(feedback, image_has_content, unchanged_blocked_image=False):
    return bool(not feedback and image_has_content and not unchanged_blocked_image)
