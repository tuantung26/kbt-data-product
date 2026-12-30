"""Experimental color-invariant extraction. No labels or browser interaction."""
import cv2
import numpy as np
from shein_local_vision import grouped_color_components


def color_components(answer,tolerance=16,link_size=21,minimum=40):
    hsv=cv2.cvtColor(answer,cv2.COLOR_RGB2HSV)
    eligible=(hsv[:,:,1]>40)&(hsv[:,:,2]>120)
    colors,counts=np.unique(answer[eligible]//8,axis=0,return_counts=True)
    selected=[];candidates=[]
    for index in np.argsort(counts)[::-1]:
        if counts[index]<12 or len(selected)>=40:break
        color=colors[index].astype(float)*8+4
        if any(np.max(np.abs(color-old))<tolerance for old in selected):continue
        selected.append(color)
        distance=np.max(np.abs(answer.astype(float)-color),axis=2)
        mask=np.uint8((distance<tolerance)&eligible)*255
        for component in grouped_color_components(mask,link_size=link_size,minimum=minimum):
            if any(np.linalg.norm(np.array(component['center'])-old['center'])<18 for old in candidates):continue
            component['color']=color.tolist()
            candidates.append(component)
    return candidates


def contrast_components(answer):
    """Keep compact color regions whose surrounding pixels differ strongly.

    Parameters were selected on nine archived development screenshots. This is
    conservative rejection, not a calibrated probability or an accuracy claim.
    """
    output=[]
    for component in color_components(answer,tolerance=16,link_size=21,minimum=70):
        x,y,w,h=component['box']
        mask=np.zeros(answer.shape[:2],np.uint8);mask[y:y+h,x:x+w]=component['mask']
        ring=(cv2.dilate(mask,np.ones((7,7),np.uint8))>0)&(mask==0)
        if not np.any(ring):continue
        distances=np.max(np.abs(answer[ring].astype(float)-component['color']),axis=1)
        contrast=float(distances.mean())
        if contrast<60:continue
        component['surrounding_contrast']=contrast
        output.append(component)
    return output


def contrast_components_v2(answer):
    """Preserve pale fills and rank duplicate regions after contrast scoring.

    All thresholds are generic color/geometry operations, not class names,
    answers, or per-screenshot coordinate rules. Still requires validation.
    """
    hsv=cv2.cvtColor(answer,cv2.COLOR_RGB2HSV)
    eligible=((hsv[:,:,1]>40)&(hsv[:,:,2]>120))|((hsv[:,:,1]>12)&(hsv[:,:,2]>180))
    colors,counts=np.unique(answer[eligible]//8,axis=0,return_counts=True)
    selected=[];scored=[]
    for index in np.argsort(counts)[::-1]:
        if counts[index]<12 or len(selected)>=40:break
        color=colors[index].astype(float)*8+4
        if any(np.max(np.abs(color-old))<16 for old in selected):continue
        selected.append(color)
        distance=np.max(np.abs(answer.astype(float)-color),axis=2)
        mask=np.uint8((distance<16)&eligible)*255
        for component in grouped_color_components(mask,link_size=21,minimum=70):
            x,y,w,h=component['box']
            full=np.zeros(answer.shape[:2],np.uint8);full[y:y+h,x:x+w]=component['mask']
            ring=(cv2.dilate(full,np.ones((7,7),np.uint8))>0)&(full==0)
            if not np.any(ring):continue
            contrast=float(np.max(np.abs(answer[ring].astype(float)-color),axis=1).mean())
            if contrast<60:continue
            component.update(color=color.tolist(),surrounding_contrast=contrast)
            scored.append(component)
    output=[]
    for candidate in sorted(scored,key=lambda c:c['surrounding_contrast'],reverse=True):
        if any(np.linalg.norm(np.array(candidate['center'])-old['center'])<18 for old in output):continue
        output.append(candidate)
    return output


def hue_components(answer,hue_tolerance=3):
    hsv=cv2.cvtColor(answer,cv2.COLOR_RGB2HSV)
    eligible=(hsv[:,:,1]>40)&(hsv[:,:,2]>120)
    counts=np.bincount(hsv[:,:,0][eligible],minlength=180)
    candidates=[];selected=[]
    for hue in np.argsort(counts)[::-1]:
        hue=int(hue)
        if counts[hue]<20:break
        if any(min(abs(hue-old),180-abs(hue-old))<=hue_tolerance for old in selected):continue
        selected.append(hue)
        diff=np.abs(hsv[:,:,0].astype(int)-hue);diff=np.minimum(diff,180-diff)
        mask=np.uint8((diff<=hue_tolerance)&eligible)*255
        for component in grouped_color_components(mask):
            if any(np.linalg.norm(np.array(component['center'])-old['center'])<18 for old in candidates):continue
            component['hue']=hue
            candidates.append(component)
    return candidates
