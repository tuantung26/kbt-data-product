"""Canonicalize existing icon pixels while preserving internal shade details."""
import time
import cv2
import numpy as np
import torch
from PIL import Image
from shein_icon_matchers import symbol_image,assignment


def normalized_ink(answer,mask,box):
    x,y,w,h=box;crop=answer[y:y+h,x:x+w]
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(float)
    selected=mask>0;low,high=np.percentile(gray[selected],[5,95])
    ink=np.full(mask.shape,255,np.uint8)
    if high-low<12:ink[selected]=20
    else:ink[selected]=np.clip(20+190*(high-gray[selected])/(high-low),20,220).astype(np.uint8)
    return np.repeat(ink[:,:,None],3,axis=2)


def symbol_view(component,angle=0):
    if 'recognition_image' not in component:return symbol_image(component['mask'],angle)
    image=component['recognition_image'];side=max(image.shape[:2])*3
    canvas=np.full((side,side,3),255,np.uint8)
    y=(side-image.shape[0])//2;x=(side-image.shape[1])//2
    canvas[y:y+image.shape[0],x:x+image.shape[1]]=image
    rotated=cv2.warpAffine(canvas,cv2.getRotationMatrix2D((side/2,side/2),angle,1),(side,side),flags=cv2.INTER_NEAREST,borderValue=(255,255,255))
    ys,xs=np.where(np.any(rotated<250,axis=2));crop=rotated[ys.min():ys.max()+1,xs.min():xs.max()+1]
    factor=104/max(crop.shape[:2]);resized=cv2.resize(crop,None,fx=factor,fy=factor,interpolation=cv2.INTER_LINEAR)
    result=np.full((128,128,3),255,np.uint8);y=(128-resized.shape[0])//2;x=(128-resized.shape[1])//2
    result[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    return result


def match_views(engine,references,targets,step=30):
    from shein_view_cache import encode_views
    started=time.monotonic();angles=list(range(0,360,step))
    images=[symbol_view(r) for r in references]+[symbol_view(t,a) for t in targets for a in angles]
    with torch.inference_mode():
        encoded=encode_views(engine,images);similarity=encoded[:len(references)]@encoded[len(references):].T
        scores=similarity.reshape(len(references),len(targets),len(angles)).max(-1).values.numpy()
    return {**assignment(scores),'method':engine.name+'_shade_preserving','parameters':engine.parameters,
            'seconds':time.monotonic()-started,'rotation_step':step,'representation':'normalized_existing_luminance'}
