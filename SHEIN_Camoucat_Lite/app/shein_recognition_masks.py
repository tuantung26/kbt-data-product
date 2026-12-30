"""Recover shaded icon strokes for recognition, preserving localization seeds."""
import cv2
import numpy as np


def recognition_mask(answer, component, padding=25):
    height,width=answer.shape[:2]
    x,y,w,h=component['box'];left=max(0,x-padding);top=max(0,y-padding)
    right=min(width,x+w+padding);bottom=min(height,y+h+padding)
    roi=answer[top:bottom,left:right]
    hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)
    color=np.uint8([[component['color']]])
    hue,saturation,value=cv2.cvtColor(color,cv2.COLOR_RGB2HSV)[0,0].astype(float)
    distance=np.abs(hsv[:,:,0].astype(float)-hue);distance=np.minimum(distance,180-distance)
    chromatic=(distance<=18)&(hsv[:,:,1]>=max(10,saturation*.15))
    pale=(saturation<80)&(hsv[:,:,1]<40)&(hsv[:,:,2]>=max(180,value-60))
    possible=(chromatic|pale)&(hsv[:,:,2]>=max(80,value-110))
    seed=np.zeros(roi.shape[:2],np.uint8)
    seed[y-top:y-top+h,x-left:x-left+w]=np.uint8(component['mask']>0)
    possible|=seed.astype(bool)
    # Connect separated strokes of the same shade; choose the region supported
    # by the existing seed, rather than every similarly colored background.
    linked=cv2.morphologyEx(possible.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    count,labels=cv2.connectedComponents(linked,connectivity=8)
    overlap=np.bincount(labels[seed>0],minlength=count);overlap[0]=0
    if not overlap.any():return component['mask'].copy(),{'status':'original_seed_fallback'}
    selected=(labels==int(overlap.argmax()))&possible
    selected|=seed.astype(bool)
    ys,xs=np.where(selected)
    result=np.uint8(selected[ys.min():ys.max()+1,xs.min():xs.max()+1])*255
    return result,{'status':'expanded_hue_and_value_region','recognition_box':[int(left+xs.min()),int(top+ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)],
      'seed_pixels':int((seed>0).sum()),'recognition_pixels':int(selected.sum()),
      'click_point_changed':False,'parameters':{'hue_tolerance':18,'value_drop':110,'padding':padding,'link_size':9}}
