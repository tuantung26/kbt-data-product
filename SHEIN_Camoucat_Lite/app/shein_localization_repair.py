"""Experimental spatial recovery from original pixels, without pairing labels."""
import cv2
import numpy as np

from shein_click_geometry import interior_point,validate_component_point
from shein_icon_segmentation import contrast_components_v2,color_components
from shein_localization_gate import assess_localization
from shein_recognition_masks import recognition_mask


def full_mask(component,shape):
    result=np.zeros(shape,dtype=bool)
    x,y,w,h=component['box']
    result[y:y+h,x:x+w]=component['mask']>0
    return result


def recovered_components(answer,reference_count):
    height,width=answer.shape[:2]
    seeds=contrast_components_v2(answer)
    original_gate=assess_localization(seeds,reference_count,(width,height))
    if original_gate['eligible_for_further_review']:
        return seeds,{'method':'unchanged_original_eligible','original_gate':original_gate,'changed':False}
    # A bright saturated icon may sit against a bright horizon and narrowly
    # miss the original surrounding-contrast filter. Add all such source-color
    # candidates; the final component count and point-clearance gates still apply.
    for candidate in color_components(answer,tolerance=16,link_size=21,minimum=70):
        hue,saturation,value=cv2.cvtColor(np.uint8([[candidate['color']]]),cv2.COLOR_RGB2HSV)[0,0]
        if saturation<100 or value<170:continue
        pixels=full_mask(candidate,(height,width)).astype(np.uint8)*255
        ring=(cv2.dilate(pixels,np.ones((7,7),np.uint8))>0)&(pixels==0)
        if not np.any(ring):continue
        contrast=float(np.max(np.abs(answer[ring].astype(float)-candidate['color']),axis=1).mean())
        if contrast<50:continue
        candidate['surrounding_contrast']=contrast
        candidate['recovery_seed_source']='bright_saturated_source_color'
        seeds.append(candidate)
    expanded=[]
    for index,seed in enumerate(seeds):
        mask,detail=recognition_mask(answer,seed)
        x,y,w,h=detail.get('recognition_box',seed['box'])
        count=int(np.count_nonzero(mask))
        if w>90 or h>90 or not 70<=count<=2500:continue
        point=interior_point(mask)
        ys,xs=np.where(mask>0)
        component={**seed,'mask':mask,'box':[x,y,w,h],
            'center':[float(x+xs.mean()),float(y+ys.mean())],
            'click_point':[int(x+point['x']),int(y+point['y'])],
            'click_clearance_px':point['edge_clearance_px'],
            'localization_recovery':detail,'seed_indices':[index]}
        validate_component_point(component)
        expanded.append(component)
    # Duplicate fragments may have centers farther apart than 18 px. Compare
    # recovered source pixels instead of selecting a forced number of objects.
    unique=[]
    for candidate in sorted(expanded,key=lambda c:np.count_nonzero(c['mask']),reverse=True):
        candidate_pixels=full_mask(candidate,(height,width))
        match=None
        for existing in unique:
            existing_pixels=full_mask(existing,(height,width))
            intersection=np.count_nonzero(candidate_pixels & existing_pixels)
            minimum=min(np.count_nonzero(candidate_pixels),np.count_nonzero(existing_pixels))
            if intersection/max(minimum,1)>=.65:
                match=existing;break
        if match is None:unique.append(candidate)
        else:match['seed_indices']+=candidate['seed_indices']
    unique.sort(key=lambda c:min(c['seed_indices']))
    return unique,{'method':'recovered_original_pixels_overlap_dedup_v2',
                   'original_gate':original_gate,'original_seed_count':len(seeds),
                   'recovered_count':len(unique),'changed':True,
                   'manual_order_or_object_labels_used':False}
