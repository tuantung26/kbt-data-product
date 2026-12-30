"""Local image-analysis experiments for SHEIN visual challenges.

Outputs scores and candidate matches. Confidence needs calibration on real samples.
"""
import argparse
import itertools
import json
import time
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

AUDIT_GRID_LABELS=['person riding a bicycle','person rowing a boat','person playing soccer',
                  'person playing basketball','scared face','heart eyes face','apple',
                  'wristwatch','guitar','sandwich','wall clock','bowls','compact mirror',
                  'makeup brush','screwdriver','pen']

_CLASSIFIER_CACHE={}
_CLASSIFIER_LOAD_LOCK=threading.Lock()
_CLASSIFIER_INFERENCE_LOCK=threading.Lock()


def shared_grid_classifier(labels):
    """One classifier per vocabulary per process, shared across browser profiles."""
    key=tuple(labels)
    with _CLASSIFIER_LOAD_LOCK:
        if key not in _CLASSIFIER_CACHE:
            _CLASSIFIER_CACHE[key]=GridClassifier(list(labels))
        return _CLASSIFIER_CACHE[key]


def shared_grid_classify(classifier,images):
    """Bound CPU/memory use when several profiles request inference together."""
    with _CLASSIFIER_INFERENCE_LOCK:
        return classifier.classify(images)


def crop(image, box):
    x,y,width,height=box
    return image[y:y+height,x:x+width]


def components(mask, minimum=25, maximum=5000):
    count,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    results=[]
    for index in range(1,count):
        x,y,width,height,area=stats[index]
        if minimum<=area<=maximum and width>5 and height>5:
            results.append({'mask':np.uint8(labels[y:y+height,x:x+width]==index)*255,
                            'center':centers[index].tolist(),'box':[int(x),int(y),int(width),int(height)]})
    return results


def normalize(mask, side=128):
    height,width=mask.shape
    factor=(side-24)/max(width,height)
    scaled=cv2.resize(mask,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
    canvas=np.zeros((side,side),np.uint8)
    y=(side-scaled.shape[0])//2
    x=(side-scaled.shape[1])//2
    canvas[y:y+scaled.shape[0],x:x+scaled.shape[1]]=scaled
    return canvas


def reference_symbols(mask):
    active=np.uint8(np.any(mask>0,axis=0)).reshape(1,-1)
    active=cv2.morphologyEx(active,cv2.MORPH_CLOSE,np.ones((1,4),np.uint8))[0]
    edges=np.diff(np.pad(active.astype(np.int8),(1,1)))
    results=[]
    for left,right in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
        symbol=mask[:,left:right]
        rows=np.where(np.any(symbol>0,axis=1))[0]
        if right-left>=5 and len(rows)>5:
            results.append({'mask':symbol[rows[0]:rows[-1]+1], 'box':[int(left),int(rows[0]),int(right-left),int(rows[-1]-rows[0]+1)]})
    return results


def overlap(left,right):
    a=normalize(left)>0
    # Rotate with spare canvas, then crop and normalize again. Normalizing first
    # distorts comparisons when a thin symbol becomes wider after rotation.
    side=max(right.shape)*3
    b=np.zeros((side,side),np.uint8)
    y=(side-right.shape[0])//2;x=(side-right.shape[1])//2
    b[y:y+right.shape[0],x:x+right.shape[1]]=right
    best=0
    for angle in range(-180,180,5):
        matrix=cv2.getRotationMatrix2D((side/2,side/2),angle,1)
        rotated=cv2.warpAffine(b,matrix,(side,side),flags=cv2.INTER_NEAREST)
        ys,xs=np.where(rotated>0)
        if not len(xs):
            continue
        rotated=normalize(rotated[ys.min():ys.max()+1,xs.min():xs.max()+1])>0
        intersection=np.count_nonzero(a&rotated)
        union=np.count_nonzero(a|rotated)
        best=max(best,intersection/max(union,1))
    return float(best)


def fill_outline(mask):
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    filled=np.zeros_like(mask)
    cv2.drawContours(filled,contours,-1,255,cv2.FILLED)
    return filled


def grouped_color_components(mask,link_size=11,minimum=70):
    from shein_click_geometry import interior_point,validate_component_point
    # Separate pieces of one icon (e.g. ice cream scoop and cone) share a fill.
    linked=cv2.dilate(mask,np.ones((link_size,link_size),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(linked,8)
    output=[]
    for index in range(1,count):
        pixels=(labels==index)&(mask>0)
        ys,xs=np.where(pixels)
        if not minimum<=len(xs)<=2500:
            continue
        x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
        if x1-x0>90 or y1-y0>90:
            continue
        foreground=np.uint8(pixels[y0:y1,x0:x1])*255
        click=interior_point(foreground)
        component={'mask':foreground,
                       'center':[float(xs.mean()),float(ys.mean())],
                       'click_point':[int(x0+click['x']),int(y0+click['y'])],
                       'click_clearance_px':click['edge_clearance_px'],
                       'box':[int(x0),int(y0),int(x1-x0),int(y1-y0)]}
        validate_component_point(component)
        output.append(component)
    return output


def icon_components(image_path, reference_box, answer_box):
    image=np.array(Image.open(image_path).convert('RGB'))
    reference=crop(image,reference_box)
    answer=crop(image,answer_box)
    gray=cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY)
    references=reference_symbols(np.uint8(gray<100)*255)
    hsv=cv2.cvtColor(answer,cv2.COLOR_RGB2HSV)
    # Flat icon fills can be blue, pink, orange, green, etc. Extract frequent
    # saturated colors separately so nearby background hues cannot merge them.
    eligible=answer[(hsv[:,:,1]>40)&(hsv[:,:,2]>140)]
    answers=[]
    if len(eligible):
        colors,counts=np.unique(eligible//8,axis=0,return_counts=True)
        selected=[]
        for index in np.argsort(counts)[::-1]:
            if counts[index]<12 or len(selected)>=30:
                break
            color=colors[index].astype(float)*8+4
            if any(np.max(np.abs(color-old))<28 for old in selected):
                continue
            selected.append(color)
            distance=np.max(np.abs(answer.astype(float)-color),axis=2)
            mask=np.uint8((distance<28)&(hsv[:,:,1]>35)&(hsv[:,:,2]>120))*255
            for component in grouped_color_components(mask):
                if not any(np.linalg.norm(np.array(component['center'])-old['center'])<18 for old in answers):
                    answers.append(component)
    return references,answers


def icon_matches(image_path, reference_box, answer_box):
    references,answers=icon_components(image_path,reference_box,answer_box)
    if not references or len(answers)<len(references):
        return {'status':'insufficient_components','reference_count':len(references),'answer_count':len(answers)}
    if len(answers)>12 or len(references)>5:
        return {'status':'too_many_components','reference_count':len(references),'answer_count':len(answers)}
    scores=np.array([[max(overlap(r['mask'],a['mask']),
                         .8*overlap(fill_outline(r['mask']),fill_outline(a['mask']))+
                         .2*overlap(r['mask'],a['mask']))
                      for a in answers] for r in references])
    options=sorted(((sum(scores[i,j] for i,j in enumerate(choice)),choice)
                    for choice in itertools.permutations(range(len(answers)),len(references))),reverse=True)
    _,chosen=options[0]
    margin=(options[0][0]-options[1][0])/len(references) if len(options)>1 else 1
    points=[]
    for i,j in enumerate(chosen):
        center=answers[j]['click_point']
        points.append({'x':float(center[0]+answer_box[0]),'y':float(center[1]+answer_box[1]),
                       'similarity':float(scores[i,j])})
    return {'status':'candidate','method':'rotation_tolerant_silhouette','points':points,
            'assignment_margin':float(margin),'scores':scores.tolist(),
            'reference_count':len(references),'answer_count':len(answers),
            'calibrated_for_automatic_submission':False}


from shein_vit_small_grid import VitSmallGridClassifier as GridClassifier


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['icons','grid'])
    parser.add_argument('--image',required=True)
    parser.add_argument('--reference-box',nargs=4,type=int)
    parser.add_argument('--answer-box',nargs=4,type=int)
    parser.add_argument('--tile-boxes',help='JSON file containing nine [x,y,width,height] boxes')
    parser.add_argument('--labels',default='apple,pizza,sandwich,wristwatch,electric guitar,drum set,banana,orange,pear')
    parser.add_argument('--output',help='Save analysis results as JSON')
    args=parser.parse_args()
    if args.mode=='icons':
        if not args.reference_box or not args.answer_box:
            parser.error('icons requires reference-box and answer-box')
        result=icon_matches(args.image,args.reference_box,args.answer_box)
    else:
        if not args.tile_boxes:
            parser.error('grid requires tile-boxes')
        boxes=json.loads(Path(args.tile_boxes).read_text(encoding='utf-8'))
        image=Image.open(args.image).convert('RGB')
        tiles=[image.crop((x,y,x+width,y+height)) for x,y,width,height in boxes]
        result=GridClassifier(args.labels.split(',')).classify(tiles)
    serialized=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        Path(args.output).write_text(serialized,encoding='utf-8')
    print(serialized)


if __name__=='__main__':
    main()
