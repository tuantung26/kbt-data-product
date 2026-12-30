"""Use a reviewed-domain vision adapter; retain the base for other styles.

The domain gallery contains training reference silhouettes only. It contains no
target images, answers, class names or click coordinates.
"""
import json
from collections import OrderedDict
import hashlib
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from peft import PeftModel

from shein_icon_matchers import symbol_image
from shein_small_embedding_matchers import DinoV3SmallMatcher
from shein_recognition_views import match_views


def signature(mask):
    image=Image.fromarray(symbol_image(mask)).resize((64,64),Image.Resampling.BILINEAR)
    return np.array(image)[:,:,0]<128


def domain_scores(references,gallery,cache=None):
    result=[]
    for reference in references:
        key=None
        if cache is not None:
            mask=reference['mask']
            key=hashlib.sha256(str((mask.shape,mask.dtype.str)).encode()+mask.tobytes()).digest()
            with cache['lock']:
                if key in cache['values']:
                    value=cache['values'][key];cache['values'].move_to_end(key);result.append(value);continue
        image=signature(reference['mask']);best=0.
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                shifted=np.roll(image,(dy,dx),(0,1))
                intersection=(gallery&shifted).sum(axis=(1,2))
                union=(gallery|shifted).sum(axis=(1,2))
                best=max(best,float((intersection/np.maximum(union,1)).max()))
        result.append(best)
        if cache is not None:
            with cache['lock']:
                cache['values'][key]=best;cache['values'].move_to_end(key)
                while len(cache['values'])>512:cache['values'].popitem(last=False)
    return result


def build_gallery(dataset,output):
    dataset=Path(dataset);output=Path(output);output.mkdir(exist_ok=True)
    rows=json.loads((dataset/'manifest.json').read_text())
    unique={}
    for row in rows:
        if row['split']!='train':continue
        for index in range(4):
            mask=np.array(Image.open(Path(row['mask_folder'])/f'reference_{index}.png'))
            value=signature(mask);unique[value.tobytes()]=value
    gallery=np.stack(list(unique.values()))
    calibration=[]
    for row in rows:
        if row['split']!='validation':continue
        refs=[{'mask':np.array(Image.open(Path(row['mask_folder'])/f'reference_{i}.png'))} for i in range(4)]
        calibration.append({'case':row['case'],'reference_iou':domain_scores(refs,gallery)})
    threshold=max(.65,min(.9,min(min(r['reference_iou']) for r in calibration)-.01))
    np.savez_compressed(output/'reference_domain.npz',masks=gallery)
    details={'gallery_items':len(gallery),'source':'Training reference silhouettes only; no answers or target images',
             'threshold':threshold,'calibration_source':'Validation header images only; no pairing labels',
             'calibration':calibration}
    (output/'reference_domain.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    return details


class DomainAwareDinoMatcher:
    def __init__(self,artifact,require_promotion=True):
        artifact=Path(artifact)
        if require_promotion:
            promotion=json.loads((artifact/'promotion.json').read_text())
            if not promotion.get('approved_for_bounded_live_test'):raise ValueError('Adapter has not passed offline promotion checks')
        self.gallery=np.load(artifact/'reference_domain.npz',allow_pickle=False)['masks']
        self.representation=json.loads((artifact/'protocol.json').read_text()).get('recognition_representation','binary')
        self.threshold=json.loads((artifact/'reference_domain.json').read_text())['threshold']
        self.adapted=DinoV3SmallMatcher('foreground',128)
        self.adapted.model=PeftModel.from_pretrained(self.adapted.model,artifact/'best_adapter').eval()
        self.adapted.name='dinov3_small_fg128_lora'
        self.base=DinoV3SmallMatcher('foreground',192)
        self._domain_cache={'values':OrderedDict(),'lock':threading.RLock()}
        self.parameters=sum(p.numel() for engine in (self.adapted,self.base) for p in engine.model.parameters())

    def match(self,references,targets,step=30):
        similarity=domain_scores(references,self.gallery,getattr(self,'_domain_cache',None))
        known=bool(similarity and min(similarity)>=self.threshold)
        engine=self.adapted if known else self.base
        viewed=[]
        for target in targets:
            mask=target.get('recognition_mask',target['mask']) if known else target.get('localization_mask',target['mask'])
            viewed.append({**target,'mask':mask})
        if known and self.representation=='normalized_existing_luminance':
            if any('recognition_image' not in t for t in viewed):return {'status':'recognition_image_required'}
            prediction=match_views(engine,references,viewed,step)
        else:prediction=engine.match(references,viewed,step)
        return {**prediction,'method':'domain_aware_dinov3_lora128_base192',
          'used_adapter':known,'reference_domain_iou':similarity,'domain_threshold':self.threshold,
          'total_loaded_parameters':self.parameters,'backend':engine.name,
          'answer_order_comes_from':'local_model_feature_similarity_only'}
