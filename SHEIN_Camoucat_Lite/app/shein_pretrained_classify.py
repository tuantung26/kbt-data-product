"""Classify saved image tiles using an unchanged ImageNet-21k/22k head."""
import argparse
import json
import time
from pathlib import Path

import torch
import timm
from PIL import Image
from timm.data import ImageNetInfo,create_transform,resolve_model_data_config,infer_imagenet_subset
import threading

_SHARED=None
_LOCK=threading.Lock()


def classify_pretrained_tiles(images):
    """One cached pretrained classifier for all browser profiles in this process."""
    global _SHARED
    with _LOCK:
        torch.set_num_threads(4)
        if _SHARED is None:
            model=timm.create_model('hf-hub:timm/vit_small_patch16_224.augreg_in21k',pretrained=True).eval()
            info=ImageNetInfo(infer_imagenet_subset(model))
            transform=create_transform(**resolve_model_data_config(model),is_training=False)
            _SHARED=model,info,transform
        model,info,transform=_SHARED
        start=time.monotonic()
        with torch.inference_mode():
            scores=model(torch.stack([transform(image.convert('RGB')) for image in images])).softmax(-1)
        tiles=[]
        for n,row in enumerate(scores,1):
            values,indices=row.topk(5)
            predictions=[{'index':i,'label':info.index_to_description(i),'probability':v}
                         for i,v in zip(indices.tolist(),values.tolist())]
            tiles.append({'tile':n,'label':predictions[0]['label'],'top5':predictions})
        return {'model':'timm/vit_small_patch16_224.augreg_in21k','fixed_pretrained_classes':21843,
                'custom_labels_supplied':False,'seconds_for_batch':time.monotonic()-start,'tiles':tiles}


def run(args):
    torch.set_num_threads(4)
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    model=timm.create_model('hf-hub:'+args.model,pretrained=True).eval()
    info=ImageNetInfo(infer_imagenet_subset(model))
    transform=create_transform(**resolve_model_data_config(model),is_training=False)
    tasks=[]
    for source in args.metadata:
        metadata=Path(source)
        content=json.loads(metadata.read_text(encoding='utf-8'))
        image=Image.open(metadata.with_suffix('.png')).convert('RGB')
        for index,b in enumerate(content['tile_boxes'],1):
            crop=image.crop((b['x'],b['y'],b['x']+b['width'],b['y']+b['height']))
            tasks.append((str(metadata),index,transform(crop)))
    records=[]
    started=time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(tasks),8):
            batch=tasks[offset:offset+8]
            logits=model(torch.stack([v[2] for v in batch]))
            for (source,tile,_),scores in zip(batch,logits):
                values,indices=scores.softmax(-1).topk(5)
                predictions=[{'index':i,'label':info.index_to_description(i),'probability':round(v,4)} for i,v in zip(indices.tolist(),values.tolist())]
                record={'source':source,'tile':tile,'predictions':predictions}
                records.append(record)
                print(json.dumps({'tile':tile,'labels':[v['label'] for v in predictions[:3]]},ensure_ascii=False),flush=True)
    summary={'model':args.model,'parameters':sum(p.numel() for p in model.parameters()),
             'pretrained_classes':model.num_classes,'tiles':len(records),'device':'cpu',
             'inference_seconds':round(time.monotonic()-started,3),'custom_labels_supplied':False,
             'trained_on_these_images':False}
    (root/'predictions.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='timm/vit_small_patch16_224.augreg_in21k')
    parser.add_argument('--metadata',nargs='+',required=True)
    parser.add_argument('--output',default='shein_smoke_pretrained_vit')
    run(parser.parse_args())
