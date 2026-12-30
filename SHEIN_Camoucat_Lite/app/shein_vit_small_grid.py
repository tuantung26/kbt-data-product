"""ViT-Small adapter for legacy grid callers; no text encoder or other model."""
import time,threading
from functools import lru_cache
from shein_model_config import VIT_SMALL
from shein_wordnet_labels import match_pretrained_label,require_wordnet

_LOCK=threading.Lock()


@lru_cache(maxsize=1)
def engine():
    import torch,timm
    from timm.data import ImageNetInfo,infer_imagenet_subset,create_transform,resolve_model_data_config
    torch.set_num_threads(4)
    model=timm.create_model('hf-hub:timm/'+VIT_SMALL,pretrained=True).eval()
    return torch,model,ImageNetInfo(infer_imagenet_subset(model)),create_transform(**resolve_model_data_config(model),is_training=False)


class VitSmallGridClassifier:
    MODEL='hf-hub:timm/'+VIT_SMALL

    def __init__(self,labels,threads=4):
        require_wordnet()
        self.labels=list(labels)
        with _LOCK:self.torch,self.model,self.info,self.preprocess=engine()
        self.parameter_count=sum(p.numel() for p in self.model.parameters())

    def classify(self,images):
        started=time.monotonic()
        with self.torch.inference_mode():
            scores=self.model(self.torch.stack([self.preprocess(im.convert('RGB')) for im in images])).softmax(-1)
        rows=[]
        for tile,row in enumerate(scores,1):
            values,indices=row.topk(5)
            predictions=[(self.info.index_to_description(index),value) for index,value in zip(indices.tolist(),values.tolist())]
            description=predictions[0][0]
            wnid=self.info.index_to_label_name(indices[0].item())
            evidence={label:match_pretrained_label(wnid,description,label) for label in self.labels}
            matches=[label for label in self.labels if evidence[label]['matched']]
            # An unsupported/ambiguous label stays unselected. Never force the
            # nearest label from a restricted vocabulary onto a prediction.
            label=matches[0] if len(matches)==1 else 'unrecognized'
            rows.append({'tile':tile,'label':label,'similarity':predictions[0][1],
              'margin':predictions[0][1]-predictions[1][1],'top3':predictions[:3],
              'pretrained_top1':description,'pretrained_wnid':wnid,'candidate_label_supported':len(matches)==1,
              'candidate_match_evidence':evidence})
        return {'model':self.MODEL,'parameter_count':self.parameter_count,'seconds_for_batch':time.monotonic()-started,
          'tiles':rows,'calibrated_for_automatic_submission':False,'method':'pretrained_top1_wordnet_noun_ancestry_no_text_encoder'}
