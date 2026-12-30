"""Local learned pair matchers for rotation-aware icon experiments."""
import itertools,time
import cv2,numpy as np,torch
from shein_local_vision import normalize


def symbol_image(mask,angle=0):
    side=max(mask.shape)*3;canvas=np.zeros((side,side),np.uint8)
    y=(side-mask.shape[0])//2;x=(side-mask.shape[1])//2
    canvas[y:y+mask.shape[0],x:x+mask.shape[1]]=mask
    rotated=cv2.warpAffine(canvas,cv2.getRotationMatrix2D((side/2,side/2),angle,1),(side,side),flags=cv2.INTER_NEAREST)
    ys,xs=np.where(rotated>0)
    cropped=rotated[ys.min():ys.max()+1,xs.min():xs.max()+1]
    return np.repeat((255-normalize(cropped))[:,:,None],3,axis=2)


def assignment(scores):
    scores=np.asarray(scores,float)
    if scores.ndim!=2 or scores.shape[0]!=scores.shape[1] or not 2<=len(scores)<=5:
        return {'status':'invalid_component_counts'}
    ranked=sorted(((sum(scores[i,j] for i,j in enumerate(p)),p) for p in itertools.permutations(range(len(scores)))),reverse=True)
    best,order=ranked[0];margin=(best-ranked[1][0])/len(scores)
    return {'status':'candidate' if best>0 and margin>0 else 'ambiguous','assignment':list(order),
      'mean_score':best/len(scores),'assignment_margin':margin,'scores':scores.tolist(),
      'calibrated_for_live_submission':False}


class LearnedIconMatcher:
    def __init__(self,name):
        from kornia.feature import XFeat,ALIKED,LightGlue
        torch.set_num_threads(4);self.name=name
        if name=='xfeat_lighterglue':
            self.extractor=XFeat.from_pretrained(top_k=256)
            self.matcher=LightGlue(features='xfeat').eval()
        elif name=='aliked_lightglue':
            self.extractor=ALIKED.from_pretrained(model_name='aliked-n16',max_num_keypoints=256)
            self.matcher=LightGlue(features='aliked').eval()
        else:raise ValueError('Unknown learned icon matcher: '+name)
        self.parameters=sum(p.numel() for model in (self.extractor,self.matcher) for p in model.parameters())

    def extract(self,images):
        output=[]
        for start in range(0,len(images),8):
            batch=torch.from_numpy(np.stack(images[start:start+8])).permute(0,3,1,2).float()/255
            with torch.inference_mode():
                features=self.extractor.detectAndCompute(batch) if self.name=='xfeat_lighterglue' else self.extractor(batch)
            for f in features:
                keypoints=f['keypoints'] if isinstance(f,dict) else f.keypoints
                descriptors=f['descriptors'] if isinstance(f,dict) else f.descriptors
                output.append({'keypoints':keypoints[None],'descriptors':descriptors[None],
                  'image_size':torch.tensor([[128.,128.]])})
        return output

    def pair_score(self,left,right):
        n0,n1=left['keypoints'].shape[1],right['keypoints'].shape[1]
        if min(n0,n1)<3:return 0.,{'matches':0,'inliers':0}
        with torch.inference_mode():out=self.matcher({'image0':left,'image1':right})
        pairs=out['matches'][0].cpu().numpy();scores=out['scores'][0].cpu().numpy()
        if len(pairs)<3:return 0.,{'matches':len(pairs),'inliers':0}
        a=left['keypoints'][0,pairs[:,0]].cpu().numpy();b=right['keypoints'][0,pairs[:,1]].cpu().numpy()
        _,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=1000,confidence=.99)
        if inliers is None:return 0.,{'matches':len(pairs),'inliers':0}
        good=inliers.ravel().astype(bool)
        score=float(scores[good].sum()/min(n0,n1)) if np.count_nonzero(good)>=3 else 0.
        return score,{'matches':len(pairs),'inliers':int(good.sum())}

    def match(self,references,targets,step=30):
        started=time.monotonic();angles=list(range(0,360,step))
        images=[symbol_image(r['mask']) for r in references]
        images += [symbol_image(t['mask'],angle) for t in targets for angle in angles]
        features=self.extract(images);scores=np.zeros((len(references),len(targets)));evidence=[]
        for i in range(len(references)):
            row=[]
            for j in range(len(targets)):
                options=[]
                for k,angle in enumerate(angles):
                    value,detail=self.pair_score(features[i],features[len(references)+j*len(angles)+k])
                    options.append((value,angle,detail))
                value,angle,detail=max(options,key=lambda item:item[0]);scores[i,j]=value
                row.append({'angle':angle,**detail})
            evidence.append(row)
        return {**assignment(scores),'method':self.name,'parameters':self.parameters,
          'seconds':time.monotonic()-started,'rotation_step':step,
          'keypoints_per_reference':[f['keypoints'].shape[1] for f in features[:len(references)]],
          'pair_evidence':evidence}


class VitSmallIconMatcher:
    def __init__(self):
        from shein_live25_models import load
        self.model,_,self.transform=load('vit_small_patch16_224.augreg_in21k')
        self.parameters=sum(p.numel() for p in self.model.parameters())
        self.name='vit_small_canonical_rotation'

    def encode(self,batch):
        return self.model.forward_head(self.model.forward_features(batch),pre_logits=True)

    def match(self,references,targets,step=30):
        from PIL import Image
        from shein_view_cache import encode_views
        started=time.monotonic();angles=list(range(0,360,step))
        images=[symbol_image(r['mask']) for r in references]
        images += [symbol_image(t['mask'],angle) for t in targets for angle in angles]
        with torch.inference_mode():
            f=encode_views(self,images)
        s=f[:len(references)]@f[len(references):].T
        scores=s.reshape(len(references),len(targets),len(angles)).max(-1).values.cpu().numpy()
        return {**assignment(scores),'method':self.name,'parameters':self.parameters,
          'seconds':time.monotonic()-started,'rotation_step':step}


class MobileClip2IconMatcher(VitSmallIconMatcher):
    def __init__(self,variant='S0'):
        import open_clip
        from timm.utils import reparameterize_model
        torch.set_num_threads(4)
        if variant not in ('S0','S2'):raise ValueError('Unsupported MobileCLIP2 variant')
        full,_,self.transform=open_clip.create_model_and_transforms('hf-hub:timm/MobileCLIP2-'+variant+'-OpenCLIP')
        visual=full.visual.eval()
        with torch.inference_mode():baseline=visual(torch.zeros(1,3,256,256))
        self.model=reparameterize_model(visual).eval()
        with torch.inference_mode():converted=self.model(torch.zeros(1,3,256,256))
        self.reparameterization_error=float((baseline-converted).abs().max())
        if self.reparameterization_error>1e-3:raise ValueError('MobileCLIP reparameterization mismatch')
        self.name='mobileclip2_'+variant.lower()+'_image_only';self.parameters=sum(p.numel() for p in self.model.parameters())

    def encode(self,batch):return self.model(batch)


class RotationPooledMobileClip2(MobileClip2IconMatcher):
    def match(self,references,targets,step=30):
        from PIL import Image
        started=time.monotonic();angles=list(range(0,360,step));components=references+targets
        images=[symbol_image(c['mask'],angle) for c in components for angle in angles]
        features=[]
        with torch.inference_mode():
            for start in range(0,len(images),8):
                batch=torch.stack([self.transform(Image.fromarray(im)) for im in images[start:start+8]])
                features.append(torch.nn.functional.normalize(self.encode(batch),dim=-1))
            f=torch.cat(features).reshape(len(components),len(angles),-1).mean(dim=1)
            f=torch.nn.functional.normalize(f,dim=-1)
            scores=(f[:len(references)]@f[len(references):].T).cpu().numpy()
        return {**assignment(scores),'method':self.name+'_rotation_pool','parameters':self.parameters,
          'seconds':time.monotonic()-started,'rotation_step':step}


class IconClipMatcher(VitSmallIconMatcher):
    def __init__(self):
        import json
        from pathlib import Path
        import open_clip
        inspected=json.loads(Path('shein_smoke_learning/iconclip_probe/inspection.json').read_text())
        evidence=inspected['architecture_evidence']
        if evidence['module.visual.conv1.weight']['shape']!=[768,3,32,32]:
            raise ValueError('Published IconCLIP checkpoint is not the verified ViT-B/32 architecture')
        torch.set_num_threads(4)
        checkpoint=torch.load(inspected['checkpoint_path'],weights_only=True,map_location='cpu',mmap=True)
        prefix='module.visual.'
        state={key[len(prefix):]:value for key,value in checkpoint['state_dict'].items() if key.startswith(prefix)}
        full,_,self.transform=open_clip.create_model_and_transforms('ViT-B-32',pretrained=None)
        self.model=full.visual.eval();self.model.load_state_dict(state,strict=True)
        self.parameters=sum(p.numel() for p in self.model.parameters());self.name='iconclip_b32_image_only'
        print('IconCLIP pretrained visual weights loaded strictly from pinned revision '+inspected['revision'],flush=True)

    def encode(self,batch):return self.model(batch)
