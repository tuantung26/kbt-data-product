"""Pinned, image-only small embedding candidates for offline icon evaluation."""
import torch
from shein_icon_matchers import VitSmallIconMatcher

REPOSITORIES={
 'dinov3_small':('timm/vit_small_patch16_dinov3.lvd1689m','3bf4720a82ec2066db88137180ff1f83a675cef0'),
 'tinyclip_8m':('wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M','a2a8c6eaa2549ad66eb7c31b85022bf58273a26c'),
 'tinyclip_39m':('wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M','07a4b0bc751cb64fecd2b661c048c1dd98d69444')}


class DinoV3SmallMatcher(VitSmallIconMatcher):
    def __init__(self,pooling='cls',image_size=256):
        import timm
        from timm.data import create_transform,resolve_model_data_config
        torch.set_num_threads(4)
        self.repo,self.revision=REPOSITORIES['dinov3_small']
        self.model=timm.create_model('hf-hub:'+self.repo+'@'+self.revision,pretrained=True).eval()
        if image_size!=256:self.model.set_input_size(img_size=image_size)
        self.config=resolve_model_data_config(self.model)
        self.config['input_size']=(3,image_size,image_size)
        self.transform=create_transform(**self.config,is_training=False)
        self.parameters=sum(p.numel() for p in self.model.parameters())
        self.pooling=pooling;self.image_size=image_size;self.name='dinov3_small_'+pooling+'_'+str(image_size)

    def encode(self,batch):
        features=self.model.forward_features(batch)
        if self.pooling=='cls':return features[:,0]
        if self.pooling=='avg':return self.model.forward_head(features,pre_logits=True)
        if self.pooling!='foreground':raise ValueError('Unknown feature pooling')
        mean=batch.new_tensor(self.config['mean'])[None,:,None,None]
        std=batch.new_tensor(self.config['std'])[None,:,None,None]
        # Input is the same black-on-white canonical glyph for every method.
        # Pool patches by visible ink occupancy, not by a stored object label.
        darkness=(1-(batch*std+mean).mean(1,keepdim=True)).clamp(0,1)
        patch=self.model.patch_embed.patch_size
        weights=torch.nn.functional.avg_pool2d(darkness,patch,stride=patch).flatten(1)
        tokens=features[:,self.model.num_prefix_tokens:]
        if tokens.shape[1]!=weights.shape[1]:raise ValueError('Foreground pooling patch count mismatch')
        return (tokens*weights[:,:,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(1e-6)


class TinyClipMatcher(VitSmallIconMatcher):
    def __init__(self,size='8m'):
        from transformers import CLIPVisionModelWithProjection,CLIPImageProcessor
        torch.set_num_threads(4)
        self.repo,self.revision=REPOSITORIES['tinyclip_'+size]
        self.model,loading=CLIPVisionModelWithProjection.from_pretrained(self.repo,revision=self.revision,output_loading_info=True)
        if loading['missing_keys'] or loading['mismatched_keys']:
            raise ValueError('TinyCLIP vision weights were not loaded completely: '+str(loading))
        self.model.eval()
        self.processor=CLIPImageProcessor.from_pretrained(self.repo,revision=self.revision)
        self.transform=lambda im:self.processor(images=im,return_tensors='pt')['pixel_values'][0]
        self.parameters=sum(p.numel() for p in self.model.parameters());self.name='tinyclip_'+size+'_image_only'

    def encode(self,batch):return self.model(pixel_values=batch).image_embeds
