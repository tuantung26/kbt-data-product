"""Explicit experimental pair matcher selection, independent of text classifiers."""
PAIR_MATCHERS=('vit_small','mobileclip2_s0','mobileclip2_s0_pool','mobileclip2_s2','mobileclip2_s0_s2_fusion','iconclip_b32','dinov3_small_adapted','xfeat_lighterglue','aliked_lightglue')


def create_pair_matcher(name,artifact=None):
    from shein_icon_matchers import LearnedIconMatcher,MobileClip2IconMatcher,RotationPooledMobileClip2
    if name=='vit_small':return None
    if name=='dinov3_small_adapted':
        if not artifact:raise ValueError('A validated local adapter artifact is required')
        from shein_dino_adapter import DomainAwareDinoMatcher
        return DomainAwareDinoMatcher(artifact,require_promotion=True)
    if name=='iconclip_b32':
        from shein_icon_matchers import IconClipMatcher
        return IconClipMatcher()
    if name=='mobileclip2_s0_s2_fusion':
        from shein_pair_fusion import MobileClipPairFusion
        return MobileClipPairFusion()
    if name=='mobileclip2_s0_pool':return RotationPooledMobileClip2()
    if name in ('mobileclip2_s0','mobileclip2_s2'):return MobileClip2IconMatcher('S2' if name.endswith('s2') else 'S0')
    if name in ('xfeat_lighterglue','aliked_lightglue'):return LearnedIconMatcher(name)
    raise ValueError('Unsupported pair matcher')


def match_reference_embedding(engine,images,reference):
    import torch
    with torch.inference_mode():
        batch=torch.stack([engine.transform(im) for im in [reference]+images])
        features=torch.nn.functional.normalize(engine.encode(batch),dim=-1)
        scores=(features[1:]@features[0]).tolist()
    chosen=sorted(range(len(images)),key=lambda i:scores[i],reverse=True)[:3]
    return [{'tile':i+1,'reference_similarity':score} for i,score in enumerate(scores)],sorted(i+1 for i in chosen)
