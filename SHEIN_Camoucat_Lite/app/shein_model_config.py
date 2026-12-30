"""Active grid-classifier policy; experimental image pair matchers have a separate registry."""
VIT_SMALL='vit_small_patch16_224.augreg_in21k'
ACTIVE_MODELS=(VIT_SMALL,)
TEXT_FALLBACK_ENGINE='mobileclip2_s0_text_grid'


def require_active_model(name):
    if name not in ACTIVE_MODELS:
        raise ValueError('Only ViT-Small is enabled: '+VIT_SMALL)
    return name
