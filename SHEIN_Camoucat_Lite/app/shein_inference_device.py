"""Place image encoders explicitly and return CPU features to existing matchers."""
import os
import threading
import torch

GPU_FORWARD_LOCK=threading.Lock()


def device_choice():
    requested=os.environ.get('SHEIN_INFERENCE_DEVICE','auto').lower()
    if requested not in ('auto','cpu','cuda'):raise ValueError('SHEIN_INFERENCE_DEVICE must be auto, cpu or cuda')
    available=torch.cuda.is_available()
    if requested=='cuda' and not available:raise RuntimeError('CUDA was required but this PyTorch runtime has no usable CUDA device')
    return 'cuda' if available and requested!='cpu' else 'cpu'


def place_encoder(engine,device=None,batch_size=4):
    device=device or device_choice()
    children=[getattr(engine,name) for name in ('base','adapted') if hasattr(engine,name)]
    if children:
        reports=[place_encoder(child,device,batch_size) for child in children]
        return {'device':device,'children':reports}
    model=getattr(engine,'model',None)
    encode=getattr(engine,'encode',None)
    if model is None or encode is None:return {'device':'cpu','reason':'encoder_not_applicable'}
    if getattr(engine,'_inference_device',None)==device:return engine._device_report
    model.to(device=device,dtype=torch.float32).eval()
    engine.inference_batch_size=batch_size
    original=getattr(engine,'_device_original_encode',encode)
    engine._device_original_encode=original
    if device=='cuda':
        def gpu_encode(batch):
            # Keep only one forward active on a small VRAM card. Feature matching
            # and cache storage remain on CPU with unchanged preprocessing.
            with GPU_FORWARD_LOCK,torch.inference_mode():
                return original(batch.to(device=device,dtype=torch.float32)).float().cpu()
        engine.encode=gpu_encode
    else:engine.encode=original
    report={'device':str(next(model.parameters()).device),'precision':'float32',
        'batch_size':batch_size,'gpu_forward_concurrency':1 if device=='cuda' else None,
        'parameters':sum(p.numel() for p in model.parameters())}
    engine._inference_device=device;engine._device_report=report
    return report
