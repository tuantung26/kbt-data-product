"""Bounded, exact image-to-feature reuse for immutable inference encoders.

Keys are original image bytes, shape and dtype. Cache misses use the unchanged
transform, FP32 encoder and feature normalization. Training bypasses the cache.
"""
from collections import OrderedDict
from concurrent.futures import Future
import hashlib
import threading

import numpy as np
from PIL import Image
import torch


def encode_views_uncached(engine, images):
    features = []
    batch_size = getattr(engine, 'inference_batch_size', 8)
    for start in range(0, len(images), batch_size):
        batch = torch.stack([engine.transform(image if isinstance(image, Image.Image) else Image.fromarray(image))
                             for image in images[start:start+batch_size]])
        features.append(torch.nn.functional.normalize(engine.encode(batch), dim=-1))
    return torch.cat(features)


class ViewFeatureCache:
    def __init__(self, engine, capacity=4096):
        if capacity < 1: raise ValueError('Cache capacity must be positive')
        self.engine = engine
        self.capacity = capacity
        self.values = OrderedDict()
        self.pending = {}
        self.lock = threading.RLock()
        self.hits = self.misses = self.forward_calls = 0

    @staticmethod
    def key(image):
        array = np.asarray(image)
        return hashlib.sha256(str((array.shape, array.dtype.str)).encode() + array.tobytes()).digest()

    def clear(self):
        with self.lock:
            if self.pending: raise RuntimeError('Cannot clear active view inference')
            self.values.clear(); self.hits = self.misses = self.forward_calls = 0

    def snapshot(self):
        with self.lock:
            return {'capacity':self.capacity,'entries':len(self.values),'hits':self.hits,
                    'misses':self.misses,'forward_calls':self.forward_calls,
                    'feature_bytes':sum(v.numel()*v.element_size() for v in self.values.values())}

    def __call__(self, images):
        if not torch.is_inference_mode_enabled(): return encode_views_uncached(self.engine, images)
        keys = [self.key(image) for image in images]
        ready = {}; waiting = {}; owned = []
        with self.lock:
            for key in dict.fromkeys(keys):
                if key in self.values:
                    ready[key] = self.values[key]; self.values.move_to_end(key)
                elif key in self.pending: waiting[key] = self.pending[key]
                else:
                    waiting[key] = self.pending[key] = Future(); owned.append(key)
            self.misses += len(owned); self.hits += len(keys)-len(owned)
        if owned:
            try:
                first = {key:keys.index(key) for key in owned}
                calculated = encode_views_uncached(self.engine, [images[first[key]] for key in owned])
                with self.lock:
                    self.forward_calls += 1
                    for key, value in zip(owned, calculated):
                        feature = value.detach().cpu().clone()
                        self.values[key] = feature; self.values.move_to_end(key)
                        self.pending.pop(key).set_result(feature)
            except BaseException as error:
                with self.lock:
                    for key in owned:
                        future = self.pending.pop(key,None)
                        if future is not None: future.set_exception(error)
                raise
        for key, future in waiting.items(): ready[key] = future.result()
        with self.lock:
            while len(self.values) > self.capacity: self.values.popitem(last=False)
        return torch.stack([ready[key] for key in keys])


def encode_views(engine, images):
    cache = getattr(engine, '_view_feature_cache', None)
    return cache(images) if cache is not None else encode_views_uncached(engine, images)


def install_view_cache(engine, capacity=4096):
    if getattr(engine, '_view_feature_cache', None) is not None: raise ValueError('View cache already installed')
    engine._view_feature_cache = ViewFeatureCache(engine,capacity)
    return engine._view_feature_cache
