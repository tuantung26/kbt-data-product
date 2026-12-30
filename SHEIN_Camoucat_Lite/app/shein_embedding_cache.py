"""Bounded inference-only feature reuse for immutable local image encoders."""
from collections import OrderedDict
from concurrent.futures import Future
import hashlib
import threading
import time

import torch


class EmbeddingCache:
    def __init__(self, encode, capacity=4096):
        if capacity < 1:
            raise ValueError('Cache capacity must be positive')
        self.original = encode
        self.capacity = capacity
        self.values = OrderedDict()
        self.pending = {}
        self.lock = threading.RLock()
        self.hits = self.misses = self.forward_calls = 0
        self.forward_seconds = 0.0

    def clear(self):
        with self.lock:
            if self.pending:
                raise RuntimeError('Cannot clear a cache while inference is in progress')
            self.values.clear()
            self.hits = self.misses = self.forward_calls = 0
            self.forward_seconds = 0.0

    def snapshot(self):
        with self.lock:
            return {'capacity': self.capacity, 'entries': len(self.values),
                    'hits': self.hits, 'misses': self.misses, 'forward_calls': self.forward_calls,
                    'forward_seconds': self.forward_seconds,
                    'feature_bytes': sum(v.numel() * v.element_size() for v in self.values.values())}

    def __call__(self, batch):
        # Training/no-grad teacher evaluation must never consume stale features.
        if not torch.is_inference_mode_enabled():
            return self.original(batch)
        keys = []
        for image in batch:
            pixels = image.detach().cpu().contiguous()
            identity = str((tuple(pixels.shape), str(pixels.dtype))).encode()
            keys.append(hashlib.sha256(identity + pixels.numpy().tobytes()).digest())
        ready = {}; waiting = {}; owned = []
        with self.lock:
            for key in dict.fromkeys(keys):
                if key in self.values:
                    ready[key] = self.values[key]
                    self.values.move_to_end(key)
                elif key in self.pending:
                    waiting[key] = self.pending[key]
                else:
                    future = Future()
                    self.pending[key] = future
                    waiting[key] = future
                    owned.append(key)
            self.misses += len(owned)
            self.hits += len(keys)-len(owned)
        # Independent cold requests run concurrently. A global forward lock would
        # erase the benefit of sharing the immutable encoder across profiles.
        if owned:
            try:
                positions = [keys.index(key) for key in owned]
                started = time.perf_counter()
                encoded = self.original(batch[positions])
                elapsed = time.perf_counter()-started
                calculated = {key: value.detach().clone() for key,value in zip(owned,encoded)}
                with self.lock:
                    self.forward_seconds += elapsed
                    self.forward_calls += 1
                    for key,value in calculated.items():
                        self.values[key] = value
                        self.values.move_to_end(key)
                        self.pending.pop(key).set_result(value)
            except BaseException as exc:
                with self.lock:
                    for key in owned:
                        future = self.pending.pop(key,None)
                        if future is not None: future.set_exception(exc)
                raise
        for key,future in waiting.items():
            ready[key] = future.result()
        with self.lock:
            while len(self.values) > self.capacity:
                self.values.popitem(last=False)
        return torch.stack([ready[key] for key in keys])


def install_embedding_cache(engine, capacity=4096, batch_size=16):
    if isinstance(engine.encode, EmbeddingCache):
        raise ValueError('Encoder already has a cache')
    engine.encode = EmbeddingCache(engine.encode, capacity)
    engine.inference_batch_size = batch_size
    return engine.encode
