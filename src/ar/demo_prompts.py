"""Prepare and schedule short caption edits without blocking video generation."""

from dataclasses import dataclass
from functools import lru_cache

from .cli import encode_caption

PRESETS = (
    ("7", "Falling tree", "Two large trees at the sides of the road lean inward and fall across the road, their branches spreading across the pavement."),
    ("8", "Horse", "A horse stands calmly in the middle of the road, facing slightly right and occasionally swishing its tail."),
)
MAX_PROMPT_LENGTH = 1000
EFFECT_FRAMES = 5 * 24


@dataclass(frozen=True)
class Prompt:
    label: str
    text: str


def cached_encoder(encoder, baseline, device):
    import torch

    @lru_cache(maxsize=16)
    def encode(action):
        with torch.inference_mode(), torch.cuda.device(device):
            text = baseline + " " + action
            tokens, pooled = encode_caption(encoder, text)
            return tokens.cpu().contiguous(), pooled.cpu().reshape(768).contiguous()

    return encode


class PromptEffects:
    def __init__(self, encode, worker):
        self.encode = encode
        self.worker = worker
        self.job = None
        self.encoding = None
        self.clear()

    def clear(self):
        self.request = self.active = None
        self.remaining = 0

    def advance(self, request):
        """Return a text change for the next chunk and an optional failed request."""
        if request is not None:
            self.request = request
        failed = None
        change = None
        if self.job is not None and self.job.done():
            try:
                features = self.job.result()
            except Exception:
                if self.encoding is self.request:
                    failed = self.request
                    self.request = None
            else:
                if self.encoding is self.request:
                    self.active = self.request
                    self.request = None
                    self.remaining = EFFECT_FRAMES
                    change = features
            self.job = self.encoding = None
        if self.request is not None and self.job is None:
            self.encoding = self.request
            self.job = self.worker.submit(self.encode, self.encoding.text)
        if self.active is not None and self.remaining <= 0:
            self.active = None
            change = ()
        return change, failed

    def generated(self, frames):
        if self.active is not None:
            self.remaining -= frames
            return self.active
        return None
