"""Diffusers pipeline wrapper with in-memory caching."""

import base64
import hashlib
import io

import torch
from diffusers import StableDiffusionPipeline

from .config import settings


class ImageGenerator:
    """Wraps a Stable Diffusion pipeline and caches results by prompt params."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            settings.model_id, torch_dtype=dtype
        ).to(self.device)
        # simple bounded cache: prompt-params hash -> base64 png
        self._cache: dict[str, str] = {}

    @staticmethod
    def _cache_key(req) -> str:
        raw = (
            f"{req.prompt}|{req.negative_prompt}|{req.num_inference_steps}|"
            f"{req.width}|{req.height}|{req.seed}"
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def generate(self, req):
        """Return (base64_png, was_cached) for a generation request."""
        key = self._cache_key(req)
        if key in self._cache:
            return self._cache[key], True

        generator = torch.Generator(device=self.device)
        if req.seed is not None:
            generator.manual_seed(req.seed)

        result = self.pipeline(
            req.prompt,
            negative_prompt=req.negative_prompt,
            num_inference_steps=req.num_inference_steps,
            width=req.width,
            height=req.height,
            generator=generator,
        )
        image = result.images[0]

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()

        # keep cache bounded
        if len(self._cache) >= settings.cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = encoded
        return encoded, False


_generator: ImageGenerator | None = None


def get_generator() -> ImageGenerator:
    """Lazily create a single shared generator (loads model once)."""
    global _generator
    if _generator is None:
        _generator = ImageGenerator()
    return _generator
