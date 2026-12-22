"""Pydantic request/response models for the API."""

from pydantic import BaseModel, Field


class GenerationRequest(BaseModel):
    """Payload to generate an image from a text prompt."""

    prompt: str = Field(..., min_length=1, max_length=500,
                       description="The text prompt to generate an image from.")
    negative_prompt: str | None = Field(
        None, description="Optional prompt describing what to avoid.")
    num_inference_steps: int = Field(30, ge=1, le=100,
                                    description="Denoising steps (more = better, slower).")
    width: int = Field(512, ge=64, le=2048, description="Image width in pixels.")
    height: int = Field(512, ge=64, le=2048, description="Image height in pixels.")
    seed: int | None = Field(None, description="Random seed for reproducibility.")


class GenerationResponse(BaseModel):
    """Result of a generation request."""

    prompt: str
    image_base64: str = Field(..., description="Base64-encoded PNG image.")
    cached: bool = Field(False, description="True if served from cache.")
