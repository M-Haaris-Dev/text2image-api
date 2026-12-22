"""FastAPI application for the Text2Image API."""

from fastapi import FastAPI

from .generator import get_generator
from .schemas import GenerationRequest, GenerationResponse

app = FastAPI(
    title="Text2Image API",
    version="0.1.0",
    description="Text-to-image inference API built on Hugging Face Diffusers.",
)


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/generate", response_model=GenerationResponse)
def generate(req: GenerationRequest) -> GenerationResponse:
    """Generate an image from a text prompt."""
    encoded, cached = get_generator().generate(req)
    return GenerationResponse(
        prompt=req.prompt, image_base64=encoded, cached=cached
    )
