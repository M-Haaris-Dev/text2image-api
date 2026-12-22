"""Configuration settings for the Text2Image API."""


class Settings:
    """Central place to tweak model + serving behaviour."""

    # Hugging Face model id (any diffusers-compatible text-to-image model)
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    # Number of cached results to keep in memory
    cache_size: int = 64
    # Default generation parameters
    default_steps: int = 30
    default_width: int = 512
    default_height: int = 512


settings = Settings()
