"""Basic tests for the Text2Image API."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_generate_request_schema():
    """Verify the request/response models import and validate."""
    from app.schemas import GenerationRequest, GenerationResponse

    req = GenerationRequest(prompt="a test prompt")
    assert req.prompt == "a test prompt"
    assert req.num_inference_steps == 30
