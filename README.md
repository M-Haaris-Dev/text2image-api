# Text2Image API

A production-ready **text-to-image inference API** built on [Hugging Face Diffusers](https://github.com/huggingface/diffusers). It wraps a Stable Diffusion pipeline behind a clean FastAPI service with caching and async support — ready to containerize and deploy.

## Features

- 🚀 FastAPI service with async text-to-image generation
- 🧠 Wraps a diffusers Stable Diffusion pipeline (configurable model)
- ⚡ In-memory result caching (same prompt → cached image)
- 🎛️ Configurable steps, size, seed, negative prompt
- 🐳 Dockerized + CI-ready

## Architecture

```
text2image-api/
├── app/
│   ├── main.py        # FastAPI app + endpoints
│   ├── generator.py   # diffusers pipeline wrapper (cache)
│   ├── schemas.py     # Pydantic request/response models
│   └── config.py      # settings
├── tests/
├── Dockerfile
└── .github/workflows/ci.yml
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/generate` | Generate an image from a prompt |
| `GET`  | `/health` | Health check |

## Quickstart

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a serene mountain landscape at sunrise"}'
```

## Docker

```bash
docker build -t text2image-api .
docker run -p 8000:8000 text2image-api
```

## Roadmap

- [ ] LoRA fine-tuning endpoint
- [ ] Image-to-image support
- [ ] Batch generation
- [ ] Metrics + monitoring
