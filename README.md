# Image Analysis Service

An internal FastAPI microservice for analyzing dating-app profile photos. It validates uploaded images, detects a single face using InsightFace, crops it, and extracts visible facial attributes via the Qwen2.5-VL-3B vision-language model.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Service](#running-the-service)
- [API Reference](#api-reference)
- [Facial Attributes](#facial-attributes)
- [Response Schema](#response-schema)
- [Design Decisions](#design-decisions)

---

## Overview

This service is part of a dating app backend and is **not** intended for public access. It is protected by a shared internal API key and exposes endpoints to:

1. Accept an image (upload or URL).
2. Validate format, size, and integrity.
3. Detect whether the image contains exactly one face.
4. Crop the detected face with padding.
5. Extract a structured set of high-confidence facial attributes using a multimodal LLM.

---

## Architecture

```
POST /analyze-image
POST /analyze-image-url
         │
         ▼
  ┌─────────────────┐
  │ Image Validation │  size ≤ 5 MB, JPEG / PNG / WEBP only
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  Face Detection  │  InsightFace buffalo_l (CPU)
  └────────┬────────┘
           │
     exactly 1 face?
     ┌─────┴──────┐
    No            Yes
     │             │
     ▼             ▼
  Return        ┌──────────┐
  warnings      │ Face Crop │  25 % padding, JPEG output
                └────┬─────┘
                     │
                     ▼
             ┌───────────────────┐
             │ Attribute Extractor│  Qwen2.5-VL-3B-Instruct
             └────────┬──────────┘
                      │
                      ▼
             AnalyzeImageResponse
```

---

## Project Structure

```
image-analysis-service/
├── app/
│   ├── main.py                    # FastAPI app entry point
│   ├── api/
│   │   ├── dependencies.py        # API key authentication
│   │   └── routes.py              # HTTP endpoints
│   ├── core/
│   │   ├── config.py              # Static constants (model names, limits, attributes)
│   │   ├── logging_config.py      # Logging setup
│   │   └── settings.py            # Runtime settings loaded from .env
│   ├── schemas/
│   │   ├── request.py             # Pydantic request models
│   │   └── response.py            # Pydantic response models
│   └── services/
│       ├── pipeline.py            # Main orchestration logic
│       ├── image_validation.py    # File size, MIME, PIL integrity checks
│       ├── image_loader.py        # Async image download from URL (httpx)
│       ├── face_detection.py      # InsightFace singleton wrapper
│       ├── face_crop.py           # Bounding-box crop with padding
│       ├── qwen_model.py          # Qwen2.5-VL model & processor loader
│       └── attribute_extractor.py # Prompt builder, JSON parser, conflict rules
├── .gitignore
└── README.md
```

---

## Requirements

### System

| Component | Requirement |
|-----------|-------------|
| Python | 3.10+ |
| CUDA GPU | Strongly recommended for Qwen2.5-VL inference |
| RAM | ≥ 16 GB (model weights + InsightFace) |
| Disk | ≥ 10 GB (Qwen model ~6 GB + InsightFace buffalo_l) |

### Python Dependencies

```
fastapi
uvicorn[standard]
pydantic
pydantic-settings
Pillow
opencv-python
numpy
insightface
onnxruntime          # or onnxruntime-gpu for GPU
httpx
torch
torchvision
transformers
accelerate
qwen-vl-utils
```

Install all at once:

```bash
pip install fastapi "uvicorn[standard]" pydantic pydantic-settings \
    Pillow opencv-python numpy insightface onnxruntime httpx \
    torch torchvision transformers accelerate qwen-vl-utils
```

> For GPU inference replace `onnxruntime` with `onnxruntime-gpu` and install the appropriate CUDA-enabled PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd image-analysis-service

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install fastapi "uvicorn[standard]" pydantic pydantic-settings \
    Pillow opencv-python numpy insightface onnxruntime httpx \
    torch torchvision transformers accelerate qwen-vl-utils

# 4. Configure environment (see next section)
cp .env.example .env
```

### First-Run Model Downloads

On first startup the service downloads two ML models automatically:

| Model | Source | Size |
|-------|--------|------|
| `buffalo_l` | InsightFace (auto-download) | ~300 MB |
| `Qwen/Qwen2.5-VL-3B-Instruct` | Hugging Face Hub | ~6 GB |

Ensure the machine has internet access on first run. Subsequent starts use the local cache.

---

## Configuration

Create a `.env` file in the project root:

```env
# Required — shared secret between this service and its callers
INTERNAL_API_KEY=your-secret-key-here

# Optional — Python log level (default: INFO)
LOG_LEVEL=INFO
```

Static limits and model settings live in `app/core/config.py` and do not require environment variables:

| Constant | Value |
|----------|-------|
| Max image size | 5 MB |
| Allowed formats | JPEG, PNG, WEBP |
| InsightFace model | `buffalo_l` (CPU, det size 640 × 640) |
| Face crop padding | 25 % |
| Qwen model | `Qwen/Qwen2.5-VL-3B-Instruct` |
| Attribute confidence threshold | 0.80 |
| LLM parse retries | 3 |
| Max new tokens | 160 |

---

## Running the Service

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

For development with auto-reload:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The interactive API docs are available at `http://localhost:8000/docs`.

---

## API Reference

### Authentication

All endpoints (except `/health`) require the header:

```
X-Internal-Api-Key: <INTERNAL_API_KEY>
```

Missing key → `401 Unauthorized`  
Wrong key → `403 Forbidden`

---

### `GET /health`

Health check. No authentication required.

**Response `200`**

```json
{
  "status": "ok",
  "service": "image-analysis-service",
  "version": "0.1.0"
}
```

---

### `POST /analyze-image`

Analyze an image uploaded as a file.

**Request**

- Content-Type: `multipart/form-data`
- Field: `file` — image file (JPEG / PNG / WEBP, max 5 MB)

**Response** — see [Response Schema](#response-schema)

**Error codes**

| Code | Reason |
|------|--------|
| `400` | Invalid image (size, format, corrupt) |
| `401` | Missing API key |
| `403` | Invalid API key |
| `500` | Face detection, crop, or model error |

---

### `POST /analyze-image-url`

Analyze an image downloaded from a URL.

**Request body**

```json
{
  "image_url": "https://example.com/photo.jpg",
  "filename": "photo.jpg"
}
```

`filename` is optional.

**Error codes**

| Code | Reason |
|------|--------|
| `400` | Invalid image or empty response body |
| `401` | Missing API key |
| `403` | Invalid API key |
| `502` | Download failed (HTTP error or non-200 response) |
| `504` | Download timed out |
| `500` | Face detection, crop, or model error |

---

## Facial Attributes

The service detects the following 21 boolean attributes:

| Attribute | Description |
|-----------|-------------|
| `glasses` | Regular (non-sun) glasses |
| `sunglasses` | Sunglasses |
| `beard` | Full beard |
| `mustache` | Mustache without beard |
| `stubble` | Short beard stubble |
| `smile` | Visible smile |
| `long_hair` | Hair below shoulder level |
| `short_hair` | Hair above shoulder level |
| `bangs` | Fringe / bangs |
| `curly_hair` | Curly or wavy hair |
| `straight_hair` | Straight hair |
| `hair_tied_back` | Ponytail, bun, braid, etc. |
| `hat` | Hat or cap |
| `hood` | Hood covering the head |
| `mask` | Face mask covering nose/mouth |
| `visible_piercing` | Ear, nose, lip, or eyebrow piercing |
| `earrings` | Earrings |
| `makeup_visible` | Noticeable makeup |
| `freckles` | Visible freckles |
| `bald` | Completely or mostly bald |

**Conflict resolution rules** applied automatically:

- `sunglasses` present → `glasses` removed
- `beard` present → `stubble` removed
- `bald` / `hat` / `hood` / `mask` remove conflicting hair or face attributes

Only attributes with confidence ≥ 0.80 are included in the response.

---

## Response Schema

```json
{
  "status": "completed",
  "face_detected": true,
  "multiple_faces": false,
  "face_count": 1,
  "ready_for_attribute_extraction": true,
  "received_file": {
    "filename": "photo.jpg",
    "content_type": "image/jpeg",
    "size_bytes": 204800
  },
  "image": {
    "format": "JPEG",
    "width": 800,
    "height": 600,
    "mode": "RGB"
  },
  "primary_face_bbox": {
    "x1": 100,
    "y1": 80,
    "x2": 300,
    "y2": 350
  },
  "crop": {
    "format": "JPEG",
    "width": 250,
    "height": 310
  },
  "attributes": [
    { "name": "glasses", "value": true, "confidence": 0.93 },
    { "name": "short_hair", "value": true, "confidence": 0.91 }
  ],
  "warnings": [],
  "error": null
}
```

When no face or multiple faces are detected, `face_detected` is `false`, `attributes` is `[]`, `primary_face_bbox` and `crop` are `null`, and `warnings` contains an explanation message.

---

## Design Decisions

- **Internal-only**: protected by a static shared API key; not meant to be exposed publicly.
- **Single-face policy**: group photos are accepted and validated, but attribute extraction is skipped — the response includes a warning instead of an error.
- **Soft-fail attribute extraction**: if the VLM fails to produce valid JSON after retries, the pipeline still returns `status: "completed"` with an empty attribute list and a warning, rather than a `500` error.
- **Lazy model loading**: InsightFace and Qwen are loaded on first use and cached in process memory for the lifetime of the process.
- **Conservative VLM prompting**: the model is instructed not to guess; attributes are `null` (excluded from output) when the model is not confident.
- **CPU face detection**: InsightFace runs on CPU; Qwen uses `device_map="auto"` and benefits from a GPU.
