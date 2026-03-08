# Hviske GPT Transcription Service

## Project Overview

This repository contains a **FastAPI**-based transcription service that exposes a speech‑to‑text model (the `syvai/hviske-v3-conversation` model from Hugging Face) through a simple HTTP API.  The service is designed to run on a system with an NVIDIA GPU (CUDA 13.0) and is optimised for Danish speech transcription, but it works with any audio format supported by the model.

## Features

- **/transcribe** endpoint – POST an audio file and receive the transcribed text.
- **GPU‑accelerated inference** – leverages the GPU to keep latency low even for long files (up to 500 MiB, ~30 min audio).
- **Docker‑Compose deployment** – containerised with GPU support for easy reproducibility.
- **Concurrency** – can handle up to 10 simultaneous requests with proper queuing and VRAM management.

## Quick Start

### Prerequisites

- Python 3.9 or newer
- Docker & Docker‑Compose
- NVIDIA GPU with CUDA 13.0 (the service expects at least 128 GB of unified VRAM as used in the original environment).

### Running the service locally

```bash
# Clone the repository (if you haven't already)
git clone https://github.com/your-org/hviske-gpt-oss.git
cd hviske-gpt-oss

# Build and start the containers (GPU support required)
docker-compose up --build
```

The API will be available at `http://localhost:8000`.

## API Reference

### POST /transcribe

Upload an audio file and receive a JSON response with the transcription.

| Parameter | Type   | Description                                 |
|-----------|--------|---------------------------------------------|
| `file`    | file   | Audio file (mp3, wav, flac, aac, etc.) – max 500 MiB |

**Response**
```json
{
  "text": "<transcribed text>"
}
```

### Optional: GET /detect_language

If the underlying model supports language detection, you can query it with a similar payload.

## Example Usage

### Using `curl`

```bash
curl -X POST "http://localhost:8000/transcribe" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@/path/to/audio.wav"
```

The command returns a JSON payload with the transcribed text.

### Using Python (requests)

```python
import requests

url = "http://localhost:8000/transcribe"
file_path = "./audio.wav"  # replace with your audio file path

with open(file_path, "rb") as f:
    files = {"file": (file_path, f, "audio/wav")}
    response = requests.post(url, files=files)

if response.ok:
    print("Transcription:")
    print(response.json()["text"])
else:
    print("Error:", response.status_code, response.text)
```

### Using Python (httpx – async)

```python
import asyncio
import httpx

async def transcribe(filepath: str):
    url = "http://localhost:8000/transcribe"
    async with httpx.AsyncClient() as client:
        with open(filepath, "rb") as f:
            files = {"file": (filepath, f, "audio/wav")}
            resp = await client.post(url, files=files)
        resp.raise_for_status()
        print(resp.json()["text"])

asyncio.run(transcribe("./audio.wav"))
```

## Development

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Run the FastAPI server directly (useful for debugging):

```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

Run the test suite:

```bash
pytest tests/
```

## Docker Compose

The `docker-compose.yml` file builds the service with GPU support.  Ensure you have the NVIDIA Container Toolkit installed:

```bash
# Verify GPU access inside Docker
docker run --gpus all nvidia/cuda:13.0-base nvidia-smi
```

Then start the stack:

```bash
docker-compose up --build
```

## License

This project is licensed under the MIT License – see the `LICENSE` file for details.
