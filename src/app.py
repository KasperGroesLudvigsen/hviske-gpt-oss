from fastapi import FastAPI, UploadFile, File, HTTPException, status, Request
from fastapi.responses import JSONResponse
import asyncio

from src import models

app = FastAPI(title="Hviske Transcription Service")

# Concurrency guard – limit to 10 simultaneous inferences
sema = asyncio.Semaphore(10)

@app.post("/transcribe")
async def transcribe(request: Request, audio: UploadFile = File(...)):
    # Validate MIME type
    if not audio.content_type.startswith("audio/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported media type",
        )

    # Optional size limit – 500 MiB. We inspect the raw ASGI scope headers to capture any client‑provided Content‑Length.
    size_header = None
    for k, v in request.scope.get("headers", []):
        if k.decode().lower() == "content-length":
            size_header = v.decode()
            break
    # Fallback to FastAPI's parsed headers or multipart part headers.
    if size_header is None:
        size_header = request.headers.get("content-length") or audio.headers.get("content-length")
    try:
        size = int(size_header) if size_header is not None else 0
    except ValueError:
        size = 0
    if size > 500 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File too large",
        )

    # Stream upload into a bounded in‑memory buffer (4 MiB chunks)
    chunks = []
    chunk_size = 4 * 1024 * 1024
    while True:
        data = await audio.read(chunk_size)
        if not data:
            break
        chunks.append(data)
    raw_bytes = b"".join(chunks)

    async with sema:
        try:
            pipe = models.get_transcribe_pipe()
            # Force Danish language
            result = pipe({"audio": raw_bytes, "language": "da"})
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    return JSONResponse(content={"text": result["text"]})
