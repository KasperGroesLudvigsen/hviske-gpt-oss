import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

# Import the FastAPI app
from src.app import app

client = TestClient(app)

# Simple mock pipeline returning a deterministic result
class MockPipeline:
    def __call__(self, payload):
        return {"text": "mocked transcription"}

@patch("src.models.get_transcribe_pipe", return_value=MockPipeline())
def test_transcribe_success(mock_pipe):
    dummy_audio = io.BytesIO(b"RIFF....WAVEfmt ")  # Minimal wav header bytes
    files = {"audio": ("test.wav", dummy_audio, "audio/wav")}
    response = client.post("/transcribe", files=files)
    assert response.status_code == 200
    assert response.json()["text"] == "mocked transcription"

@patch("src.models.get_transcribe_pipe", return_value=MockPipeline())
def test_transcribe_oversize(mock_pipe):
    # Simulate a large Content‑Length header (>500 MiB)
    headers = {"content-length": str(600 * 1024 * 1024)}
    dummy_audio = io.BytesIO(b"0" * 10)  # Content doesn't matter
    files = {"audio": ("big.wav", dummy_audio, "audio/wav")}
    response = client.post("/transcribe", files=files, headers=headers)
    assert response.status_code == 413
