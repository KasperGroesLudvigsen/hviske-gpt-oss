import torch
from typing import Optional, Any

# Lazy imports for heavy libraries are done inside _load_model to avoid download at import time.

# Lazy singleton loader – model is only downloaded/initialized on first request.
_model: Optional[Any] = None
_processor: Optional[Any] = None
_pipe: Optional[Any] = None

def _load_model():
    """Download and initialize the model, processor, and pipeline.
    Lazy imports are performed here to avoid heavy downloads during import time.
    """
    # Local imports to keep module import lightweight for tests
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
    global _model, _processor, _pipe
    if _model is not None:
        return
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model_id = "syvai/hviske-v3-conversation"
    _model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    _model.to(device)
    _processor = AutoProcessor.from_pretrained(model_id)
    _pipe = pipeline(
        "automatic-speech-recognition",
        model=_model,
        tokenizer=_processor.tokenizer,
        feature_extractor=_processor.feature_extractor,
        max_new_tokens=128,
        chunk_length_s=30,
        batch_size=8,
        torch_dtype=torch_dtype,
        device=device,
    )

def get_transcribe_pipe():
    """Return the singleton ASR pipeline, loading the model on first call.

    The pipeline expects a dict with keys ``"audio"`` (bytes or file‑like) and ``"language"``.
    Danish is enforced by the caller passing ``"da"``.
    """
    if _pipe is None:
        _load_model()
    return _pipe
