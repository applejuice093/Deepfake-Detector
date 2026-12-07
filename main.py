from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import io
import logging
import os
import threading
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("deepfake_detector")


def _env_int(name, default):
    """Read a positive integer from the environment, falling back to
    `default` (with a warning) instead of crashing at import time on typos
    like MAX_UPLOAD_MB=10mb."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning("Ignoring invalid %s=%r; using default %s", name, raw, default)
        return default
    return value


def _cors_origins():
    """Comma-separated CORS_ORIGINS, e.g. "https://a.com,https://b.com".
    Defaults to "*" (any origin), matching the previous behaviour."""
    raw = os.getenv("CORS_ORIGINS", "*")
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["*"]


# -------------------------
# App setup
# -------------------------

app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    # The API only exposes GET /api/health and POST /analyze; there is no
    # reason to let other origins issue PUT/DELETE/PATCH preflights.
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = _env_int("MAX_UPLOAD_MB", 10) * 1024 * 1024
# Highly compressible images can be tiny on the wire but expand to gigabytes
# once decoded ("decompression bombs"). 40 MP comfortably covers phone photos.
MAX_IMAGE_PIXELS = _env_int("MAX_IMAGE_MEGAPIXELS", 40) * 1_000_000
# Pillow has its own decompression-bomb limit (~89 MP, hard error at 2x).
# Align it with ours so raising MAX_IMAGE_MEGAPIXELS above ~178 actually
# takes effect instead of failing inside Image.open with a misleading 413.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# Only decode common photo formats. Pillow otherwise auto-detects dozens of
# formats from the file header (ignoring the client-supplied Content-Type),
# including EPS, which shells out to Ghostscript, and rarely-used parsers
# that widen the attack surface. MPO is how many cameras save JPEGs.
# Image.init() registers every plugin up front; Image.open(formats=...)
# raises KeyError for plugins (like MPO) that are not loaded yet.
Image.init()
ALLOWED_IMAGE_FORMATS = tuple(
    f for f in ("JPEG", "MPO", "PNG", "WEBP", "GIF", "BMP", "TIFF") if f in Image.OPEN
)

# Content types that say nothing about the file; the bytes are sniffed instead.
GENERIC_CONTENT_TYPES = ("", "application/octet-stream")

# -------------------------
# HuggingFace model (loaded lazily on first request)
# -------------------------

MODEL_NAME = os.getenv("MODEL_NAME", "prithivMLmods/deepfake-detector-model-v1")

_processor = None
_model = None
_fake_label_index = None
_model_lock = threading.Lock()


def _find_fake_label(id2label):
    """Return the class index whose label is "fake" (case-insensitive).

    Raises a descriptive RuntimeError when MODEL_NAME points at a model
    without such a label, instead of a bare StopIteration that is hard
    to diagnose from the logs."""
    for idx, label in id2label.items():
        if str(label).strip().lower() == "fake":
            return int(idx)
    raise RuntimeError(
        f"Model {MODEL_NAME!r} has no 'fake' label (labels: {sorted(map(str, id2label.values()))}); "
        "set MODEL_NAME to a binary Fake/Real image classifier"
    )


def _load_model():
    """Load the model once. Deferred so the app starts fast and tests can
    run without downloading weights."""
    global _processor, _model, _fake_label_index
    if _model is not None:
        return _processor, _model, _fake_label_index
    # Inference runs in a thread pool, so concurrent first requests could
    # otherwise each download/load the weights. Double-checked locking makes
    # the load happen exactly once.
    with _model_lock:
        if _model is None:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
            model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
            model.eval()
            # The model's labels are {0: "Fake", 1: "Real"}; look the index up
            # from the config instead of hardcoding it so the score is P(fake).
            fake_idx = _find_fake_label(model.config.id2label)
            # Publish the model last so other threads never see a half-set state.
            _processor, _fake_label_index = processor, fake_idx
            _model = model
    return _processor, _model, _fake_label_index

# -------------------------
# Inference
# -------------------------

def _to_percent(probability):
    """Convert a 0-1 probability to an integer percentage.

    Rounds to the nearest integer (int() would truncate, so a 0.5999
    probability showed as 59 and fell into the Medium band instead of
    High) and clamps to 0-100 to absorb float noise."""
    return max(0, min(100, int(round(float(probability) * 100))))


def deepfake_score(image_np):
    """Return the probability (0-100) that the image is a deepfake."""
    import torch

    processor, model, fake_idx = _load_model()
    inputs = processor(images=image_np, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
    return _to_percent(probs[0][fake_idx].item())

def classify_risk(score):
    """Map a 0-100 deepfake probability to a human-readable risk band."""
    if score < 30:
        return "Low (Likely Real)"
    if score < 60:
        return "Medium (Inconclusive)"
    return "High (Possible Deepfake)"

def _high_bit_depth_to_l(img):
    """Scale an "I;16*", "I" or "F" image down to 8-bit grayscale ("L")."""
    arr = np.asarray(img, dtype=np.float64)
    if img.mode == "F" and arr.size and arr.max() <= 1.0:
        arr = arr * 255.0  # float images are usually normalised to 0-1
    elif img.mode != "F":
        arr = arr / 257.0  # 0-65535 -> 0-255 (16-bit data, also when opened as "I")
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")


def _to_rgb(img):
    """Convert any Pillow image to RGB for the model.

    A plain .convert("RGB") drops the alpha channel, which turns the
    transparent areas of PNG/WebP/GIF images black and gives the model a
    picture the user never saw. Composite transparent images onto white
    first, the way browsers display them."""
    if img.mode.startswith("I") or img.mode == "F":
        # 16-bit / 32-bit grayscale (e.g. 16-bit PNGs). Pillow's convert()
        # clips these to 0-255, so most pixels turn pure white; rescale to
        # 8 bits instead so the model sees the real picture.
        img = _high_bit_depth_to_l(img)
    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
    if img.mode in ("RGBA", "LA", "PA"):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


# -------------------------
# API
# -------------------------

@app.get("/api/health")
def health():
    """Liveness check. `model_loaded` is false until the first analysis
    downloads the weights, which helps explain a slow first request.
    `limits` reports the configured upload limits and `supported_formats`
    the image formats the decoder accepts."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "model_loaded": _model is not None,
        # Published so the frontend can validate uploads against the real
        # server limits instead of a hardcoded copy of the defaults.
        "limits": {
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_image_megapixels": MAX_IMAGE_PIXELS // 1_000_000,
        },
        # Pillow format names /analyze will decode (depends on the installed
        # Pillow build, e.g. WEBP needs libwebp).
        "supported_formats": list(ALLOWED_IMAGE_FORMATS),
    }

@app.post("/analyze")
async def analyze_file(file: UploadFile = File(...)):
    # Scripts and API clients often send files as application/octet-stream
    # (curl does for unknown extensions, many HTTP libraries by default).
    # Let those through: the decoder below only accepts allowlisted image
    # formats, so a non-image is still rejected with 400.
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if not (content_type.startswith("image/") or content_type in GENERIC_CONTENT_TYPES):
        raise HTTPException(status_code=415, detail="Only image files are supported")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        )
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    # Decode straight from memory: user images never touch the disk, so there
    # is nothing to clean up and no filename/path handling to get wrong.
    try:
        with Image.open(io.BytesIO(data), formats=ALLOWED_IMAGE_FORMATS) as img:
            # Image.open only parses the header, so the size check is cheap
            # and happens before any pixel data is decoded.
            width, height = img.size
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image dimensions too large ({width}x{height}); "
                    f"max {MAX_IMAGE_PIXELS // 1_000_000} megapixels",
                )
            # Phone cameras store rotation in EXIF instead of rotating pixels;
            # apply it so the model sees the photo upright, as the user does.
            upright = ImageOps.exif_transpose(img)
            img_np = np.array(_to_rgb(upright))
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image dimensions too large")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        # Pillow reports malformed files with OSError mostly, but some
        # decoders raise ValueError (bad tile/EXIF data) or SyntaxError
        # (broken headers); those are bad input too, not server errors.
        raise HTTPException(
            status_code=400,
            detail="File is not a valid image. Supported formats: JPEG, PNG, WebP, GIF, BMP, TIFF",
        )

    # Model inference is CPU-bound and synchronous; run it in the thread pool so
    # it does not block the event loop (health checks, other uploads) meanwhile.
    try:
        score = await run_in_threadpool(deepfake_score, img_np)
    except Exception:
        # Typically the weights could not be downloaded/loaded (no network,
        # bad MODEL_NAME) or the model failed on this input. Log the details
        # server-side and give the client a clear, non-leaky message.
        logger.exception("Deepfake inference failed (model=%s)", MODEL_NAME)
        raise HTTPException(
            status_code=503,
            detail="The detection model is unavailable right now. Please try again later.",
        )

    risk_level = classify_risk(score)

    return {
        "media_type": "Image",
        "model": MODEL_NAME,
        "overall_score": score,
        "risk_level": risk_level,
        "indicators": [
            {
                "name": "AI Model Confidence",
                "score": score,
                "description": f"Probability of 'fake' from the pretrained Hugging Face model {MODEL_NAME}"
            }
        ],
        "explanation": (
            "This result is probabilistic and based on a pretrained "
            "deepfake detection model. It is not definitive proof."
        )
    }

# -------------------------
# Serve your WEBSITE UI
# -------------------------

# Resolve relative to this file, not the working directory, so
# `uvicorn main:app` also works when started from another folder
# (e.g. `uvicorn --app-dir Deepfake-Detector main:app`).
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
