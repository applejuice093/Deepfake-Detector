# 🕵️ DeepFake Detection Tool

An AI-powered web application that detects **deepfake images**, with video and audio analysis planned (their tabs are UI previews today).  
The system uses a **pretrained Hugging Face image classifier** exposed via a **FastAPI backend**, with a lightweight web-based frontend for real-time analysis.

---

## 🤗 Hugging Face Space (Live Demo)

A live, interactive demo of the **DeepFake Detection Tool** is hosted on **Hugging Face Spaces**, allowing users to test the model directly from the browser without local setup.

🔗 **Hugging Face Space:**  
[DeepFake Detection Tool – Live Demo](https://huggingface.co/spaces/Tophet12/deepfake-detector)

![Image detection tab showing an upload and its risk score](frontend/assets/images/image_sample.png)

## 🚀 Features

- 🔍 Image DeepFake Detection  
- 🎥 Video DeepFake Detection *(planned – UI only)*  
- 🎧 Audio DeepFake Detection *(planned – UI only)*  
- ⚡ FastAPI-based backend  
- 🌐 Web frontend (HTML, CSS, JavaScript)  
- ☁️ Cloud deployment (Hugging Face)  
- 🔒 Privacy-friendly: uploads are analysed in memory and never written to disk  

---

## 🧠 How It Works

1. User uploads an image (video and audio tabs are UI previews for now)
2. Frontend sends the file to the FastAPI `/analyze` endpoint
3. Backend validates it (type, size, dimensions), decodes it in memory and
   applies the EXIF orientation so phone photos are upright
4. The pretrained model runs in a worker thread and returns the probability
   that the image is fake
5. Result is returned as a 0–100 score with a Low / Medium / High risk band

---

## 🏗️ System Architecture
```mermaid
flowchart TD
    A["Frontend (HTML CSS JS)"] --> B["FastAPI Backend (validation)"]
    B --> C["DeepFake Detection Model (AI ML)"]
    C --> D["Result (Prediction and Confidence)"]

```
---

## 🛠️ Tech Stack

### Frontend
- HTML5
- CSS3
- JavaScript (Vanilla)
- Font Awesome

### Backend
- Python 3.10+
- FastAPI
- Uvicorn

### AI / ML
- PyTorch + Hugging Face Transformers
- Pretrained image classifier [`prithivMLmods/deepfake-detector-model-v1`](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1)
- NumPy / Pillow

### Deployment
- Hugging Face Spaces (live demo) or any Docker host via the included `Dockerfile`
- GitHub (Version Control)

---

## ⚙️ Installation & Local Setup

```bash
git clone https://github.com/applejuice093/Deepfake-Detector.git
cd Deepfake-Detector
make install        # pip install -r requirements.txt
make run            # uvicorn main:app --reload --port 8000
```

Open http://localhost:8000. The model weights are downloaded from Hugging Face
on the first analysis request.

### Docker

```bash
make docker-build
make docker-run
```

The container listens on `$PORT` (default `8000`), e.g.
`docker run -e PORT=7860 -p 7860:7860 deepfake-detector` for Hugging Face Spaces.

### Configuration

| Variable        | Default                                     | Purpose                        |
|-----------------|---------------------------------------------|--------------------------------|
| `MODEL_NAME`    | `prithivMLmods/deepfake-detector-model-v1`  | Hugging Face model to load     |
| `MAX_UPLOAD_MB` | `10`                                        | Maximum upload size in MB      |
| `MAX_IMAGE_MEGAPIXELS` | `40`                                 | Maximum decoded image size (guards against decompression bombs) |
| `CORS_ORIGINS`  | `*`                                         | Comma-separated origins allowed to call the API |

Invalid numeric values fall back to the default with a warning instead of
stopping the server.

---

## 🔌 API

| Method | Path          | Description                          |
|--------|---------------|--------------------------------------|
| GET    | `/api/health` | Health check: `status`, `model`, `model_loaded`, `limits` (`max_upload_mb`, `max_image_megapixels`), `supported_formats` |
| POST   | `/analyze`    | Multipart upload, form field `file`  |

`/analyze` returns `model` (the classifier used), `overall_score` (0–100,
rounded probability the image is fake),
`risk_level` (Low < 30 ≤ Medium < 60 ≤ High) and `indicators`.
Errors: `400` empty/corrupt image, `413` file or image dimensions too large,
`415` not an image (uploads sent as `application/octet-stream` are accepted
and checked by content instead), `422` the `file` form field is missing, `503` model could not be loaded or run (e.g. no network
for the first weights download). Uploads are processed in memory and never
stored. There is no authentication layer; restrict `CORS_ORIGINS` or put the
API behind a proxy if you expose it publicly.

```bash
curl -F "file=@photo.jpg" http://localhost:8000/analyze
```

Example response:

```json
{
  "media_type": "Image",
  "model": "prithivMLmods/deepfake-detector-model-v1",
  "overall_score": 13,
  "risk_level": "Low (Likely Real)",
  "indicators": [
    {
      "name": "AI Model Confidence",
      "score": 13,
      "description": "Probability of 'fake' from the pretrained Hugging Face model prithivMLmods/deepfake-detector-model-v1"
    }
  ],
  "explanation": "This result is probabilistic and based on a pretrained deepfake detection model. It is not definitive proof."
}
```

CORS preflights are answered for `GET` and `POST` only.

## 📁 Supported Formats

| Media Type | Formats              | Status                     |
| ---------- | -------------------- | -------------------------- |
| Image      | JPG, PNG, WEBP, GIF, BMP, TIFF | ✅ Supported (other formats are rejected with `400`) |
| Video      | MP4, MOV             | 🚧 UI only – not yet in API |
| Audio      | WAV, MP3             | 🚧 UI only – not yet in API |

## 🧪 Running Tests

```bash
make install-dev
make test
```

The tests stub out the model (and `transformers`), so they run quickly without
downloading weights. `make install-dev` still installs PyTorch from
`requirements.txt`; to skip it for a quick test-only setup:

```bash
make install-test   # pip install -r requirements-test.txt (no torch)
make test
```

## 🗂️ Project Structure

```text
main.py                  FastAPI app: validation, image decoding, model inference
frontend/                Static UI served at / (index.html, index.js, index.css, assets/)
tests/                   pytest suite (model and transformers are stubbed)
requirements.txt         Runtime deps (torch, transformers, FastAPI, Pillow)
requirements-test.txt    Lightweight test deps (no torch)
requirements-dev.txt     Runtime + test deps
Dockerfile, Makefile     Container build and common commands (`make help`)
```

## 🩺 Troubleshooting

- **First analysis is slow or returns `503`.** The model weights (a few hundred
  MB) are downloaded on the first request. Check network access to
  huggingface.co; `/api/health` shows `model_loaded: true` once it succeeded.
- **Where are the weights cached?** In the Hugging Face cache (`~/.cache/huggingface`
  by default, `/app/.cache/huggingface` in Docker). Set `HF_HOME` to move it.
- **`413` for a large photo.** Raise `MAX_UPLOAD_MB` and/or `MAX_IMAGE_MEGAPIXELS`.
- **`400` for an iPhone photo.** HEIC is not supported; export it as JPEG first.
- **The browser says an image has an "unknown type".** Some systems report no
  MIME type for TIFF or BMP files. The page then falls back to the file
  extension, so rename the file with a normal extension (`.tif`, `.bmp`, ...)
  if it has none.
- **Frontend shows "Could not reach the server".** Open the app from the same
  server that runs the API (`make run`, then http://localhost:8000), not by
  double-clicking `index.html`.

## 📝 Notes on accuracy

- Transparent images are flattened onto white (as browsers show them) and
  EXIF rotation is applied before scoring.
- 16-bit and floating-point grayscale images are rescaled to 8 bits rather
  than clipped, so they are not scored as an all-white picture.
- Animated GIF/WebP files are scored on their first frame only.
- The score is a single model's opinion, not proof; treat Medium results as
  "unknown".

---

⭐ If you find this project useful, consider starring the repository!
