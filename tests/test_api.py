"""API tests. The ML model is stubbed out, so these run without torch,
transformers or network access."""
import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "deepfake_score", lambda image_np: 75)
    return TestClient(main.app)


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    "score,expected",
    [(0, "Low"), (29, "Low"), (30, "Medium"), (59, "Medium"), (60, "High"), (100, "High")],
)
def test_classify_risk_bands(score, expected):
    assert main.classify_risk(score).startswith(expected)


def test_health(client, monkeypatch):
    monkeypatch.setattr(main, "_model", None)
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model"] == main.MODEL_NAME
    assert body["model_loaded"] is False


def test_health_reports_configured_limits(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 25 * 1024 * 1024)
    monkeypatch.setattr(main, "MAX_IMAGE_PIXELS", 12_000_000)
    limits = client.get("/api/health").json()["limits"]
    assert limits == {"max_upload_mb": 25, "max_image_megapixels": 12}


def test_health_reports_loaded_model(client, monkeypatch):
    monkeypatch.setattr(main, "_model", object())
    assert client.get("/api/health").json()["model_loaded"] is True


def test_analyze_image_returns_score(client):
    res = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["overall_score"] == 75
    assert body["risk_level"].startswith("High")


def test_uploads_are_never_written_to_disk(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert res.status_code == 200
    assert list(tmp_path.iterdir()) == []


def test_rejects_non_image(client):
    res = client.post("/analyze", files={"file": ("v.mp4", b"\x00\x01", "video/mp4")})
    assert res.status_code == 415


def test_rejects_corrupt_image(client):
    res = client.post("/analyze", files={"file": ("x.png", b"not an image", "image/png")})
    assert res.status_code == 400


def test_rejects_empty_file(client):
    res = client.post("/analyze", files={"file": ("x.png", b"", "image/png")})
    assert res.status_code == 400


def test_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    res = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert res.status_code == 413


def test_path_traversal_filename_is_ignored(client):
    res = client.post(
        "/analyze", files={"file": ("../../evil.png", _png_bytes(), "image/png")}
    )
    assert res.status_code == 200
    assert not os.path.exists(os.path.join("..", "evil.png"))


def test_rejects_images_with_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_IMAGE_PIXELS", 50)  # 8x8 = 64 px > 50
    res = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert res.status_code == 413
    assert "too large" in res.json()["detail"]


def test_model_failure_returns_503(monkeypatch):
    def broken(image_np):
        raise OSError("could not download weights")

    monkeypatch.setattr(main, "deepfake_score", broken)
    res = TestClient(main.app).post(
        "/analyze", files={"file": ("a.png", _png_bytes(), "image/png")}
    )
    assert res.status_code == 503
    assert "weights" not in res.json()["detail"]  # internals are not leaked


def test_exif_orientation_is_applied_before_inference(monkeypatch):
    seen = {}

    def capture(image_np):
        seen["shape"] = image_np.shape
        return 10

    monkeypatch.setattr(main, "deepfake_score", capture)

    # 8 wide x 4 tall, tagged "rotate 90 CW" (EXIF orientation 6) like a
    # portrait phone photo; upright it is 4 wide x 8 tall.
    img = Image.new("RGB", (8, 4), "blue")
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    res = TestClient(main.app).post(
        "/analyze", files={"file": ("p.jpg", buf.getvalue(), "image/jpeg")}
    )
    assert res.status_code == 200
    assert seen["shape"] == (8, 4, 3)  # (height, width, channels)


@pytest.mark.parametrize("fmt,mime", [("WEBP", "image/webp"), ("GIF", "image/gif"), ("BMP", "image/bmp")])
def test_accepts_common_formats(client, fmt, mime):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "green").save(buf, format=fmt)
    res = client.post("/analyze", files={"file": ("a", buf.getvalue(), mime)})
    assert res.status_code == 200


def test_rejects_formats_outside_the_allowlist(client):
    # A valid ICO file is decodable by Pillow but is not an allowed format,
    # even when the client claims it is a PNG.
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(buf, format="ICO")
    res = client.post("/analyze", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert res.status_code == 400
    assert "Supported formats" in res.json()["detail"]


def test_response_names_the_model_used(client, monkeypatch):
    monkeypatch.setattr(main, "MODEL_NAME", "org/some-model")
    body = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "image/png")}).json()
    assert body["model"] == "org/some-model"
    assert "org/some-model" in body["indicators"][0]["description"]


def test_frontend_is_served_independent_of_working_directory(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    res = client.get("/")
    assert res.status_code == 200
    assert "<html" in res.text.lower()


def test_accepts_image_sent_as_octet_stream(client):
    res = client.post(
        "/analyze", files={"file": ("a.bin", _png_bytes(), "application/octet-stream")}
    )
    assert res.status_code == 200


def test_octet_stream_non_image_is_rejected_by_the_decoder(client):
    res = client.post(
        "/analyze", files={"file": ("a.bin", b"%PDF-1.4 not an image", "application/octet-stream")}
    )
    assert res.status_code == 400


def test_content_type_check_ignores_case_and_parameters(client):
    res = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "IMAGE/PNG")})
    assert res.status_code == 200


@pytest.mark.parametrize("exc", [ValueError("bad tile"), SyntaxError("broken header")])
def test_decoder_value_and_syntax_errors_are_bad_requests(client, monkeypatch, exc):
    def boom(img):
        raise exc

    monkeypatch.setattr(main, "_to_rgb", boom)
    res = client.post("/analyze", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert res.status_code == 400


def test_health_lists_supported_formats(client):
    formats = client.get("/api/health").json()["supported_formats"]
    assert "JPEG" in formats and "PNG" in formats
    assert "EPS" not in formats


def test_accepts_tiff_images(client):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "purple").save(buf, format="TIFF")
    res = client.post("/analyze", files={"file": ("a.tiff", buf.getvalue(), "image/tiff")})
    assert res.status_code == 200
    assert res.json()["overall_score"] == 75


def test_missing_file_field_is_a_validation_error(client):
    res = client.post("/analyze")
    assert res.status_code == 422
    detail = res.json()["detail"]
    # The frontend turns this list of {msg} objects into readable text.
    assert isinstance(detail, list) and detail[0]["msg"]


def test_model_receives_upright_rgb_pixels(monkeypatch):
    seen = {}

    def capture(image_np):
        seen["pixel"] = image_np[0, 0].tolist()
        seen["dtype"] = str(image_np.dtype)
        return 20

    monkeypatch.setattr(main, "deepfake_score", capture)
    buf = io.BytesIO()
    Image.new("RGB", (6, 6), (10, 200, 30)).save(buf, format="PNG")
    res = TestClient(main.app).post("/analyze", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert res.status_code == 200
    assert seen == {"pixel": [10, 200, 30], "dtype": "uint8"}


def test_cmyk_jpeg_is_converted_to_rgb(monkeypatch):
    seen = {}

    def capture(image_np):
        seen["shape"] = image_np.shape
        return 20

    monkeypatch.setattr(main, "deepfake_score", capture)
    buf = io.BytesIO()
    Image.new("CMYK", (6, 6), (0, 255, 255, 0)).save(buf, format="JPEG")
    res = TestClient(main.app).post("/analyze", files={"file": ("c.jpg", buf.getvalue(), "image/jpeg")})
    assert res.status_code == 200
    assert seen["shape"] == (6, 6, 3)
