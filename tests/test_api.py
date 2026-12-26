import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.face_detection import NoFaceError
from app.main import create_app
from app.model import DeepFakeDetector


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (160, 160), (90, 90, 90)).save(buf, format="PNG")
    return buf.getvalue()


class StubDetector:
    """Stands in for MTCNN so API tests do not depend on face detection."""
    def crop(self, img):
        return img.resize((128, 128))


class NoFaceDetector:
    def crop(self, img):
        raise NoFaceError("No face was detected in this image.")


def _two(data=None):
    d = data or _png()
    return [("files", ("a.png", d, "image/png")), ("files", ("b.png", d, "image/png"))]


@pytest.fixture()
def checkpoint(tmp_path):
    """A tiny UNTRAINED checkpoint, used only to test the API plumbing (never for real predictions)."""
    path = tmp_path / "ckpt.pth"
    torch.save({"trained": True, "state_dict": DeepFakeDetector(pretrained=False).state_dict(),
                "config": {"embed_dim": 128}, "class_to_idx": {"fake": 0, "real": 1}}, path)
    return path


def test_missing_checkpoint_is_reported_not_ready(tmp_path):
    with TestClient(create_app(tmp_path / "missing.pth", tmp_path / "m.json", detector=StubDetector())) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        info = c.get("/api/model-info").json()
        assert info["metrics_available"] is False and info["trained"] is False
        assert c.post("/api/predict", files=_two()).status_code == 503


def test_predict_accepts_one_or_two_files_but_not_three(checkpoint, tmp_path):
    with TestClient(create_app(checkpoint, tmp_path / "m.json", detector=StubDetector())) as c:
        assert len(c.post("/api/predict", files=_two()[:1]).json()["results"]) == 1
        assert len(c.post("/api/predict", files=_two()).json()["results"]) == 2
        assert c.post("/api/predict", files=_two() + _two()[:1]).status_code == 400


def test_predict_returns_per_image_results(checkpoint, tmp_path):
    with TestClient(create_app(checkpoint, tmp_path / "m.json", detector=StubDetector())) as c:
        body = c.post("/api/predict", files=_two()).json()
        assert body["success"] and len(body["results"]) == 2
        r = body["results"][0]
        assert r["prediction"] in ("REAL", "FAKE", "UNCERTAIN") and abs(sum(r["probabilities"].values()) - 100) < 0.1


def test_invalid_file_gives_per_image_error(checkpoint, tmp_path):
    with TestClient(create_app(checkpoint, tmp_path / "m.json", detector=StubDetector())) as c:
        files = [("files", ("a.png", _png(), "image/png")), ("files", ("evil.png", b"junk", "image/png"))]
        res = c.post("/api/predict", files=files).json()["results"]
        assert res[0]["success"] and not res[1]["success"] and res[1]["prediction"] is None


def test_no_face_gives_error_not_prediction(checkpoint, tmp_path):
    with TestClient(create_app(checkpoint, tmp_path / "m.json", detector=NoFaceDetector())) as c:
        res = c.post("/api/predict", files=_two()).json()["results"]
        assert all(not r["success"] and r["face_detected"] is False and r["prediction"] is None for r in res)
