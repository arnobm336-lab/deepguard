"""FastAPI application: /api/health, /api/model-info, /api/predict."""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .config import ALLOWED_FORMATS, MODEL_NAME, MODEL_VERSION, settings
from .face_detection import FaceDetector, NoFaceError
from .inference import Predictor
from .metrics import load_metrics
from .preprocessing import ImageValidationError, validate_image
from .schemas import ImageResult, PredictResponse, Probabilities


def _analyze(state, image_id: int, filename: str, data: bytes, gradcam: bool) -> ImageResult:
    start = time.perf_counter()
    result = ImageResult(image_id=image_id, filename=filename, success=False)
    try:
        img = validate_image(data)
        face = state.detector.crop(img)
        result.face_detected = True
        probs, cam = state.predictor.predict(face, gradcam=gradcam)
        fake_p = probs["fake"] / 100.0
        # Tunable threshold (FAKE_THRESHOLD) instead of a hard-coded 50%, and
        # an UNCERTAIN band around it: images from generators/sources the
        # model never trained on often land near the boundary, and a forced
        # REAL/FAKE there is misleading.
        if abs(fake_p - settings.fake_threshold) < settings.uncertain_margin:
            label = "UNCERTAIN"
        elif fake_p >= settings.fake_threshold:
            label = "FAKE"
        else:
            label = "REAL"
        result.success = True
        result.prediction = label
        result.confidence = max(probs["fake"], probs["real"])
        result.probabilities = Probabilities(**probs)
        result.gradcam_png_base64 = cam
    except (ImageValidationError, NoFaceError) as exc:
        result.error = str(exc)
    except Exception:
        result.error = "Unexpected error while analyzing this image."  # never leak internals or image data
    result.processing_time_ms = int((time.perf_counter() - start) * 1000)
    return result


def create_app(checkpoint_path: Path | None = None, metrics_path: Path | None = None, detector=None) -> FastAPI:
    ckpt = checkpoint_path or settings.checkpoint_path
    metrics_file = metrics_path or settings.metrics_path

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = Predictor(ckpt)  # model is loaded once, at startup
        app.state.detector, app.state.detector_error = detector, None
        if detector is None:
            try:
                app.state.detector = FaceDetector(app.state.predictor.device)
            except Exception as exc:
                app.state.detector_error = f"Face detector unavailable: {exc}"
        yield

    app = FastAPI(title="DeepGuard API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"], allow_headers=["*"]
    )

    @app.get("/api/health")
    async def health(request: Request):
        p, d = request.app.state.predictor, request.app.state.detector
        return {
            "status": "ok",
            "model_loaded": p.ready,
            "detector_loaded": d is not None,
            "ready": p.ready and d is not None,
            "model_version": p.version,
            "device": str(p.device),
            "detail": p.error or request.app.state.detector_error,
        }

    @app.get("/api/model-info")
    async def model_info(request: Request):
        metrics = load_metrics(metrics_file)
        return {
            "model_name": MODEL_NAME,
            "model_version": request.app.state.predictor.version or MODEL_VERSION,
            "architecture": "EfficientNet-B0 (RGB) + FFT Frequency CNN -> feature fusion -> FC classifier",
            "input_size": settings.image_size,
            "supported_formats": list(ALLOWED_FORMATS),
            "max_upload_mb": settings.max_upload_mb,
            "trained": request.app.state.predictor.ready,
            "metrics_available": metrics is not None,
            "metrics": metrics,
        }

    @app.post("/api/predict", response_model=PredictResponse)
    async def predict(request: Request, files: list[UploadFile] = File(...), gradcam: bool = False):
        st = request.app.state
        if not st.predictor.ready:
            raise HTTPException(503, st.predictor.error or "Model not ready.")
        if st.detector is None:
            raise HTTPException(503, st.detector_error or "Face detector not ready.")
        if not 1 <= len(files) <= 2:
            raise HTTPException(400, "Upload one or two images.")
        results = []
        for i, f in enumerate(files, start=1):
            data = await f.read(settings.max_upload_bytes + 1)  # bounded read
            name = os.path.basename(f.filename or "image")[:100]  # never trust client filenames
            results.append(await run_in_threadpool(_analyze, st, i, name, data, gradcam))
        return PredictResponse(success=True, results=results)

    return app


app = create_app()
