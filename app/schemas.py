from pydantic import BaseModel


class Probabilities(BaseModel):
    real: float
    fake: float


class ImageResult(BaseModel):
    image_id: int
    filename: str
    success: bool
    prediction: str | None = None
    confidence: float | None = None
    probabilities: Probabilities | None = None
    face_detected: bool = False
    processing_time_ms: int = 0
    error: str | None = None
    gradcam_png_base64: str | None = None


class PredictResponse(BaseModel):
    success: bool
    results: list[ImageResult]
