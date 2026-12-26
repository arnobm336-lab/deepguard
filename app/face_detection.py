"""MTCNN face detection + cropping, shared by the dataset scripts and the API."""
import torch
from PIL import Image

from .config import settings


class NoFaceError(ValueError):
    """Raised when no face can be found in an image."""


class FaceDetector:
    def __init__(self, device: str | torch.device = "cpu") -> None:
        from facenet_pytorch import MTCNN  # imported lazily so other modules work without it

        self._mtcnn = MTCNN(
            image_size=settings.image_size,
            margin=20,
            min_face_size=40,
            keep_all=False,
            post_process=False,          # keep raw 0-255 pixels; normalization happens in preprocessing.py
            selection_method="largest",  # pick the largest face, as required
            device=device,
        )

    def crop(self, img: Image.Image) -> Image.Image:
        """Return the largest face as a 128x128 RGB crop, or raise NoFaceError."""
        with torch.no_grad():
            face = self._mtcnn(img)
        if face is None:
            raise NoFaceError("No face was detected in this image.")
        arr = face.permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
        return Image.fromarray(arr)
