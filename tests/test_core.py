import io

import pytest
import torch
from PIL import Image

from app.frequency import frequency_map
from app.model import DeepFakeDetector
from app.preprocessing import ImageValidationError, face_to_tensor, validate_image


def _png(size=(128, 128), mode="RGB", color=(120, 80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_validation_accepts_png_and_returns_rgb():
    assert validate_image(_png()).mode == "RGB"


def test_validation_composites_transparency():
    img = validate_image(_png(mode="RGBA", color=(0, 0, 0, 0)))
    assert img.mode == "RGB" and img.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("data", [b"", b"not an image", _png()[:40]])
def test_validation_rejects_bad_files(data):
    with pytest.raises(ImageValidationError):
        validate_image(data)


def test_validation_rejects_small_and_oversized():
    with pytest.raises(ImageValidationError):
        validate_image(_png(size=(32, 32)))
    with pytest.raises(ImageValidationError):
        validate_image(_png(), max_bytes=10)


def test_preprocessing_shape():
    assert face_to_tensor(Image.new("RGB", (200, 150))).shape == (1, 3, 128, 128)


def test_frequency_map_is_centered_and_standardized():
    x = torch.zeros(1, 3, 128, 128)  # a flat image: all energy sits in the DC component
    f = frequency_map(x)
    assert f.shape == (1, 1, 128, 128)
    assert f.flatten().argmax().item() == 64 * 128 + 64  # DC moved to the center by fftshift
    rnd = frequency_map(torch.randn(2, 3, 128, 128))
    assert torch.allclose(rnd.mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-4)


def test_model_output_shape():
    model = DeepFakeDetector(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 128, 128)).shape == (2, 2)
