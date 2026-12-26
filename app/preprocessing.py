"""Single source of truth for image validation and tensor preparation.

Both the training scripts and the API import from here, so the two can never drift apart.
"""
import io
import random

from PIL import Image, ImageOps
from torchvision import transforms

from .config import ALLOWED_FORMATS, IMAGENET_MEAN, IMAGENET_STD, settings

Image.MAX_IMAGE_PIXELS = 50_000_000  # guard against decompression bombs


class ImageValidationError(ValueError):
    """Raised when an uploaded file is not a safe, usable image."""


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert to RGB, compositing any transparency onto a white background."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return img.convert("RGB")


def validate_image(data: bytes, max_bytes: int | None = None, min_dim: int | None = None) -> Image.Image:
    """Validate raw bytes and return an RGB PIL image (in-memory copy, original untouched)."""
    max_bytes = max_bytes or settings.max_upload_bytes
    min_dim = min_dim or settings.min_dimension
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(f"The file is larger than {max_bytes // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()  # detects truncated / corrupted files
    except Exception as exc:  # any decoder failure means we do not trust the file
        raise ImageValidationError("The file is not a valid or readable image.") from exc
    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(f"Unsupported format '{fmt}'. Use JPG, PNG, WEBP, BMP or TIFF.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        img = ImageOps.exif_transpose(img)  # fix phone-camera rotation
    except Exception as exc:
        raise ImageValidationError("The image could not be decoded safely.") from exc
    if min(img.size) < min_dim:
        raise ImageValidationError(f"The image is too small (minimum {min_dim}x{min_dim} pixels).")
    return to_rgb(img)


_size = (settings.image_size, settings.image_size)
normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

# Validation / test / inference: preprocessing only, no randomness.
eval_transform = transforms.Compose([transforms.Resize(_size), transforms.ToTensor(), normalize])

class RandomJPEGCompression:
    """Re-encode as JPEG at a random quality.

    Real uploads are usually JPEG-compressed / resized / screenshotted, while
    dataset face crops are clean PNGs. Without this, the frequency branch can
    learn "clean spectrum = fake, compressed spectrum = real" (or vice versa)
    and fail on any image that did not come from the training dataset.
    """

    def __init__(self, p: float = 0.5, quality: tuple[int, int] = (35, 95)) -> None:
        self.p = p
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomDownscale:
    """Shrink then upscale back, simulating low-resolution / resized uploads."""

    def __init__(self, p: float = 0.3, min_size: int = 48) -> None:
        self.p = p
        self.min_size = min_size

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        small = random.randint(self.min_size, max(self.min_size, w - 1))
        return img.resize((small, small), Image.BILINEAR).resize((w, h), Image.BILINEAR)


# Training only: augmentation aimed at cross-generator / cross-source
# generalization, not just in-dataset accuracy. Compression, blur and
# downscaling destroy the exact spectral fingerprint of one generator, so the
# model is forced to learn features that survive real-world uploads.
train_transform = transforms.Compose([
    transforms.Resize(_size),
    RandomJPEGCompression(p=0.5),
    RandomDownscale(p=0.3),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.25),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    normalize,
])


def face_to_tensor(face: Image.Image):
    """PIL face crop -> normalized tensor of shape [1, 3, H, W]."""
    return eval_transform(face).unsqueeze(0)
