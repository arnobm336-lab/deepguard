"""Loads the trained checkpoint once and runs predictions (optionally with Grad-CAM)."""
import base64
import io
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import build_model
from .preprocessing import face_to_tensor


class Predictor:
    def __init__(self, checkpoint_path: Path, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = None
        self.class_to_idx: dict[str, int] = {}
        self.version: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()  # Grad-CAM uses hooks, so serialize predictions
        self._load(Path(checkpoint_path))

    @property
    def ready(self) -> bool:
        return self.model is not None

    def _load(self, path: Path) -> None:
        if not path.is_file():
            self.error = f"No trained checkpoint found ({path.name}). Train the model first (see README)."
            return
        try:
            ckpt = torch.load(path, map_location=self.device)
            if ckpt.get("trained") is not True:
                raise ValueError("checkpoint is not marked as trained")
            mapping = ckpt["class_to_idx"]
            if set(mapping) != {"real", "fake"}:
                raise ValueError("checkpoint class mapping must contain 'real' and 'fake'")
            model = build_model(ckpt.get("config", {}), pretrained=False)
            model.load_state_dict(ckpt["state_dict"])
            self.model = model.to(self.device).eval()
            self.class_to_idx = {k: int(v) for k, v in mapping.items()}
            self.version = str(ckpt.get("version", "1.0"))
        except Exception as exc:
            self.model = None
            self.error = f"The checkpoint could not be loaded: {exc}"

    def predict(self, face: Image.Image, gradcam: bool = False) -> tuple[dict, str | None]:
        """Return ({'real': %, 'fake': %}, optional Grad-CAM overlay as base64 PNG)."""
        if not self.ready:
            raise RuntimeError(self.error or "model not loaded")
        x = face_to_tensor(face).to(self.device)
        with self._lock:
            if gradcam:
                logits, cam = self._forward_with_cam(x)
                with torch.inference_mode():
                    flip_logits = self.model(torch.flip(x, dims=[3]))
                # Test-time augmentation: average original + horizontally
                # flipped probabilities. Cheap, and reduces variance on
                # out-of-distribution uploads.
                probs = (
                    F.softmax(logits.detach().float(), dim=1)
                    + F.softmax(flip_logits.float(), dim=1)
                )[0].cpu() / 2
            else:
                with torch.inference_mode():
                    batch = torch.cat([x, torch.flip(x, dims=[3])], dim=0)
                    probs = F.softmax(self.model(batch).float(), dim=1).mean(dim=0).cpu()
                cam = None
        out = {name: round(float(probs[idx]) * 100, 2) for name, idx in self.class_to_idx.items()}
        return out, (self._overlay(face, cam) if cam is not None else None)

    def _forward_with_cam(self, x: torch.Tensor):
        """Grad-CAM on the last EfficientNet feature map for the predicted class (RGB branch only)."""
        store: dict = {}

        def hook(_module, _inp, out):
            out.retain_grad()
            store["act"] = out

        handle = self.model.rgb_branch.backbone.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                logits = self.model(x)
                logits[0, int(logits.argmax(1))].backward()
            act = store["act"]
            weights = act.grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            return logits, cam.detach().cpu().numpy()
        finally:
            handle.remove()

    @staticmethod
    def _overlay(face: Image.Image, cam: np.ndarray) -> str:
        base = np.array(face.convert("RGB"))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
        blended = (0.55 * base + 0.45 * heat).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
