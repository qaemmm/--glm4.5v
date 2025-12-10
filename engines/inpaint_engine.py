from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image


@dataclass
class InpaintEngine:
    device: str = "cuda"
    dilate_kernel_size: int = 5
    dilate_iterations: int = 3
    _model: Optional[object] = field(default=None, init=False, repr=False)

    def _load_model(self) -> None:
        try:
            from simple_lama_inpainting import SimpleLama
            import torch
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"LaMa import failed: {exc}") from exc
        device = self.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self._model = SimpleLama(device=device)

    def _dilate(self, mask: np.ndarray, pixels: int) -> np.ndarray:
        try:
            import cv2
        except Exception:
            # fallback: no dilation
            return mask
        kernel = np.ones((pixels, pixels), np.uint8)
        return cv2.dilate(mask, kernel, iterations=self.dilate_iterations)

    def inpaint(self, image: Image.Image, mask: np.ndarray, dilate_pixels: int = 5) -> Image.Image:
        """
        Inpaint masked regions in the image.

        Returns a PIL.Image after inpainting.
        """
        if mask.max() == 0:
            return image

        dilated = self._dilate(mask, dilate_pixels)
        if self._model is None:
            self._load_model()
        model = self._model
        result = model(image, dilated)
        return result
