from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from PIL import Image

from .glm_client import BoundingBox


@dataclass
class MattingEngine:
    model_name: str = "birefnet-general"
    _session: object = field(default=None, init=False, repr=False)

    def _load_session(self) -> None:
        try:
            from rembg import new_session
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"rembg import failed: {exc}") from exc
        # force CPU provider to avoid missing CUDA libs unless configured otherwise
        self._session = new_session(self.model_name, providers=["CPUExecutionProvider"])

    def _find_bbox_from_alpha(self, alpha: np.ndarray) -> BoundingBox:
        ys, xs = np.where(alpha > 0)
        if len(xs) == 0 or len(ys) == 0:
            h, w = alpha.shape
            return {"x1": 0, "y1": 0, "x2": w, "y2": h, "label": "product"}
        return {
            "x1": int(xs.min()),
            "y1": int(ys.min()),
            "x2": int(xs.max()),
            "y2": int(ys.max()),
            "label": "product",
        }

    def remove_background(self, image: Image.Image) -> Tuple[Image.Image, BoundingBox]:
        """
        Remove background and return RGBA image plus tight bbox of the foreground.
        """
        if self._session is None:
            self._load_session()
        from rembg import remove

        rgba = remove(image.convert("RGB"), session=self._session)
        if not isinstance(rgba, Image.Image):
            rgba = Image.open(rgba).convert("RGBA")
        else:
            rgba = rgba.convert("RGBA")

        alpha = np.array(rgba.split()[-1])
        bbox = self._find_bbox_from_alpha(alpha)
        return rgba, bbox
