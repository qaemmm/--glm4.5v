from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from .glm_client import BoundingBox


@dataclass
class SAMEngine:
    model_type: str = "mobile_sam"
    checkpoint_path: str = "models/mobile_sam.pt"
    device: str = "cuda"
    _predictor: Optional[object] = field(default=None, init=False, repr=False)

    def _load_predictor(self) -> None:
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"SAM import failed: {exc}") from exc

        ckpt = Path(self.checkpoint_path)
        if not ckpt.exists():
            raise RuntimeError(f"SAM checkpoint missing: {ckpt}")

        model = sam_model_registry[self.model_type](checkpoint=str(ckpt))
        model.to(device=self.device)
        self._predictor = SamPredictor(model)

    def segment_boxes(self, image: np.ndarray, boxes: List[BoundingBox]) -> np.ndarray:
        """
        Generate merged binary mask from bounding boxes.

        Returns a (H, W) array with values {0, 255}.
        """
        if not boxes:
            return np.zeros(image.shape[:2], dtype=np.uint8)

        try:
            if self._predictor is None:
                self._load_predictor()
            predictor = self._predictor
            predictor.set_image(image)

            masks = []
            for box in boxes:
                xyxy = np.array([box["x1"], box["y1"], box["x2"], box["y2"]], dtype=np.float32)
                mask, _, _ = predictor.predict(box=xyxy, multimask_output=False)
                masks.append(mask[0].astype(np.uint8))

            merged = np.clip(np.sum(masks, axis=0), 0, 1).astype(np.uint8) * 255
            return merged
        except Exception:
            # fallback: simple rectangular mask merge
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for box in boxes:
                x1, y1, x2, y2 = map(int, (box["x1"], box["y1"], box["x2"], box["y2"]))
                mask[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = 255
            return mask
