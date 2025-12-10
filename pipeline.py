import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from config import Config
from engines.composer import Composer
from engines.dedup_engine import DedupEngine
from engines.glm_client import GLMClient
from engines.inpaint_engine import InpaintEngine
from engines.matting_engine import MattingEngine
from engines.sam_engine import SAMEngine
from logger import setup_logging


ProcessResult = dict
BatchResult = dict


@dataclass
class ProcessingPipeline:
    config: Config

    def __post_init__(self) -> None:
        log_cfg = self.config.logging
        setup_logging(level=log_cfg.get("level", "INFO"), file_path=log_cfg.get("file"))
        glm_cfg = self.config.glm
        sam_cfg = self.config.sam
        inpaint_cfg = self.config.inpaint
        matting_cfg = self.config.matting
        output_cfg = self.config.output
        dedup_cfg = self.config.dedup

        self.glm = GLMClient(
            api_key=glm_cfg.get("api_key", ""),
            api_url=glm_cfg.get("api_url", ""),
            model=glm_cfg.get("model", "glm-4v-flash"),
            timeout=int(glm_cfg.get("timeout", 30)),
            max_retries=int(glm_cfg.get("max_retries", 2)),
        )
        self.sam = SAMEngine(
            model_type=sam_cfg.get("model_type", "mobile_sam"),
            checkpoint_path=sam_cfg.get("checkpoint", "models/mobile_sam.pt"),
            device=sam_cfg.get("device", "cuda"),
        )
        self.inpainter = InpaintEngine(
            device=inpaint_cfg.get("device", "cuda"),
            dilate_kernel_size=int(inpaint_cfg.get("dilate_pixels", 5)),
            dilate_iterations=int(inpaint_cfg.get("dilate_iterations", 1)),
        )
        self.matting = MattingEngine(model_name=matting_cfg.get("model", "birefnet-general"))
        self.composer = Composer(
            output_size=int(output_cfg.get("size", 1600)),
            fill_ratio=float(output_cfg.get("fill_ratio", 0.82)),
            bg_color=tuple(output_cfg.get("bg_color", [255, 255, 255])),
        )
        self.dedup = DedupEngine(threshold=int(dedup_cfg.get("threshold", 5)))
        self.output_folder = Path(output_cfg.get("folder", "output"))
        self.output_folder.mkdir(parents=True, exist_ok=True)

    def process_image(self, image_path: str, mode: str = "power") -> ProcessResult:
        """
        Process a single image.

        Currently implements GLM 检测调试路径：mode="detect" 时仅返回检测到的框。
        """
        start = time.time()
        path = Path(image_path)
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "output_path": None,
                "skipped_reason": "error",
                "error_message": f"IMAGE_LOAD_ERROR: {exc}",
                "time_elapsed": time.time() - start,
            }

        if mode == "detect":
            try:
                boxes = self.glm.detect_elements(image)
                return {
                    "success": True,
                    "output_path": None,
                    "boxes": boxes,
                    "time_elapsed": time.time() - start,
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "success": False,
                    "output_path": None,
                    "skipped_reason": "error",
                    "error_message": f"GLM_API_ERROR: {exc}",
                    "time_elapsed": time.time() - start,
                }

        if mode == "speed":
            return self._speed_path(image, path.name, start)

        # power mode
        try:
            boxes = self._detect_boxes(image)
        except Exception as exc:  # noqa: BLE001
            # fallback to speed path when GLM fails
            return self._speed_path(image, path.name, start, error_prefix=f"GLM_API_ERROR: {exc}")

        return self._power_path(image, boxes, path.name, start)

    def process_folder(self, folder_path: str, mode: str, progress_callback: Optional[Callable] = None) -> BatchResult:
        """
        Batch process a folder. Placeholder skeleton following the spec.
        """
        folder = Path(folder_path)
        images = [p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        total = len(images)
        stats = {"total": total, "success": 0, "failed": 0, "duplicates": 0, "time_elapsed": 0.0}
        start = time.time()

        for idx, img_path in enumerate(images, start=1):
            result = self.process_image(str(img_path), mode=mode)
            if result.get("success"):
                stats["success"] += 1
            elif result.get("skipped_reason") == "duplicate":
                stats["duplicates"] += 1
            else:
                stats["failed"] += 1

            if progress_callback:
                progress_callback(idx, total, result)

        stats["time_elapsed"] = time.time() - start
        return stats

    def _preprocess(self, image: Image.Image) -> Image.Image:
        max_dim = int(self.config.preprocess.get("max_dimension", 0) or 0)
        if max_dim <= 0:
            return image
        w, h = image.size
        if max(w, h) <= max_dim:
            return image
        scale = max_dim / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        return image.resize(new_size, resample=Image.LANCZOS)

    def _save_output(self, image: Image.Image, name: str) -> str:
        out_cfg = self.config.output
        out_folder = self.output_folder
        quality = int(out_cfg.get("jpeg_quality", 95))
        out_path = out_folder / f"{Path(name).stem}.jpg"
        self.composer.save_jpeg(image, str(out_path), quality=quality)
        return str(out_path)

    def _detect_boxes(self, image: Image.Image):
        """
        Run GLM detection; if available, also run on enhanced copy (CLAHE) and merge.
        """
        boxes = self.glm.detect_elements(image)
        enhanced = self._enhance_for_detection(image)
        if enhanced is not None:
            try:
                boxes_extra = self.glm.detect_elements(enhanced)
                boxes = boxes + boxes_extra
            except Exception:
                pass
        return boxes

    def _enhance_for_detection(self, image: Image.Image):
        """
        Optional: CLAHE + Otsu to highlight faint/ghost watermarks for detection only.
        Returns PIL image or None.
        """
        try:
            import cv2
        except Exception:
            return None
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(img_cv)
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        enhanced_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(enhanced_rgb)

    def _power_path(self, image: Image.Image, boxes, name: str, start_time: float) -> ProcessResult:
        img_proc = self._preprocess(image)
        img_np = np.array(img_proc)
        # subject mask via matting (to limit repair区域仅在主体)
        try:
            subject_rgba, subject_bbox = self.matting.remove_background(img_proc)
            subject_alpha = np.array(subject_rgba.split()[-1])
            subject_mask = (subject_alpha > 0).astype(np.uint8) * 255
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "output_path": None,
                "skipped_reason": "error",
                "error_message": f"MATTING_ERROR: {exc}",
                "time_elapsed": time.time() - start_time,
            }

        try:
            mask = self.sam.segment_boxes(img_np, boxes)
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "output_path": None,
                "skipped_reason": "error",
                "error_message": f"SAM_ERROR: {exc}",
                "time_elapsed": time.time() - start_time,
            }

        # limit repair to subject only
        try:
            import cv2

            final_mask = cv2.bitwise_and(mask, subject_mask)
        except Exception:
            final_mask = ((mask > 0) & (subject_mask > 0)).astype(np.uint8) * 255

        try:
            repaired = self.inpainter.inpaint(img_proc, final_mask, dilate_pixels=self.inpainter.dilate_kernel_size)
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "output_path": None,
                "skipped_reason": "error",
                "error_message": f"INPAINT_ERROR: {exc}",
                "time_elapsed": time.time() - start_time,
            }

        # reuse subject alpha on repaired image to avoid二次抠图
        repaired_rgba = repaired.convert("RGBA")
        repaired_rgba.putalpha(Image.fromarray(subject_mask))
        rgba, bbox = repaired_rgba, subject_bbox

        composed = self.composer.compose(rgba, bbox)
        # dedup check
        if self.config.dedup.get("enabled", True):
            try:
                if self.dedup.is_duplicate(composed):
                    return {
                        "success": False,
                        "output_path": None,
                        "skipped_reason": "duplicate",
                        "error_message": None,
                        "time_elapsed": time.time() - start_time,
                    }
                self.dedup.add_hash(composed)
            except Exception as exc:  # noqa: BLE001
                return {
                    "success": False,
                    "output_path": None,
                    "skipped_reason": "error",
                    "error_message": f"DEDUP_ERROR: {exc}",
                    "time_elapsed": time.time() - start_time,
                }

        out_path = self._save_output(composed, name)
        return {
            "success": True,
            "output_path": out_path,
            "skipped_reason": None,
            "error_message": None,
            "time_elapsed": time.time() - start_time,
        }

    def _speed_path(self, image: Image.Image, name: str, start_time: float, error_prefix: Optional[str] = None) -> ProcessResult:
        img_proc = self._preprocess(image)
        try:
            rgba, bbox = self.matting.remove_background(img_proc)
        except Exception as exc:  # noqa: BLE001
            return {
                "success": False,
                "output_path": None,
                "skipped_reason": "error",
                "error_message": f"{error_prefix or ''} MATTING_ERROR: {exc}",
                "time_elapsed": time.time() - start_time,
            }

        composed = self.composer.compose(rgba, bbox)
        if self.config.dedup.get("enabled", True):
            try:
                if self.dedup.is_duplicate(composed):
                    return {
                        "success": False,
                        "output_path": None,
                        "skipped_reason": "duplicate",
                        "error_message": None,
                        "time_elapsed": time.time() - start_time,
                    }
                self.dedup.add_hash(composed)
            except Exception as exc:  # noqa: BLE001
                return {
                    "success": False,
                    "output_path": None,
                    "skipped_reason": "error",
                    "error_message": f"DEDUP_ERROR: {exc}",
                    "time_elapsed": time.time() - start_time,
                }

        out_path = self._save_output(composed, name)
        return {
            "success": True,
            "output_path": out_path,
            "skipped_reason": None,
            "error_message": error_prefix,
            "time_elapsed": time.time() - start_time,
        }
