import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

import numpy as np
from PIL import Image

from config import Config
from engines.composer import Composer
from engines.dedup_engine import DedupEngine
from engines.glm_client import GLMClient
from engines.inpaint_engine import InpaintEngine
from engines.generative_inpaint import GenerativeInpainter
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
        self.debug_cfg = (self.config.debug or {}).get("detect_dump", {})
        self.detection_cfg = self.config.detection or {}
        self.matting_cfg = matting_cfg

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
        inpaint_engine = inpaint_cfg.get("engine", "lama")
        self.inpaint_engine = inpaint_engine
        self.generative_inpainter: Optional[GenerativeInpainter] = None
        if inpaint_engine == "sd":
            sd_cfg = inpaint_cfg.get("sd", {})
            try:
                self.generative_inpainter = GenerativeInpainter(
                    model_id=sd_cfg.get("model_id", "runwayml/stable-diffusion-inpainting"),
                    device=inpaint_cfg.get("device", "cuda"),
                    precision=sd_cfg.get("precision", "fp16"),
                    steps=int(sd_cfg.get("steps", 20)),
                    guidance_scale=float(sd_cfg.get("guidance_scale", 7.5)),
                    crop_size=int(sd_cfg.get("crop_size", 512)),
                    auto_unload=bool(sd_cfg.get("auto_unload", True)),
                )
            except Exception:
                self.generative_inpainter = None
        self.matting = MattingEngine(model_name=matting_cfg.get("model", "birefnet-general"))
        self.composer = Composer(
            output_size=int(output_cfg.get("size", 1600)),
            fill_ratio=float(output_cfg.get("fill_ratio", 0.82)),
            bg_color=tuple(output_cfg.get("bg_color", [255, 255, 255])),
        )
        self.dedup = DedupEngine(threshold=int(dedup_cfg.get("threshold", 5)))
        self.output_folder = Path(output_cfg.get("folder", "output"))
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self._matting_lock = Lock()
        self._sam_lock = Lock()
        self._inpaint_lock = Lock()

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
            boxes = self._detect_boxes(image, name=path.name)
        except Exception as exc:  # noqa: BLE001
            # fallback to speed path when GLM fails
            return self._speed_path(image, path.name, start, error_prefix=f"GLM_API_ERROR: {exc}")

        return self._power_path(image, boxes, path.name, start)

    def process_folder(
        self, folder_path: str, mode: str, progress_callback: Optional[Callable] = None, workers: int = 1
    ) -> BatchResult:
        """
        Batch process a folder. Placeholder skeleton following the spec.
        """
        folder = Path(folder_path)
        images = [p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        total = len(images)
        stats = {"total": total, "success": 0, "failed": 0, "duplicates": 0, "time_elapsed": 0.0}
        start = time.time()

        if workers <= 1:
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
        else:
            idx_counter = 0
            lock = Lock()

            def _task(img_path: Path):
                return self.process_image(str(img_path), mode=mode)

            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_path = {executor.submit(_task, p): p for p in images}
                for future in as_completed(future_to_path):
                    try:
                        result = future.result()
                    except Exception as exc:  # noqa: BLE001
                        result = {
                            "success": False,
                            "output_path": None,
                            "skipped_reason": "error",
                            "error_message": f"UNCAUGHT_ERROR: {exc}",
                            "time_elapsed": 0.0,
                        }
                    with lock:
                        idx_counter += 1
                        if result.get("success"):
                            stats["success"] += 1
                        elif result.get("skipped_reason") == "duplicate":
                            stats["duplicates"] += 1
                        else:
                            stats["failed"] += 1
                        idx = idx_counter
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

    def _boxes_from_mask(self, mask: np.ndarray):
        """
        Derive bounding boxes from binary mask via contours.
        """
        try:
            import cv2
        except Exception:
            return []
        cfg = self.detection_cfg.get("dog", {})
        h, w = mask.shape[:2]
        min_area_ratio = float(cfg.get("min_area_ratio", 0.001))
        min_area = max(1, int(w * h * min_area_ratio))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            boxes.append({"x1": x, "y1": y, "x2": x + bw, "y2": y + bh, "label": "dog_mask"})
        return boxes

    def _detect_boxes(self, image: Image.Image, name: Optional[str] = None):
        """
        Run GLM detection; if available, also run on enhanced copy (CLAHE) and merge.
        """
        boxes = self.glm.detect_elements(image)
        enhanced = self._enhance_for_detection(image)
        if self.debug_cfg.get("enabled"):
            self._save_detect_debug(image, enhanced, name)
        if enhanced is not None:
            try:
                boxes_extra = self.glm.detect_elements(enhanced)
                boxes = boxes + boxes_extra
            except Exception:
                pass
        dog_boxes = []
        if self.detection_cfg.get("dog", {}).get("enabled", False) and (not boxes or len(boxes) <= 1):
            dog_img, dog_mask = self._dog_enhance(image)
            if self.debug_cfg.get("enabled"):
                self._save_dog_debug(dog_img, name)
            try:
                dog_boxes = self.glm.detect_elements(dog_img)
            except Exception:
                dog_boxes = []
            # contours-based boxes to ensure coverage even if GLM misses
            dog_boxes = dog_boxes + self._boxes_from_mask(dog_mask)
            boxes = boxes + dog_boxes
        if not boxes:
            center_cfg = self.detection_cfg.get("center_box", {})
            if center_cfg.get("enabled", False):
                ratio = float(center_cfg.get("ratio", 0.5))
                boxes.append(self._center_box(image, ratio=ratio))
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
        morph_cfg = self.detection_cfg.get("enhance_morph", {})
        k = int(morph_cfg.get("dilate_kernel", 0))
        if k > 0:
            kernel = np.ones((k, k), np.uint8)
            binary = cv2.dilate(binary, kernel, iterations=int(morph_cfg.get("iterations", 1)))
        enhanced_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(enhanced_rgb)

    def _dog_enhance(self, image: Image.Image):
        """
        Difference of Gaussian to surface ghost watermarks; returns PIL RGB image and binary mask.
        """
        import cv2

        cfg = self.detection_cfg.get("dog", {})
        thresh = int(cfg.get("thresh", 28))
        kernel = int(cfg.get("kernel", 3))
        invert = bool(cfg.get("invert", True))
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        g1 = cv2.GaussianBlur(img_cv, (3, 3), 0)
        g2 = cv2.GaussianBlur(img_cv, (31, 31), 0)
        dog = g1.astype(np.float32) - g2.astype(np.float32)
        dog_norm = cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if invert:
            dog_norm = 255 - dog_norm
        _, mask = cv2.threshold(dog_norm, thresh, 255, cv2.THRESH_BINARY)
        if kernel > 0:
            k = np.ones((kernel, kernel), np.uint8)
            mask = cv2.dilate(mask, k, iterations=1)
        dog_rgb = cv2.cvtColor(dog_norm, cv2.COLOR_GRAY2RGB)
        dog_mask = mask
        return Image.fromarray(dog_rgb), dog_mask

    def _center_box(self, image: Image.Image, ratio: float = 0.5):
        ratio = max(0.1, min(0.9, ratio))
        w, h = image.size
        cw, ch = int(w * ratio), int(h * ratio)
        x1 = (w - cw) // 2
        y1 = (h - ch) // 2
        return {"x1": x1, "y1": y1, "x2": x1 + cw, "y2": y1 + ch, "label": "center_fallback"}

    def _save_detect_debug(self, image: Image.Image, enhanced: Optional[Image.Image], name: Optional[str]) -> None:
        folder = Path(self.debug_cfg.get("folder", "output/debug"))
        folder.mkdir(parents=True, exist_ok=True)
        stem = Path(name or "debug").stem
        try:
            image.save(folder / f"detect_{stem}_orig.jpg", format="JPEG", quality=90)
            if enhanced is not None:
                enhanced.save(folder / f"detect_{stem}_enhanced.jpg", format="JPEG", quality=90)
        except Exception:
            pass

    def _save_dog_debug(self, dog_image: Image.Image, name: Optional[str]) -> None:
        folder = Path(self.debug_cfg.get("folder", "output/debug"))
        folder.mkdir(parents=True, exist_ok=True)
        stem = Path(name or "debug").stem
        try:
            dog_image.save(folder / f"detect_{stem}_dog.jpg", format="JPEG", quality=90)
        except Exception:
            pass

    def _filter_small_islands(self, mask: np.ndarray) -> np.ndarray:
        """
        Remove small disconnected islands from alpha mask (e.g., floating insets).
        """
        cfg = self.matting_cfg.get("remove_small_islands", {})
        if not cfg.get("enabled", False):
            return mask
        min_ratio = float(cfg.get("min_ratio", 0.05))
        try:
            import cv2
        except Exception:
            return mask
        _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            return mask
        areas = stats[1:, cv2.CC_STAT_AREA]
        if len(areas) == 0:
            return mask
        max_area = areas.max()
        keep_largest_only = bool(cfg.get("keep_largest_only", False))
        if keep_largest_only:
            keep = [np.argmax(areas) + 1]
        else:
            keep = [i + 1 for i, area in enumerate(areas) if area >= max_area * min_ratio]
        filtered = np.zeros_like(binary)
        for idx in keep:
            filtered[labels == idx] = 255
        return filtered

    def _bbox_from_mask(self, mask: np.ndarray):
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            h, w = mask.shape
            return {"x1": 0, "y1": 0, "x2": w, "y2": h, "label": "product"}
        return {
            "x1": int(xs.min()),
            "y1": int(ys.min()),
            "x2": int(xs.max()),
            "y2": int(ys.max()),
            "label": "product",
        }

    def _power_path(self, image: Image.Image, boxes, name: str, start_time: float) -> ProcessResult:
        img_proc = self._preprocess(image)
        img_np = np.array(img_proc)
        # subject mask via matting (to limit repair区域仅在主体)
        try:
            with self._matting_lock:
                subject_rgba, subject_bbox = self.matting.remove_background(img_proc)
            subject_alpha = np.array(subject_rgba.split()[-1])
            subject_alpha = self._filter_small_islands(subject_alpha)
            subject_rgba.putalpha(Image.fromarray(subject_alpha))
            subject_bbox = self._bbox_from_mask(subject_alpha)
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
            with self._sam_lock:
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
            if self.detection_cfg.get("aggressive_dilate", {}).get("enabled", False):
                if len(boxes) <= int(self.detection_cfg.get("aggressive_dilate", {}).get("box_limit", 1)):
                    k = int(self.detection_cfg.get("aggressive_dilate", {}).get("pixels", 12))
                    if k > 0:
                        kernel = np.ones((k, k), np.uint8)
                        final_mask = cv2.dilate(final_mask, kernel, iterations=1)
        except Exception:
            final_mask = ((mask > 0) & (subject_mask > 0)).astype(np.uint8) * 255

        try:
            with self._inpaint_lock:
                if self.inpaint_engine == "sd" and self.generative_inpainter is not None:
                    try:
                        repaired = self.generative_inpainter.inpaint(img_proc, final_mask)
                    except Exception:
                        repaired = self.inpainter.inpaint(img_proc, final_mask, dilate_pixels=self.inpainter.dilate_kernel_size)
                else:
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
            with self._matting_lock:
                rgba, bbox = self.matting.remove_background(img_proc)
            alpha = np.array(rgba.split()[-1])
            alpha = self._filter_small_islands(alpha)
            rgba.putalpha(Image.fromarray(alpha))
            bbox = self._bbox_from_mask(alpha)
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
