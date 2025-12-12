from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps


@dataclass
class GenerativeInpainter:
    model_id: str = "runwayml/stable-diffusion-inpainting"
    device: str = "cuda"
    precision: str = "fp16"
    steps: int = 20
    guidance_scale: float = 7.5
    crop_size: int = 512
    auto_unload: bool = True
    _pipe: Optional[object] = field(default=None, init=False, repr=False)

    def _load_pipe(self) -> None:
        if self._pipe is not None:
            return
        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"diffusers import failed: {exc}") from exc

        dtype = torch.float16 if self.precision == "fp16" else torch.float32
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            safety_checker=None,
        )
        pipe = pipe.to(self.device)
        self._pipe = pipe

    def _unload(self) -> None:
        if self._pipe is None:
            return
        import gc
        import torch

        del self._pipe
        self._pipe = None
        torch.cuda.empty_cache()
        gc.collect()

    def _crop_with_padding(self, image: Image.Image, mask: np.ndarray) -> Tuple[Image.Image, Image.Image, Tuple[int, int, int, int]]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return image, Image.fromarray(mask), (0, 0, image.width, image.height)

        cx, cy = int(xs.mean()), int(ys.mean())
        size = self.crop_size
        half = size // 2
        x1 = cx - half
        y1 = cy - half
        x2 = x1 + size
        y2 = y1 + size

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - image.width)
        pad_bottom = max(0, y2 - image.height)

        if any(p > 0 for p in [pad_left, pad_top, pad_right, pad_bottom]):
            image = ImageOps.expand(image, border=(pad_left, pad_top, pad_right, pad_bottom), fill=image.getpixel((0, 0)))
            mask = np.pad(mask, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
            x1 += pad_left
            y1 += pad_top
            x2 += pad_left
            y2 += pad_top

        crop_img = image.crop((x1, y1, x2, y2))
        crop_mask = Image.fromarray(mask).crop((x1, y1, x2, y2))
        return crop_img, crop_mask, (x1, y1, x2, y2)

    def inpaint(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        """
        Run SD inpaint on the masked region with crop + feathered paste.
        """
        if mask.max() == 0:
            return image

        self._load_pipe()
        crop_img, crop_mask, box = self._crop_with_padding(image, mask)
        # prepare feathered mask
        mask_blur = crop_mask.convert("L").filter(ImageFilter.GaussianBlur(radius=6))
        mask_norm = np.array(mask_blur).astype(np.float32) / 255.0

        prompt = "clean smooth surface, high quality, realistic material"
        negative_prompt = "text, watermark, logo, writing, artifacts, blur, low quality"
        result_crop = self._pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=crop_img,
            mask_image=crop_mask,
            num_inference_steps=self.steps,
            guidance_scale=self.guidance_scale,
        ).images[0]

        # paste back with feather
        base = image.copy()
        bx1, by1, bx2, by2 = box
        base_patch = base.crop(box).convert("RGB")
        result_patch = result_crop.resize((bx2 - bx1, by2 - by1), resample=Image.LANCZOS).convert("RGB")
        blended = Image.fromarray(
            (np.array(base_patch).astype(np.float32) * (1 - mask_norm[..., None]) + np.array(result_patch).astype(np.float32) * (mask_norm[..., None])).astype(
                np.uint8
            )
        )
        base.paste(blended, box)

        if self.auto_unload:
            self._unload()

        return base
