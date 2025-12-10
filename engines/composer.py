from dataclasses import dataclass
from typing import Tuple

from PIL import Image

from .glm_client import BoundingBox


@dataclass
class Composer:
    output_size: int = 1600
    fill_ratio: float = 0.82
    bg_color: Tuple[int, int, int] = (255, 255, 255)

    def compose(self, rgba_image: Image.Image, bbox: BoundingBox) -> Image.Image:
        """
        Compose a standardized square image on white background.
        """
        # compute target scale based on bbox to meet fill_ratio
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        target = self.output_size * self.fill_ratio
        scale = min(target / bw, target / bh)

        new_w = max(1, int(rgba_image.width * scale))
        new_h = max(1, int(rgba_image.height * scale))
        resized = rgba_image.resize((new_w, new_h), resample=Image.LANCZOS)

        canvas = Image.new("RGB", (self.output_size, self.output_size), color=self.bg_color)
        # center placement
        offset_x = (self.output_size - new_w) // 2
        offset_y = (self.output_size - new_h) // 2
        canvas.paste(resized.convert("RGB"), (offset_x, offset_y), mask=resized.split()[-1])
        return canvas

    def save_jpeg(self, image: Image.Image, path: str, quality: int = 95) -> None:
        image.save(path, format="JPEG", quality=quality, subsampling=0)
