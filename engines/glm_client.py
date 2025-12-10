import base64
import json
from dataclasses import dataclass
from typing import List, TypedDict

from PIL import Image
from zhipuai import ZhipuAI


PROMPT = """
你是一个亚马逊电商图片合规专家（Amazon Listing Compliance Expert），目标是将带有品牌特征或营销信息的“商业图”转化为“通用/白牌产品图”。
请分析输入图片，检测并框选出所有【非产品固有结构】或【品牌私有属性】的区域，输出 bounding box。

重点识别两类目标：
1) 营销干扰层（后期 PS 元素）：文字水印、促销贴纸/角标（New/Sale/Best Seller 等）、指示性图标（箭头/红圈/手指）、悬浮小图/细节放大框/适用型号列表。
2) 品牌身份标识（在产品表面的品牌符号/文字/徽章）：品牌 Logo 图形（车标/Nike/Apple 等）、品牌名称文字（印刷/雕刻/刺绣/镶嵌）、非通用的装饰性徽章。

负面约束（必须保留，不要选中）：
- 功能性 UI：操作按钮图标（锁/后备箱/开关/音量/蓝牙等）、接口标识（USB/HDMI 文字）。
- 产品通用结构：物理部件（拉链、螺丝、散热孔、挂环、按键轮廓）、通用纹理（皮革纹、碳纤维纹、格纹），除非纹理形成文字/Logo。

输出格式：只输出 JSON 数组，坐标基于 1000×1000 归一化坐标系，格式 [[x1, y1, x2, y2], ...]，数值为 0-1000 的整数。
"""


class BoundingBox(TypedDict):
    x1: int
    y1: int
    x2: int
    y2: int
    label: str


@dataclass
class GLMClient:
    api_key: str
    api_url: str
    model: str = "glm-4v-flash"
    timeout: int = 30
    max_retries: int = 2

    def _b64_image(self, image: Image.Image) -> str:
        buf = image.convert("RGB")
        from io import BytesIO

        bio = BytesIO()
        buf.save(bio, format="JPEG", quality=85)
        encoded = base64.b64encode(bio.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"

    def _parse_boxes(self, content: str) -> List[List[int]]:
        content = content.strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        start = content.find("[")
        end = content.rfind("]")
        if start != -1 and end != -1 and end > start:
            snippet = content[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError as exc:  # noqa: BLE001
                raise ValueError(f"GLM response parse error: {exc}; content={snippet}") from exc
        raise ValueError(f"GLM response parse error: content={content}")

    def detect_elements(self, image: Image.Image) -> List[BoundingBox]:
        client = ZhipuAI(api_key=self.api_key)
        b64_image = self._b64_image(image)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT.strip()},
                        {"type": "image_url", "image_url": {"url": b64_image}},
                    ],
                }
            ],
        )

        msg_content = resp.choices[0].message.content
        if isinstance(msg_content, list):
            text_parts = [c["text"] for c in msg_content if c.get("type") == "text" and "text" in c]
            content = text_parts[0] if text_parts else ""
        else:
            content = str(msg_content)

        norm_boxes = self._parse_boxes(content)
        width, height = image.size
        boxes: List[BoundingBox] = []
        for item in norm_boxes:
            if not (isinstance(item, list) and len(item) == 4):
                continue
            x1, y1, x2, y2 = item
            boxes.append(
                {
                    "x1": int(x1 / 1000 * width),
                    "y1": int(y1 / 1000 * height),
                    "x2": int(x2 / 1000 * width),
                    "y2": int(y2 / 1000 * height),
                    "label": "non_product",
                }
            )
        return boxes
