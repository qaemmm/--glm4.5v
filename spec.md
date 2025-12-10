# AutoCleaner 技术规格说明书 (spec.md)

## 1. 文档目的

本文档记录项目的设计决策、实现方案、技术规格和组件间接口契约，作为开发实施的权威参考。

---

## 2. 系统架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                         main.py                              │
│                        (程序入口)                             │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                         ui.py                                │
│              Tkinter + TkinterDnD2 GUI层                     │
│   ┌─────────┐  ┌──────────────┐  ┌───────────────┐          │
│   │ 拖拽区域 │  │ 模式切换开关  │  │ 进度条+日志  │           │
│   └─────────┘  └──────────────┘  └───────────────┘          │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                     pipeline.py                              │
│                    (流水线调度层)                             │
│   process_image(path, config) → result_path                  │
└─────────────────────────┬───────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
┌───────▼───────┐ ┌───────▼───────┐ ┌───────▼───────┐
│  glm_client   │ │  sam_engine   │ │inpaint_engine │
│   (云端API)   │ │  (本地GPU)    │ │  (本地GPU)    │
└───────────────┘ └───────────────┘ └───────────────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
┌───────▼───────┐ ┌───────▼───────┐ ┌───────▼───────┐
│matting_engine │ │   composer    │ │ dedup_engine  │
│   (Rembg)     │ │ (1600×1600)   │ │  (imagehash)  │
└───────────────┘ └───────────────┘ └───────────────┘
```

### 2.2 模块职责划分

| 模块 | 文件 | 职责 |
|------|------|------|
| 入口 | `main.py` | 程序启动、初始化 |
| 界面 | `ui.py` | GUI交互、拖拽、进度显示 |
| 调度 | `pipeline.py` | 流水线编排、模式选择 |
| GLM客户端 | `glm_client.py` | 云端API调用、响应解析 |
| SAM引擎 | `sam_engine.py` | 精确分割、蒙版生成 |
| 修复引擎 | `inpaint_engine.py` | LaMa图像修复 |
| 抠图引擎 | `matting_engine.py` | Rembg背景去除 |
| 合成器 | `composer.py` | 白底排版、尺寸标准化 |
| 去重引擎 | `dedup_engine.py` | 感知哈希去重 |
| 配置 | `config.py` | 参数配置管理 |
| 日志 | `logger.py` | 日志记录 |

---

## 3. 设计决策记录

### DD-001: 选择MobileSAM而非完整SAM
- **决策**: 使用MobileSAM作为默认分割模型
- **原因**: MobileSAM显存占用约1GB vs SAM的4-6GB，速度更快，精度足够
- **影响**: 显著降低显存压力，允许多模型同时加载

### DD-002: GLM-4.5V使用归一化坐标系
- **决策**: Prompt要求GLM返回1000×1000归一化坐标
- **原因**: 避免不同分辨率图片的坐标混乱，便于统一转换
- **影响**: 需要在sam_engine中做坐标反归一化

### DD-003: 模型预加载策略
- **决策**: 程序启动时一次性加载所有本地模型
- **原因**: 避免每张图片重复加载，显著提升批处理速度
- **影响**: 启动时间增加5-10秒，运行时速度提升

### DD-004: 蒙版膨胀参数
- **决策**: 默认膨胀5像素，可配置范围3-10像素
- **原因**: 确保完全覆盖Logo边缘，避免残影
- **影响**: 过大可能影响商品边缘，需要平衡

### DD-005: 错误处理策略
- **决策**: 单张图片失败时记录日志并继续处理其他图片
- **原因**: 批量处理不应因个别图片失败而中断
- **影响**: 需要在UI显示失败统计

### DD-006: GLM API失败降级
- **决策**: GLM调用失败时自动降级为极速模式处理该图片
- **原因**: 保证用户始终能得到输出，API不稳定时不阻塞
- **影响**: 降级后的图片可能保留部分水印

---

## 4. 组件技术规格

### 4.1 glm_client.py - GLM-4.5V客户端

#### 接口定义
```python
class GLMClient:
    def __init__(self, api_key: str, timeout: int = 30):
        """初始化GLM客户端"""
        pass
    
    def detect_elements(self, image: PIL.Image) -> List[BoundingBox]:
        """
        检测图片中的非商品元素
        
        Args:
            image: PIL图像对象
            
        Returns:
            List[BoundingBox]: 检测到的区域列表
            BoundingBox = {"x1": int, "y1": int, "x2": int, "y2": int, "label": str}
            坐标为像素坐标(已从1000坐标系转换)
            
        Raises:
            GLMAPIError: API调用失败
            GLMParseError: 响应解析失败
        """
        pass
```

#### Prompt模板
```
请分析这张产品图片，找出所有【非商品主体】区域，包括且不限于：
- 品牌Logo（如车标/VW等）、角标、图标、小徽章、二维码、水印
- 商标文字、英文/数字文案、网址、店铺名、促销文案、提示性文案
- 红色圈线、箭头、叉号、贴纸、贴片、标签
注意：
- 不要把产品本身的结构（按键图标、功能图案、雕刻纹理、物理标识铭牌）当作水印
- 不要把产品上的型号标识当作需要去除的内容

将每个区域用bounding box表示，坐标基于1000×1000的归一化坐标系。
只输出JSON数组，格式：[[x1, y1, x2, y2], ...]
所有值都是0-1000的整数。
```

#### 配置参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| api_key | - | GLM API密钥(必填) |
| api_url | https://open.bigmodel.cn/api/paas/v4/ | API地址 |
| model | glm-4v-flash | 模型名称 |
| timeout | 30 | 超时秒数 |
| max_retries | 2 | 最大重试次数 |

---

### 4.2 sam_engine.py - SAM分割引擎

#### 接口定义
```python
class SAMEngine:
    def __init__(self, model_type: str = "mobile_sam", device: str = "cuda"):
        """
        初始化SAM引擎

        Args:
            model_type: "mobile_sam" 或 "sam_vit_h"
            device: "cuda" 或 "cpu"
        """
        pass

    def segment_boxes(self, image: np.ndarray, boxes: List[BoundingBox]) -> np.ndarray:
        """
        根据bounding boxes生成精确蒙版

        Args:
            image: numpy数组 (H, W, 3) RGB格式
            boxes: 检测框列表

        Returns:
            np.ndarray: 合并后的二值蒙版 (H, W)，255=前景，0=背景
        """
        pass
```

#### 配置参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| model_type | mobile_sam | 模型类型 |
| checkpoint_path | models/mobile_sam.pt | 模型文件路径 |
| device | cuda | 运行设备 |

---

### 4.3 inpaint_engine.py - LaMa修复引擎

#### 接口定义
```python
class InpaintEngine:
    def __init__(self, device: str = "cuda"):
        """初始化LaMa修复引擎"""
        pass

    def inpaint(self, image: PIL.Image, mask: np.ndarray,
                dilate_pixels: int = 5) -> PIL.Image:
        """
        修复蒙版区域

        Args:
            image: 原始PIL图像
            mask: 二值蒙版 (H, W)
            dilate_pixels: 蒙版膨胀像素数

        Returns:
            PIL.Image: 修复后的图像
        """
        pass
```

#### 配置参数
| 参数 | 默认值 | 说明 |
|------|--------|------|
| device | cuda | 运行设备 |
| dilate_kernel_size | 5 | 膨胀核大小 |
| dilate_iterations | 1 | 膨胀迭代次数 |

---

### 4.4 matting_engine.py - Rembg抠图引擎

#### 接口定义
```python
class MattingEngine:
    def __init__(self, model_name: str = "birefnet-general"):
        """
        初始化抠图引擎

        Args:
            model_name: rembg模型名称
        """
        pass

    def remove_background(self, image: PIL.Image) -> Tuple[PIL.Image, BoundingBox]:
        """
        去除背景

        Args:
            image: 输入PIL图像

        Returns:
            Tuple[PIL.Image, BoundingBox]:
                - RGBA图像(背景透明)
                - 前景最小外接矩形
        """
        pass
```

#### 可用模型
| 模型名称 | 速度 | 质量 | 推荐场景 |
|----------|------|------|----------|
| birefnet-general | 中 | 高 | 默认推荐 |
| u2net | 快 | 中 | 极速模式 |
| isnet-general-use | 中 | 高 | 备选 |

---

### 4.5 composer.py - 图像合成器

#### 接口定义
```python
class Composer:
    def __init__(self, output_size: int = 1600,
                 fill_ratio: float = 0.82,
                 bg_color: Tuple[int,int,int] = (255,255,255)):
        """
        初始化合成器

        Args:
            output_size: 输出尺寸(正方形)
            fill_ratio: 商品占画布比例(0.8-0.85)
            bg_color: 背景颜色RGB
        """
        pass

    def compose(self, rgba_image: PIL.Image, bbox: BoundingBox) -> PIL.Image:
        """
        合成标准白底图

        Args:
            rgba_image: 带透明通道的商品图
            bbox: 商品外接矩形

        Returns:
            PIL.Image: RGB格式的1600×1600白底图
        """
        pass

    def save_jpeg(self, image: PIL.Image, path: str, quality: int = 95):
        """保存为JPEG"""
        pass
```

---

### 4.6 dedup_engine.py - 去重引擎

#### 接口定义
```python
class DedupEngine:
    def __init__(self, threshold: int = 5):
        """
        初始化去重引擎

        Args:
            threshold: 哈希距离阈值，<=threshold视为重复
        """
        pass

    def is_duplicate(self, image: PIL.Image) -> bool:
        """
        检查图片是否重复

        Args:
            image: PIL图像

        Returns:
            bool: True表示重复，应跳过保存
        """
        pass

    def add_hash(self, image: PIL.Image):
        """将图片哈希加入已知集合"""
        pass

    def clear(self):
        """清空哈希集合(新批次开始时调用)"""
        pass
```

---

### 4.7 pipeline.py - 流水线调度

#### 接口定义
```python
class ProcessingPipeline:
    def __init__(self, config: Config):
        """初始化流水线，加载所有引擎"""
        pass

    def process_image(self, image_path: str, mode: str = "power") -> ProcessResult:
        """
        处理单张图片

        Args:
            image_path: 图片路径
            mode: "power"(强力) 或 "speed"(极速)

        Returns:
            ProcessResult: {
                "success": bool,
                "output_path": str or None,
                "skipped_reason": str or None,  # "duplicate" / "error"
                "error_message": str or None,
                "time_elapsed": float
            }
        """
        pass

    def process_folder(self, folder_path: str, mode: str,
                       progress_callback: Callable) -> BatchResult:
        """
        批量处理文件夹

        Args:
            folder_path: 文件夹路径
            mode: 处理模式
            progress_callback: 进度回调 fn(current, total, status)

        Returns:
            BatchResult: {
                "total": int,
                "success": int,
                "failed": int,
                "duplicates": int,
                "time_elapsed": float
            }
        """
        pass
```

---

## 5. 配置文件规格

### 5.1 config.yaml 结构

```yaml
# AutoCleaner 配置文件

# GLM-4.5V API配置
glm:
  api_key: "your-api-key-here"
  api_url: "https://open.bigmodel.cn/api/paas/v4/"
  model: "glm-4v-flash"
  timeout: 30
  max_retries: 2

# SAM分割配置
sam:
  model_type: "mobile_sam"  # mobile_sam / sam_vit_h
  checkpoint: "models/mobile_sam.pt"
  device: "cuda"

# LaMa修复配置
inpaint:
  device: "cuda"
  dilate_pixels: 5
  dilate_iterations: 1

# Rembg抠图配置
matting:
  model: "birefnet-general"

# 输出配置
output:
  size: 1600
  fill_ratio: 0.82
  bg_color: [255, 255, 255]
  jpeg_quality: 95
  folder: "output"

# 去重配置
dedup:
  enabled: true
  threshold: 5

# 预处理配置
preprocess:
  max_dimension: 2500  # 超过此尺寸自动缩放

# 日志配置
logging:
  level: "INFO"
  file: "logs/autocleaner.log"
```

---

## 6. 错误码定义

| 错误码 | 名称 | 说明 | 处理方式 |
|--------|------|------|----------|
| E001 | GLM_API_ERROR | GLM API调用失败 | 降级到极速模式 |
| E002 | GLM_PARSE_ERROR | GLM响应解析失败 | 尝试正则提取，失败则降级 |
| E003 | GLM_TIMEOUT | GLM API超时 | 重试后降级 |
| E004 | SAM_ERROR | SAM分割失败 | 跳过分割，直接抠图 |
| E005 | INPAINT_ERROR | LaMa修复失败 | 跳过修复，直接抠图 |
| E006 | MATTING_ERROR | Rembg抠图失败 | 使用原图缩放输出 |
| E007 | IMAGE_LOAD_ERROR | 图片加载失败 | 跳过该图片 |
| E008 | IMAGE_SAVE_ERROR | 图片保存失败 | 记录错误 |
| E009 | MEMORY_ERROR | 显存不足 | 尝试清理后重试 |

---

## 7. 数据流说明

### 7.1 强力模式数据流

```
输入图片 (JPG/PNG/WEBP)
    │
    ▼
┌─────────────────┐
│ 预处理          │ → 缩放到max_dimension以内
│ PIL.Image(RGB)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ GLM-4.5V API    │ → Base64编码上传
│ List[BBox]      │ ← JSON解析，坐标转换
└────────┬────────┘
         │ (失败时跳过后续,直接到Rembg)
         ▼
┌─────────────────┐
│ SAM Engine      │ → numpy array (H,W,3)
│ Mask (H,W)      │ ← 二值蒙版
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ LaMa Inpaint    │ → PIL.Image + Mask
│ PIL.Image(RGB)  │ ← 修复后图像
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Rembg Matting   │ → PIL.Image(RGB)
│ PIL.Image(RGBA) │ ← 透明背景图像
│ + BBox          │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Composer        │ → RGBA + BBox
│ PIL.Image(RGB)  │ ← 1600×1600白底图
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Dedup Check     │ → phash计算
│ bool            │ ← 是否重复
└────────┬────────┘
         │ (重复则跳过保存)
         ▼
┌─────────────────┐
│ Save JPEG       │ → quality=95
│ output/xxx.jpg  │
└─────────────────┘
```

---

## 8. 依赖清单

### 8.1 Python依赖

```txt
# requirements.txt

# 核心依赖
torch>=2.0.0
torchvision>=0.15.0

# 图像处理
Pillow>=10.0.0
opencv-python>=4.8.0
numpy>=1.24.0

# AI模型
rembg[gpu]>=2.0.50
simple-lama-inpainting>=0.1.0
segment-anything @ git+https://github.com/facebookresearch/segment-anything.git

# API调用
requests>=2.31.0
zhipuai>=2.0.0  # GLM官方SDK(可选)

# 去重
imagehash>=4.3.0

# GUI
tkinterdnd2>=0.3.0

# 配置
pyyaml>=6.0.0

# 日志
loguru>=0.7.0
```

### 8.2 模型文件

| 模型 | 文件名 | 大小 | 下载地址 |
|------|--------|------|----------|
| MobileSAM | mobile_sam.pt | ~40MB | GitHub Release |
| SAM ViT-H | sam_vit_h_4b8939.pth | ~2.5GB | Meta官方 |
| LaMa | big-lama.pt | ~200MB | simple-lama自动下载 |
| BiRefNet | birefnet-general | ~500MB | rembg自动下载 |

### 8.3 当前环境缺失项/待补充
- segment-anything 包未安装（SAM 分割回退为矩形蒙版）
- mobile_sam.pt 模型未下载
- 如需 GPU 加速，需安装对应 CUDA 版 torch/onnxruntime

### 8.4 已知痛点与解决方案（实装中）
- 斜体/斜放文字被大矩形覆盖导致修复“糊/斜”：GLM 仅给轴对齐框，LaMa 修补大面积纹理。方案：GLM 粗框 + SAM 精细分割生成文字/Logo轮廓 mask，再轻微膨胀后送 LaMa 修补（需安装 segment-anything + mobile_sam.pt）。
- 低对比度/半透明水印漏检（如 “JAMEO AUTO”）：水印半透明、材质融合。方案：检测前做 CLAHE 增强（可选二值化）+ 低阈值 OCR/检测获取 bbox，再回原图用 SAM 精细 mask + LaMa 修补；背景水印可依赖 rembg 抠图。兜底可加中心强力模式固定遮罩。

---

## 9. 目录结构

```
AutoCleaner/
├── main.py                 # 程序入口
├── ui.py                   # GUI界面
├── pipeline.py             # 流水线调度
├── config.py               # 配置管理
├── logger.py               # 日志模块
│
├── engines/                # 引擎模块
│   ├── __init__.py
│   ├── glm_client.py       # GLM API客户端
│   ├── sam_engine.py       # SAM分割引擎
│   ├── inpaint_engine.py   # LaMa修复引擎
│   ├── matting_engine.py   # Rembg抠图引擎
│   ├── composer.py         # 图像合成器
│   └── dedup_engine.py     # 去重引擎
│
├── models/                 # 模型文件目录
│   ├── mobile_sam.pt
│   └── .gitkeep
│
├── config/                 # 配置文件目录
│   └── config.yaml
│
├── logs/                   # 日志目录
│   └── .gitkeep
│
├── output/                 # 默认输出目录
│   └── .gitkeep
│
├── requirements.txt        # Python依赖
└── README.md               # 使用说明
```

---

## 10. 版本记录

| 版本 | 日期 | 变更内容 |
|------|------|----------|
| v0.1 | 2024-12-10 | 初始规格文档，基于需求.md整理 |
