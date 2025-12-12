Watermark/Reflection Handling Notes
-----------------------------------

Context: pipeline runs dual detection (GLM on original + CLAHE/Otsu enhanced) -> SAM -> LaMa. Recent work focused on ghost watermarks and reflection artifacts.

Current pipeline (logic + stack)
- Preprocess: optional resize to max_dimension (Pillow).
- Detection: Zhipu GLM vision (glm-4.5v) on original + CLAHE+Otsu enhanced image (OpenCV); merge boxes; optional morph dilation on enhanced input; optional center fallback box if enabled.
- Segmentation: SAM (mobile_sam checkpoint) to refine boxes into masks; rectangular fallback if SAM fails.
- Matting: rembg (birefnet-general) to get RGBA + bbox; removes small disconnected islands to drop floating insets.
- Mask combine: subject mask AND detection mask; optional aggressive dilation when box count is small.
- Inpaint: simple-lama-inpainting (LaMa) on dilated mask; device auto-falls back to CPU if CUDA unavailable.
- Compose: scale/crop with Composer to square background (Pillow).
- Dedup: perceptual hash (imagehash) in-memory, thread-safe; optional disable.
- Concurrency: ThreadPoolExecutor; locks around matting/SAM/inpaint.
- Debug: optional GLM input export (`output/debug/detect_*`).

Trials:
- Baseline: dual detection; center fallback disabled; inpaint dilate 5px. Issue: faint watermark remnants and reflection lines stayed.
- Attempt (over-aggressive): enabled center fallback ratio=0.7, enhance morph k=5/iter=2, inpaint dilate 8px, aggressive dilate 16px. Result: oversized mask wiped subject (failure).
- Current working settings (clean result on images/5651055d7a2b417fee0e8e721db5b748.jpg):
  - detection.enhance_morph: dilate_kernel=5, iterations=2
  - detection.aggressive_dilate: enabled=true, box_limit=1, pixels=12
  - detection.center_box: enabled=false (avoid over-wiping)
  - inpaint: dilate_pixels=6, dilate_iterations=3
  - debug.detect_dump: enabled=true, folder=output/debug (to export GLM inputs)

Guidance:
- If faint watermark/reflection persists: slightly increase aggressive_dilate.pixels (e.g., 14) or temporarily enable center_box with a conservative ratio (~0.6) and keep inpaint dilate modest to avoid washing the subject.
- If over-wiping occurs: reduce enhance_morph kernel/iterations or disable aggressive_dilate.

Artifacts observed:
- Over-wiping when center fallback + large dilations were combined (washed-out subject).
- Ghost watermark remnants before tuning; current settings remove them on the tested sample.

Observed outputs/issues (latest runs)
- images/5651055d7a2b417fee0e8e721db5b748.jpg → output clean after tuning; prior faint “TC” ghost and reflection line addressed.
- images/6f50ccf5e9e67fb67cc865e0d1f31ac8.jpg → output in output/6f50ccf5e9e67fb67cc865e0d1f31ac8.jpg (check for remaining reflection/texture artifacts).
- images/06d5a149e8e2a4a909197ccb7c735479.jpg → output in output/06d5a149e8e2a4a909197ccb7c735479.jpg; prior floating swatch mitigated via island filtering.

Open problem: ghost/low-contrast watermarks on reflective surfaces can still slip through if GLM misses them and aggressive dilation is reduced. Possible next steps:
- Add OCR/text detector cascade on enhanced inputs; union boxes with GLM.
- Adaptive dilation based on detected text size/angle instead of fixed pixels.
- Reflection-aware inpainting (separate specular/diffuse layers).
- Multi-contrast ensemble: run detection on several tonal remaps (gamma up/down) and union boxes.
