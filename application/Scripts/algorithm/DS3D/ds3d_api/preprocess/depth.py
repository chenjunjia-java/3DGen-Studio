from __future__ import annotations

import sys
from pathlib import Path

# 导入统一的调试工具
try:
    from ds3d_api.debug_utils import create_debug_print
    _debug_print = create_debug_print("depth")
except ImportError:
    # 回退方案
    def _debug_print(msg: str) -> None:
        print(f"[DEBUG depth] {msg}", file=sys.stderr, flush=True)


def _applyMaskToDepthU8(*, depth_u8, mask_path: Path) -> "object":
    """Apply mask to a uint8 depth map (HxW) and return uint8."""
    try:
        import numpy as np
        from PIL import Image
    except Exception as e:
        _debug_print(f"无法导入numpy/PIL: {e}")
        return depth_u8

    try:
        mask_img = Image.open(mask_path).convert("L")
        h, w = int(depth_u8.shape[0]), int(depth_u8.shape[1])
        if mask_img.size != (w, h):
            mask_img = mask_img.resize((w, h), resample=Image.BILINEAR)
        mask = (np.asarray(mask_img).astype(np.float32) / 255.0).clip(0.0, 1.0)
        out = (depth_u8.astype(np.float32) * mask).round().clip(0.0, 255.0).astype(np.uint8)
        return out
    except Exception as e:
        _debug_print(f"应用mask到深度图失败: {e}")
        return depth_u8


def _fallbackDepthFromGrayscale(*, input_image: Path, output_path: Path, mask_path: Path | None) -> Path | None:
    _debug_print(f"使用回退方案(灰度图): input={input_image}")
    try:
        import numpy as np
        from PIL import Image
    except Exception as e:
        _debug_print(f"无法导入numpy/PIL: {e}")
        return None

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        gray = Image.open(input_image).convert("L")
        depth_u8 = np.asarray(gray).astype(np.uint8)
        _debug_print(f"灰度图尺寸: {gray.size}")
        if mask_path is not None and mask_path.exists():
            depth_u8 = _applyMaskToDepthU8(depth_u8=depth_u8, mask_path=mask_path)
        Image.fromarray(depth_u8, mode="L").save(output_path)
        _debug_print(f"回退方案完成: {output_path}")
        return output_path
    except Exception as e:
        _debug_print(f"回退方案失败: {e}")
        return None


def generateDepth(
    *,
    input_image: Path,
    output_path: Path,
    mask_path: Path | None = None,
    model_dir: Path | None = None,
    cache_dir: Path | None = None,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
) -> Path | None:
    """Generate a depth map using Depth Anything V2 (best-effort).

    - Prefer loading from a local directory if `model_dir` exists.
    - Otherwise load from HuggingFace `model_id` (may download if not cached).
    - If prediction fails, fall back to grayscale pseudo-depth.
    - If `mask_path` is provided, output depth is multiplied by the mask (0..1).
    """
    _debug_print(f"开始深度图生成: input={input_image}, model_dir={model_dir}")

    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        _debug_print("依赖库导入成功")
    except Exception as e:
        _debug_print(f"依赖库导入失败: {e}")
        return _fallbackDepthFromGrayscale(
            input_image=input_image, output_path=output_path, mask_path=mask_path
        )

    try:
        image_pil = Image.open(input_image).convert("RGB")
        _debug_print(f"输入图像尺寸: {image_pil.size}")
    except Exception as e:
        _debug_print(f"打开输入图像失败: {e}")
        return None

    # Load model
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _debug_print(f"使用设备: {device}")

        # If a model_dir is explicitly provided, keep behavior consistent with DS3D:
        # strictly local-only loading (no implicit downloads).
        if model_dir is not None:
            if not model_dir.exists():
                _debug_print(f"模型目录不存在，使用回退方案: {model_dir}")
                return _fallbackDepthFromGrayscale(
                    input_image=input_image, output_path=output_path, mask_path=mask_path
                )
            pretrained = str(model_dir)
            local_only = True
            _debug_print(f"从本地加载模型: {pretrained}")
        else:
            pretrained = str(model_id)
            local_only = False
            _debug_print(f"从HuggingFace加载模型: {pretrained}")

        _debug_print("加载图像处理器...")
        processor = AutoImageProcessor.from_pretrained(
            pretrained,
            local_files_only=bool(local_only),
            cache_dir=(str(cache_dir) if cache_dir is not None else None),
        )
        _debug_print("加载深度估计模型...")
        model = AutoModelForDepthEstimation.from_pretrained(
            pretrained,
            local_files_only=bool(local_only),
            cache_dir=(str(cache_dir) if cache_dir is not None else None),
        ).to(device)
        model.eval()
        _debug_print("模型加载完成")
    except Exception as e:
        _debug_print(f"模型加载失败: {e}")
        return _fallbackDepthFromGrayscale(
            input_image=input_image, output_path=output_path, mask_path=mask_path
        )

    try:
        _debug_print("开始推理...")
        inputs = processor(images=image_pil, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)

        predicted = outputs.predicted_depth  # (1, H, W)
        if predicted is None:
            raise RuntimeError("Depth Anything V2 returned empty predicted_depth")

        _debug_print(f"原始深度图尺寸: {predicted.shape}")

        # Resize to original image size.
        w, h = image_pil.size
        depth = F.interpolate(
            predicted.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        depth_np = depth.detach().float().cpu().numpy()
        _debug_print(f"深度图尺寸调整完成: {depth_np.shape}")

        # If a mask is present, compute normalization range only on masked region
        # so background does not compress depth contrast of the subject.
        mask: np.ndarray | None = None
        if mask_path is not None and mask_path.exists():
            try:
                mask_img = Image.open(mask_path).convert("L")
                if mask_img.size != (w, h):
                    mask_img = mask_img.resize((w, h), resample=Image.BILINEAR)
                mask = (np.asarray(mask_img).astype(np.float32) / 255.0).clip(0.0, 1.0)
                _debug_print("mask加载成功")
            except Exception as e:
                _debug_print(f"mask加载失败: {e}")
                mask = None

        # Normalize to 0..255 for PNG output.
        if mask is not None:
            valid = mask > 1e-3
            if bool(valid.any()):
                d_min = float(np.nanmin(depth_np[valid]))
                d_max = float(np.nanmax(depth_np[valid]))
            else:
                d_min = float(np.nanmin(depth_np)) if depth_np.size else 0.0
                d_max = float(np.nanmax(depth_np)) if depth_np.size else 1.0
        else:
            d_min = float(np.nanmin(depth_np)) if depth_np.size else 0.0
            d_max = float(np.nanmax(depth_np)) if depth_np.size else 1.0
        denom = max(1e-6, d_max - d_min)
        depth_u8 = (((depth_np - d_min) / denom) * 255.0).round().clip(0.0, 255.0).astype(np.uint8)
        _debug_print(f"深度范围: [{d_min:.2f}, {d_max:.2f}]")

        if mask is not None:
            depth_u8 = (depth_u8.astype(np.float32) * mask).round().clip(0.0, 255.0).astype(np.uint8)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(depth_u8, mode="L").save(output_path)
        _debug_print(f"深度图保存成功: {output_path}")
        return output_path
    except Exception as e:
        _debug_print(f"推理失败: {e}")
        return _fallbackDepthFromGrayscale(
            input_image=input_image, output_path=output_path, mask_path=mask_path
        )

