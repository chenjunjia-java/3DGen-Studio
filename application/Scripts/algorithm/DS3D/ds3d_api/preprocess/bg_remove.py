from __future__ import annotations

import sys
from pathlib import Path

# 导入统一的调试工具
try:
    from ds3d_api.debug_utils import create_debug_print
    _debug_print = create_debug_print("bg_remove")
except ImportError:
    # 回退方案
    def _debug_print(msg: str) -> None:
        print(f"[DEBUG bg_remove] {msg}", file=sys.stderr, flush=True)


_WHITE_1X1_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x00\x00\x00\x00:~\x9bU\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02"
    b"\x00\x01\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _removeBackgroundFallbackSimple(
    *,
    input_image: Path,
    rgba_output_path: Path,
    mask_output_path: Path,
) -> tuple[Path, Path]:
    """Lightweight fallback background removal (border color heuristic)."""
    _debug_print(f"使用回退方案(边缘颜色启发式): input={input_image}")
    try:
        import numpy as np
        from PIL import Image, ImageFilter
    except Exception as e:
        _debug_print(f"无法导入numpy/PIL: {e}")
        # Best-effort: keep RGBA as-is and emit a tiny dummy mask.
        try:
            rgba_output_path.write_bytes(input_image.read_bytes())
        except Exception as e2:
            _debug_print(f"写入RGBA失败: {e2}")
        try:
            mask_output_path.write_bytes(_WHITE_1X1_PNG)
        except Exception as e2:
            _debug_print(f"写入mask失败: {e2}")
        return rgba_output_path, mask_output_path

    try:
        img = Image.open(input_image)
        rgba = img.convert("RGBA")
        _debug_print(f"图像尺寸: {rgba.size}")
    except Exception as e:
        _debug_print(f"打开图像失败: {e}")
        raise

    arr = np.asarray(rgba).astype(np.int16)  # HxWx4
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        _debug_print(f"无效图像尺寸: {h}x{w}")
        rgba.save(rgba_output_path)
        Image.new("L", (1, 1), 255).save(mask_output_path)
        return rgba_output_path, mask_output_path

    # Estimate background color from border pixels.
    top = arr[0, :, :3]
    bottom = arr[-1, :, :3]
    left = arr[:, 0, :3]
    right = arr[:, -1, :3]
    border = np.concatenate([top, bottom, left, right], axis=0).astype(np.float32)
    bg = border.mean(axis=0)  # (3,)
    _debug_print(f"估计背景色(RGB): {bg.round(1).tolist()}")

    rgb = arr[:, :, :3].astype(np.float32)
    diff = rgb - bg[None, None, :]
    dist = np.sqrt((diff * diff).sum(axis=2))  # HxW

    # Adaptive threshold: keep it stable across different images.
    base = float(np.percentile(dist, 75.0))
    thr = max(20.0, min(80.0, base))
    _debug_print(f"自适应阈值: {thr:.1f}")

    mask = (dist > thr).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L")
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=1.2))
    mask_img.save(mask_output_path)

    rgba_arr = np.asarray(rgba).copy()
    rgba_arr[:, :, 3] = np.asarray(mask_img)
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_output_path)
    _debug_print(f"回退方案完成: rgba={rgba_output_path}, mask={mask_output_path}")
    return rgba_output_path, mask_output_path


def _extractMaskFromRgbaBytes(*, rgba_png_bytes: bytes, mask_output_path: Path) -> None:
    from PIL import Image
    import io

    with Image.open(io.BytesIO(rgba_png_bytes)) as im:
        rgba = im.convert("RGBA")
        alpha = rgba.getchannel("A")
        alpha.save(mask_output_path)


def removeBackground(
    *,
    input_image: Path,
    rgba_output_path: Path,
    mask_output_path: Path,
    enable: bool = True,
) -> tuple[Path, Path]:
    """Background removal to produce RGBA + mask.

    Notes:
    - When enable=True and `rembg` is available, use model-based matting to produce
      a true alpha matte.
    - If `rembg` is unavailable or fails at runtime, it falls back to a lightweight
      heuristic method to keep the pipeline running.
    - When enable=False, the mask defaults to the input alpha channel if present,
      otherwise full-white (opaque).
    """
    _debug_print(f"开始背景移除: input={input_image}, enable={enable}")
    rgba_output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import numpy as np
        from PIL import Image
    except Exception as e:
        _debug_print(f"无法导入numpy/PIL: {e}")
        return _removeBackgroundFallbackSimple(
            input_image=input_image,
            rgba_output_path=rgba_output_path,
            mask_output_path=mask_output_path,
        )

    try:
        img = Image.open(input_image)
        rgba = img.convert("RGBA")
        _debug_print(f"图像加载成功: size={rgba.size}, mode={img.mode}")
    except Exception as e:
        _debug_print(f"图像加载失败: {e}")
        raise

    arr = np.asarray(rgba).astype(np.int16)  # HxWx4
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        _debug_print(f"无效图像尺寸: {h}x{w}")
        rgba.save(rgba_output_path)
        Image.new("L", (1, 1), 255).save(mask_output_path)
        return rgba_output_path, mask_output_path

    if not enable:
        # If the original has alpha, use it. Otherwise, full opaque.
        _debug_print("背景移除已禁用，使用原始alpha通道")
        alpha = arr[:, :, 3].astype(np.uint8)
        if img.mode not in {"RGBA", "LA"}:
            alpha = np.full((h, w), 255, dtype=np.uint8)
        mask_img = Image.fromarray(alpha, mode="L")
        mask_img.save(mask_output_path)
        rgba.save(rgba_output_path)
        return rgba_output_path, mask_output_path

    # Preferred: model-based background removal via rembg.
    try:
        _debug_print("尝试使用rembg模型进行背景移除...")
        from rembg import new_session, remove  # type: ignore

        # Model can be overridden by env var without changing code.
        # Common values: "u2net", "u2netp", "isnet-general-use", "isnet-anime".
        import os

        model_name = os.environ.get("DS3D_REMBG_MODEL", "u2net")
        _debug_print(f"rembg模型: {model_name}")
        session = new_session(model_name)

        # Use bytes IO to avoid mode/format surprises.
        input_bytes = input_image.read_bytes()
        _debug_print(f"输入图像大小: {len(input_bytes)} bytes")
        rgba_bytes = remove(
            input_bytes,
            session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
        if not isinstance(rgba_bytes, (bytes, bytearray)) or len(rgba_bytes) == 0:
            raise RuntimeError("rembg returned empty result")

        rgba_output_path.write_bytes(bytes(rgba_bytes))
        _extractMaskFromRgbaBytes(rgba_png_bytes=bytes(rgba_bytes), mask_output_path=mask_output_path)
        _debug_print(f"rembg背景移除完成: rgba={rgba_output_path}, mask={mask_output_path}")
        return rgba_output_path, mask_output_path
    except ImportError as e:
        _debug_print(f"rembg未安装，使用回退方案: {e}")
        return _removeBackgroundFallbackSimple(
            input_image=input_image,
            rgba_output_path=rgba_output_path,
            mask_output_path=mask_output_path,
        )
    except Exception as e:
        _debug_print(f"rembg运行失败，使用回退方案: {e}")
        return _removeBackgroundFallbackSimple(
            input_image=input_image,
            rgba_output_path=rgba_output_path,
            mask_output_path=mask_output_path,
        )

