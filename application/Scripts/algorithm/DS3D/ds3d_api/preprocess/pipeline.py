from __future__ import annotations

import shutil
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ds3d_api.events import EventEmitter
from ds3d_api.paths import ModelPaths, resolveDependencyDir
from ds3d_api.preprocess.bg_remove import removeBackground
from ds3d_api.preprocess.blip_prompt import generatePromptWithBlip
from ds3d_api.preprocess.depth import generateDepth
from ds3d_api.preprocess.pad_utils import (
    PaddingMeta,
    padForegroundToSquareFile,
    padToSquareFile,
    needsPadding,
    DEFAULT_SQUARE_SIZE,
    WHITE_COLOR,
)


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    imageRgbaPath: Path
    depthPath: Optional[Path]
    prompt: Optional[str]
    # Original image dimensions (before padding to square)
    originalWidth: int = 0
    originalHeight: int = 0
    # Padding metadata (None if image was already square)
    paddingMeta: Optional[PaddingMeta] = None


def runPreprocess(
    *,
    emitter: EventEmitter,
    model_paths: ModelPaths,
    input_image: Path,
    work_dir: Path,
    enable_bg_remove: bool = True,
    enable_depth: bool = True,
    enable_blip: bool = True,
    square_size: int = DEFAULT_SQUARE_SIZE,
) -> PreprocessResult:
    """Run the preprocessing pipeline.

    Args:
        emitter: Event emitter for progress reporting
        model_paths: Model paths configuration
        input_image: Path to the input image
        work_dir: Working directory for output files
        enable_bg_remove: Whether to remove background
        enable_depth: Whether to generate depth map
        enable_blip: Whether to generate BLIP prompt
        square_size: Target square size for padding (default 512)

    Returns:
        PreprocessResult with paths and padding metadata
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    emitter.stage("preprocess")
    emitter.log("info", f"[DEBUG] 预处理开始: work_dir={work_dir}")

    # Step 1: Background removal
    emitter.log("info", "[DEBUG] 步骤1/4: 背景移除...")
    rgba_out = work_dir / "image_rgba.png"
    mask_out = work_dir / "mask.png"
    try:
        rgba, mask = removeBackground(
            input_image=input_image,
            rgba_output_path=rgba_out,
            mask_output_path=mask_out,
            enable=bool(enable_bg_remove),
        )
        emitter.log("info", f"[DEBUG] 背景移除完成: rgba={rgba}, mask={mask}")
    except Exception as e:
        emitter.error("背景移除失败", details=f"{e}\n{traceback.format_exc()}")
        raise

    # Step 2: Pad to square if needed
    # Get original dimensions before padding
    from PIL import Image
    with Image.open(rgba) as img:
        original_width, original_height = img.size
    emitter.log("info", f"[DEBUG] 原始图像尺寸: {original_width}x{original_height}")

    padding_meta: Optional[PaddingMeta] = None
    rgba_padded = rgba  # Default: use original (may be overwritten if padding needed)
    mask_padded = mask  # Default: use original

    if needsPadding(original_width, original_height, square_size):
        emitter.log("info", f"[DEBUG] 步骤2/4: 填充为正方形 ({square_size}x{square_size})...")
        try:
            # Pad RGBA foreground to square with white background
            rgba_padded_path = work_dir / "image_rgba_padded.png"
            rgba_padded, padding_meta = padForegroundToSquareFile(
                inputPath=rgba,
                outputPath=rgba_padded_path,
                squareSize=square_size,
                backgroundColor=WHITE_COLOR,  # White background fill
            )
            emitter.log("info", f"[DEBUG] RGBA填充完成(白色背景): {rgba_padded}")

            # Pad mask image (black padding = transparent area)
            mask_padded_path = work_dir / "mask_padded.png"
            mask_padded, _ = padToSquareFile(
                inputPath=mask,
                outputPath=mask_padded_path,
                squareSize=square_size,
                fillColor=(0,),  # Black padding (transparent in mask)
            )
            emitter.log("info", f"[DEBUG] Mask填充完成: {mask_padded}")

            # Save padding metadata
            meta_path = work_dir / "padding_meta.json"
            padding_meta.save(meta_path)
            emitter.log("info", f"[DEBUG] 填充元数据已保存: {meta_path}")

            # Send artifacts for padded images (for UI display)
            emitter.artifact("image_rgba", rgba_padded.as_posix())
            emitter.artifact("mask", mask_padded.as_posix())
            emitter.artifact("padding_meta", meta_path.as_posix())
        except Exception as e:
            emitter.error("图像填充失败", details=f"{e}\n{traceback.format_exc()}")
            raise
    else:
        emitter.log("info", "[DEBUG] 步骤2/4: 图像已是正方形，跳过填充")
        # Send artifacts for original images (no padding needed)
        emitter.artifact("image_rgba", rgba.as_posix())
        emitter.artifact("mask", mask.as_posix())

    # Step 3: Depth generation (on padded square image)
    depth_path: Optional[Path] = None
    if enable_depth:
        emitter.log("info", "[DEBUG] 步骤3/4: 深度图生成...")
        try:
            depth_model_dir = resolveDependencyDir(
                model_paths.modelRoot, "depth_anything_v2", hf_cache_dir=model_paths.hfCacheDir
            )
            emitter.log("info", f"[DEBUG] 深度模型目录: {depth_model_dir}")
            if not depth_model_dir.exists():
                emitter.log("warning", f"[DEBUG] 深度模型目录不存在，将使用回退方案: {depth_model_dir}")

            depth_path = generateDepth(
                input_image=rgba_padded,
                output_path=work_dir / "depth.png",
                mask_path=mask_padded,
                model_dir=depth_model_dir,
                cache_dir=model_paths.hfCacheDir,
            )
            if depth_path:
                emitter.log("info", f"[DEBUG] 深度图生成完成: {depth_path}")
                emitter.artifact("depth", depth_path.as_posix())
                # Compatibility: SingleImage dataset expects "origin_depth.png".
                legacy_depth = work_dir / "origin_depth.png"
                shutil.copyfile(depth_path, legacy_depth)
            else:
                emitter.log("warning", "[DEBUG] 深度图生成返回空值，可能使用了回退方案")
        except Exception as e:
            emitter.log("warning", f"[DEBUG] 深度图生成失败(将使用回退方案): {e}")
            # 不抛出异常，继续处理
    else:
        emitter.log("info", "[DEBUG] 步骤3/4: 深度图生成已禁用")

    # Step 4: BLIP prompt generation (on padded square image)
    prompt: Optional[str] = None
    if enable_blip:
        emitter.log("info", "[DEBUG] 步骤4/4: BLIP提示词生成...")
        try:
            blip_dir = resolveDependencyDir(
                model_paths.modelRoot, "blip", hf_cache_dir=model_paths.hfCacheDir
            )
            emitter.log("info", f"[DEBUG] BLIP模型目录: {blip_dir}")
            if not blip_dir.exists():
                emitter.log("warning", f"[DEBUG] BLIP模型目录不存在: {blip_dir}")

            prompt = generatePromptWithBlip(
                model_dir=blip_dir,
                input_image=rgba_padded,
                cache_dir=model_paths.hfCacheDir,
            )
            if prompt:
                emitter.log("info", f"[DEBUG] BLIP提示词生成完成: {prompt[:100]}...")
                emitter.artifact("prompt", prompt)
            else:
                emitter.log("warning", "[DEBUG] BLIP提示词生成返回空值")
        except Exception as e:
            emitter.log("warning", f"[DEBUG] BLIP提示词生成失败: {e}")
            # 不抛出异常，继续处理
    else:
        emitter.log("info", "[DEBUG] 步骤4/4: BLIP提示词生成已禁用")

    emitter.log("info", "[DEBUG] 预处理全部完成")
    return PreprocessResult(
        imageRgbaPath=rgba_padded,
        depthPath=depth_path,
        prompt=prompt,
        originalWidth=original_width,
        originalHeight=original_height,
        paddingMeta=padding_meta,
    )

