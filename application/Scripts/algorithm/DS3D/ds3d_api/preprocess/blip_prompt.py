from __future__ import annotations

import sys
from pathlib import Path

# 导入统一的调试工具
try:
    from ds3d_api.debug_utils import create_debug_print
    _debug_print = create_debug_print("blip")
except ImportError:
    # 回退方案
    def _debug_print(msg: str) -> None:
        print(f"[DEBUG blip] {msg}", file=sys.stderr, flush=True)


# Default fallback prompt when BLIP fails (e.g., OOM, model load failure)
DEFAULT_FALLBACK_PROMPT = "a 3D object, high quality, professional photo"


def generatePromptWithBlip(*, model_dir: Path, input_image: Path, cache_dir: Path) -> str:
    """Generate a caption/prompt using BLIP.

    Strictly local-only: requires the model to exist on disk at model_dir.

    Returns a fallback prompt if BLIP fails (e.g., due to memory constraints).
    """
    _debug_print(f"开始BLIP提示词生成: model_dir={model_dir}, input={input_image}")

    try:
        import torch
        from PIL import Image
        from transformers import BlipForConditionalGeneration, BlipProcessor
        _debug_print("BLIP依赖导入成功")
    except Exception as exc:
        _debug_print(f"BLIP依赖缺失: {exc}，使用回退提示词")
        return DEFAULT_FALLBACK_PROMPT

    if not model_dir.exists():
        _debug_print(f"BLIP模型目录不存在: {model_dir}，使用回退提示词")
        return DEFAULT_FALLBACK_PROMPT

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _debug_print(f"使用设备: {device}")

        _debug_print("加载BLIP处理器...")
        processor = BlipProcessor.from_pretrained(
            str(model_dir), local_files_only=True, cache_dir=str(cache_dir)
        )
        _debug_print("加载BLIP模型...")
        model = BlipForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, cache_dir=str(cache_dir)
        ).to(device)
        _debug_print("BLIP模型加载完成")
    except Exception as e:
        _debug_print(f"BLIP模型加载失败: {e}，使用回退提示词")
        return DEFAULT_FALLBACK_PROMPT

    try:
        _debug_print(f"打开输入图像: {input_image}")
        image_pil = Image.open(input_image).convert("RGB")
        _debug_print(f"图像尺寸: {image_pil.size}")

        _debug_print("开始推理...")
        inputs = processor(image_pil, return_tensors="pt").to(device)
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)
        _debug_print(f"原始caption: {caption}")

        # Light normalization to match existing DS3D behavior.
        caption = caption.replace("there is ", "")
        caption = caption.replace("close up", "photo")
        for d in ["black background", "white background"]:
            caption = caption.replace(d, "ground")

        final_prompt = f"{caption}, high quality"
        _debug_print(f"最终prompt: {final_prompt}")
        return final_prompt
    except Exception as e:
        _debug_print(f"BLIP推理失败: {e}，使用回退提示词")
        return DEFAULT_FALLBACK_PROMPT

