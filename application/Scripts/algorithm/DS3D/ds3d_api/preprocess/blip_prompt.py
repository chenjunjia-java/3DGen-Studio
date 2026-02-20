from __future__ import annotations

from pathlib import Path


def generatePromptWithBlip(*, model_dir: Path, input_image: Path, cache_dir: Path) -> str | None:
    """Generate a caption/prompt using BLIP.

    Strictly local-only: requires the model to exist on disk at model_dir.
    """
    try:
        import torch
        from PIL import Image
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except Exception as exc:
        raise RuntimeError(f"BLIP 依赖缺失：{exc}") from exc

    if not model_dir.exists():
        raise FileNotFoundError(f"BLIP 本地模型目录不存在：{model_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = BlipProcessor.from_pretrained(
        str(model_dir), local_files_only=True, cache_dir=str(cache_dir)
    )
    model = BlipForConditionalGeneration.from_pretrained(
        str(model_dir), local_files_only=True, cache_dir=str(cache_dir)
    ).to(device)

    image_pil = Image.open(input_image).convert("RGB")
    inputs = processor(image_pil, return_tensors="pt").to(device)
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    # Light normalization to match existing DS3D behavior.
    caption = caption.replace("there is ", "")
    caption = caption.replace("close up", "photo")
    for d in ["black background", "white background"]:
        caption = caption.replace(d, "ground")
    return f"{caption}, high quality"

