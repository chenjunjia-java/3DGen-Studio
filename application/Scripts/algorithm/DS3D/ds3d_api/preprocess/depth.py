from __future__ import annotations

from pathlib import Path


def generateDepth(*, input_image: Path, output_path: Path) -> Path | None:
    """Generate a depth map for an image.

    This is a lightweight placeholder: it converts the image to grayscale and
    writes it as a pseudo-depth image. Replace with MiDaS or other depth model
    for real depth prediction.
    """
    try:
        from PIL import Image
    except Exception:
        return None

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(input_image).convert("L")
        img.save(output_path)
        return output_path
    except Exception:
        return None

