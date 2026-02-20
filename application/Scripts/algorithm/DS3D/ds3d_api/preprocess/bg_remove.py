from __future__ import annotations

from pathlib import Path


_WHITE_1X1_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x00\x00\x00\x00:~\x9bU\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02"
    b"\x00\x01\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
)


def removeBackground(
    *,
    input_image: Path,
    rgba_output_path: Path,
    mask_output_path: Path,
    enable: bool = True,
) -> tuple[Path, Path]:
    """Lightweight background removal to produce RGBA + mask.

    Notes:
    - This is NOT a production-quality matting solution; it is a deterministic,
      dependency-light placeholder suitable for UI preview and pipeline wiring.
    - When enable=False, the mask defaults to the input alpha channel if present,
      otherwise full-white (opaque).
    """
    rgba_output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import numpy as np
        from PIL import Image, ImageFilter
    except Exception:
        # Fallback: keep RGBA as-is (best-effort) and emit a tiny dummy mask.
        try:
            rgba_output_path.write_bytes(input_image.read_bytes())
        except Exception:
            pass
        try:
            mask_output_path.write_bytes(_WHITE_1X1_PNG)
        except Exception:
            pass
        return rgba_output_path, mask_output_path

    img = Image.open(input_image)
    rgba = img.convert("RGBA")

    arr = np.asarray(rgba).astype(np.int16)  # HxWx4
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= 0 or w <= 0:
        rgba.save(rgba_output_path)
        Image.new("L", (1, 1), 255).save(mask_output_path)
        return rgba_output_path, mask_output_path

    if not enable:
        # If the original has alpha, use it. Otherwise, full opaque.
        alpha = arr[:, :, 3].astype(np.uint8)
        if img.mode not in {"RGBA", "LA"}:
            alpha = np.full((h, w), 255, dtype=np.uint8)
        mask_img = Image.fromarray(alpha, mode="L")
        mask_img.save(mask_output_path)
        rgba.save(rgba_output_path)
        return rgba_output_path, mask_output_path

    # Estimate background color from border pixels.
    top = arr[0, :, :3]
    bottom = arr[-1, :, :3]
    left = arr[:, 0, :3]
    right = arr[:, -1, :3]
    border = np.concatenate([top, bottom, left, right], axis=0).astype(np.float32)
    bg = border.mean(axis=0)  # (3,)

    rgb = arr[:, :, :3].astype(np.float32)
    diff = rgb - bg[None, None, :]
    dist = np.sqrt((diff * diff).sum(axis=2))  # HxW

    # Adaptive threshold: keep it stable across different images.
    base = float(np.percentile(dist, 75.0))
    thr = max(20.0, min(80.0, base))

    mask = (dist > thr).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L")
    # Soften edges a bit for nicer previews.
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=1.2))
    mask_img.save(mask_output_path)

    # Apply alpha.
    rgba_arr = np.asarray(rgba).copy()
    rgba_arr[:, :, 3] = np.asarray(mask_img)
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_output_path)
    return rgba_output_path, mask_output_path

