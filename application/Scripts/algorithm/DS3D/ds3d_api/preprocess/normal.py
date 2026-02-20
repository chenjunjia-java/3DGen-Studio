from __future__ import annotations

from pathlib import Path


def generateNormalFromDepth(*, depth_path: Path, output_path: Path) -> Path | None:
    """Generate a normal map from a depth image (placeholder).

    Computes image gradients and converts them into an RGB normal-like map.
    """
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return None

    try:
        depth_img = Image.open(depth_path).convert("L")
        depth = np.asarray(depth_img).astype(np.float32) / 255.0
        gy, gx = np.gradient(depth)

        # The pseudo-depth may have very small gradients (often producing an almost-solid blue normal).
        # Boost gradients adaptively so edges become visible in the preview.
        mag = np.sqrt(gx * gx + gy * gy)
        p = float(np.percentile(mag, 95.0)) if mag.size else 0.0
        # If gradients are tiny, use a large strength; otherwise keep it modest.
        strength = 10.0
        if p > 1e-6:
            strength = max(2.0, min(50.0, 0.25 / p))

        nx = -gx * strength
        ny = -gy * strength
        nz = np.ones_like(depth)
        n = np.stack([nx, ny, nz], axis=-1)
        norm = np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
        n = n / norm
        rgb = ((n * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(output_path)
        return output_path
    except Exception:
        return None

