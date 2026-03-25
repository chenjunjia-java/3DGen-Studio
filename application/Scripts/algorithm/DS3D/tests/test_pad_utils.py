"""Tests for the pad_utils module."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ds3d_api.preprocess.pad_utils import (
    DEFAULT_SQUARE_SIZE,
    PaddingMeta,
    calculatePadding,
    isSquareImage,
    needsPadding,
    padToSquare,
    padToSquareFile,
    unpadToOriginal,
    unpadToOriginalFile,
)


class TestPaddingMeta:
    """Tests for PaddingMeta dataclass."""

    def test_to_dict_and_from_dict(self) -> None:
        meta = PaddingMeta(
            originalWidth=800,
            originalHeight=600,
            squareSize=512,
            padTop=56,
            padBottom=56,
            padLeft=0,
            padRight=0,
        )
        d = meta.toDict()
        assert d["originalWidth"] == 800
        assert d["originalHeight"] == 600

        restored = PaddingMeta.fromDict(d)
        assert restored.originalWidth == 800
        assert restored.originalHeight == 600
        assert restored.padTop == 56

    def test_save_and_load(self) -> None:
        meta = PaddingMeta(
            originalWidth=640,
            originalHeight=480,
            squareSize=512,
            padTop=0,
            padBottom=0,
            padLeft=64,
            padRight=64,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "padding_meta.json"
            meta.save(path)
            assert path.exists()

            loaded = PaddingMeta.load(path)
            assert loaded is not None
            assert loaded.originalWidth == 640
            assert loaded.originalHeight == 480

    def test_load_nonexistent_file(self) -> None:
        result = PaddingMeta.load(Path("/nonexistent/path/meta.json"))
        assert result is None


class TestCalculatePadding:
    """Tests for calculatePadding function."""

    def test_landscape_image(self) -> None:
        # 800x600 landscape -> 512x512
        meta = calculatePadding(800, 600, 512)
        assert meta.originalWidth == 800
        assert meta.originalHeight == 600
        assert meta.squareSize == 512
        # Should have vertical padding (letterboxing)
        assert meta.padTop > 0 or meta.padBottom > 0

    def test_portrait_image(self) -> None:
        # 600x800 portrait -> 512x512
        meta = calculatePadding(600, 800, 512)
        assert meta.originalWidth == 600
        assert meta.originalHeight == 800
        # Should have horizontal padding (pillarboxing)
        assert meta.padLeft > 0 or meta.padRight > 0

    def test_already_square(self) -> None:
        # 512x512 -> 512x512
        meta = calculatePadding(512, 512, 512)
        assert meta.padTop == 0
        assert meta.padBottom == 0
        assert meta.padLeft == 0
        assert meta.padRight == 0

    def test_small_square(self) -> None:
        # 128x128 -> 512x512
        meta = calculatePadding(128, 128, 512)
        assert meta.padTop == 0
        assert meta.padBottom == 0
        assert meta.padLeft == 0
        assert meta.padRight == 0


class TestPadToSquare:
    """Tests for padToSquare function."""

    def test_pad_rgb_image(self) -> None:
        # Create a 400x300 RGB image
        img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        padded, meta = padToSquare(img, 512)
        assert padded.shape == (512, 512, 3)
        assert meta.originalWidth == 400
        assert meta.originalHeight == 300

    def test_pad_rgba_image(self) -> None:
        # Create a 400x300 RGBA image
        img = np.random.randint(0, 255, (300, 400, 4), dtype=np.uint8)
        padded, meta = padToSquare(img, 512, fillColor=(255, 255, 255))
        # RGBA foreground composited onto background returns RGB
        assert padded.shape == (512, 512, 3)

    def test_pad_grayscale_image(self) -> None:
        # Create a 400x300 grayscale image
        img = np.random.randint(0, 255, (300, 400), dtype=np.uint8)
        padded, meta = padToSquare(img, 512)
        assert padded.shape == (512, 512)

    def test_pad_pil_image(self) -> None:
        # Test with PIL Image input
        pil_img = Image.new("RGB", (400, 300), color=(255, 0, 0))
        padded, meta = padToSquare(pil_img, 512)
        assert padded.shape == (512, 512, 3)

    def test_already_square_no_change(self) -> None:
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        padded, meta = padToSquare(img, 512)
        assert padded.shape == (512, 512, 3)


class TestUnpadToOriginal:
    """Tests for unpadToOriginal function."""

    def test_unpad_rgb_image(self) -> None:
        # Create original image
        original = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        padded, meta = padToSquare(original, 512)

        # Unpad
        restored = unpadToOriginal(padded, meta)
        assert restored.shape == (300, 400, 3)

    def test_unpad_rgba_image(self) -> None:
        # Create original RGBA image
        original = np.random.randint(0, 255, (300, 400, 4), dtype=np.uint8)
        padded, meta = padToSquare(original, 512, fillColor=(255, 255, 255))

        # Unpad (processPreviewFrame returns RGB with light gray background)
        restored = unpadToOriginal(padded, meta)
        assert restored.shape == (300, 400, 3)  # RGB output

    def test_unpad_pil_image(self) -> None:
        # Test with PIL Image input
        original = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        padded, meta = padToSquare(original, 512)

        pil_padded = Image.fromarray(padded)
        restored = unpadToOriginal(pil_padded, meta)
        assert restored.shape == (300, 400, 3)

    def test_unpad_from_larger_render_size(self) -> None:
        # Original: 400x300, padded to 512x512
        original = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        padded_512, meta = padToSquare(original, 512)

        # Simulate rendering at 1024x1024 (2x scale)
        pil_padded = Image.fromarray(padded_512)
        render_1024 = np.array(pil_padded.resize((1024, 1024), Image.Resampling.LANCZOS))

        # Unpad from 1024x1024 render to original 400x300
        restored = unpadToOriginal(render_1024, meta)
        assert restored.shape == (300, 400, 3)

    def test_unpad_from_arbitrary_render_size(self) -> None:
        # Original: 800x600, padded to 512x512
        original = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
        padded, meta = padToSquare(original, 512)

        # Simulate rendering at 2548x2548 (large render)
        pil_padded = Image.fromarray(padded)
        render_large = np.array(pil_padded.resize((2548, 2548), Image.Resampling.LANCZOS))

        # Unpad to original 800x600
        restored = unpadToOriginal(render_large, meta)
        assert restored.shape == (600, 800, 3)

    def test_unpad_with_custom_target_size(self) -> None:
        # Original: 400x300, padded to 512x512
        original = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        padded, meta = padToSquare(original, 512)

        # Unpad to custom target size 200x150
        restored = unpadToOriginal(padded, meta, targetWidth=200, targetHeight=150)
        assert restored.shape == (150, 200, 3)

    def test_unpad_square_image_no_padding(self) -> None:
        # Square image that doesn't need padding
        original = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        padded, meta = padToSquare(original, 512)

        # Unpad should return same size
        restored = unpadToOriginal(padded, meta)
        assert restored.shape == (512, 512, 3)


class TestFileOperations:
    """Tests for file-based operations."""

    def test_pad_to_square_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test image
            input_path = Path(tmpdir) / "input.png"
            output_path = Path(tmpdir) / "output.png"

            img = Image.new("RGBA", (400, 300), color=(255, 0, 0, 255))
            img.save(input_path)

            result_path, meta = padToSquareFile(input_path, output_path, 512)

            assert result_path == output_path
            assert output_path.exists()
            assert meta.originalWidth == 400
            assert meta.originalHeight == 300

            # Verify output dimensions
            with Image.open(output_path) as out_img:
                assert out_img.size == (512, 512)

    def test_unpad_to_original_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and pad test image
            input_path = Path(tmpdir) / "input.png"
            padded_path = Path(tmpdir) / "padded.png"
            unpadded_path = Path(tmpdir) / "unpadded.png"

            img = Image.new("RGBA", (400, 300), color=(255, 0, 0, 255))
            img.save(input_path)

            _, meta = padToSquareFile(input_path, padded_path, 512)
            result_path = unpadToOriginalFile(padded_path, unpadded_path, meta)

            assert result_path == unpadded_path
            assert unpadded_path.exists()

            # Verify output dimensions
            with Image.open(unpadded_path) as out_img:
                assert out_img.size == (400, 300)


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_is_square_image(self) -> None:
        assert isSquareImage(512, 512) is True
        assert isSquareImage(256, 256) is True
        assert isSquareImage(800, 600) is False
        assert isSquareImage(600, 800) is False

    def test_needs_padding(self) -> None:
        assert needsPadding(512, 512, 512) is False
        assert needsPadding(256, 256, 512) is True  # Different size
        assert needsPadding(800, 600, 512) is True  # Different aspect ratio
        assert needsPadding(512, 512, 256) is True  # Different target size
