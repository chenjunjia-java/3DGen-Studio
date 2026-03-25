"""Image padding utilities for handling non-square input images.

This module provides functions to:
1. Pad foreground (RGBA) to square with background color fill
2. Process preview frames: composite foreground onto light gray background at preview window size
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

# Import unified debug utility
try:
    from ds3d_api.debug_utils import create_debug_print
    _debug_print = create_debug_print("pad_utils")
except ImportError:
    def _debug_print(msg: str) -> None:
        print(f"[DEBUG pad_utils] {msg}", file=sys.stderr, flush=True)


# Default square size for the algorithm
DEFAULT_SQUARE_SIZE = 512

# Default colors
WHITE_COLOR = (255, 255, 255)
LIGHT_GRAY_COLOR = (200, 200, 200)


@dataclass(frozen=True, slots=True)
class PaddingMeta:
    """Metadata for padding operations."""
    originalWidth: int
    originalHeight: int
    squareSize: int
    padTop: int
    padBottom: int
    padLeft: int
    padRight: int

    def toDict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "originalWidth": self.originalWidth,
            "originalHeight": self.originalHeight,
            "squareSize": self.squareSize,
            "padTop": self.padTop,
            "padBottom": self.padBottom,
            "padLeft": self.padLeft,
            "padRight": self.padRight,
        }

    @staticmethod
    def fromDict(data: dict) -> "PaddingMeta":
        """Create from dictionary."""
        return PaddingMeta(
            originalWidth=int(data["originalWidth"]),
            originalHeight=int(data["originalHeight"]),
            squareSize=int(data["squareSize"]),
            padTop=int(data["padTop"]),
            padBottom=int(data["padBottom"]),
            padLeft=int(data["padLeft"]),
            padRight=int(data["padRight"]),
        )

    def save(self, path: Path) -> None:
        """Save metadata to JSON file."""
        path.write_text(json.dumps(self.toDict(), indent=2), encoding="utf-8")
        _debug_print(f"Saved padding metadata to {path}")

    @staticmethod
    def load(path: Path) -> "PaddingMeta | None":
        """Load metadata from JSON file. Returns None if file doesn't exist."""
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return PaddingMeta.fromDict(data)
        except Exception as e:
            _debug_print(f"Failed to load padding metadata: {e}")
            return None


def calculatePadding(
    width: int,
    height: int,
    squareSize: int = DEFAULT_SQUARE_SIZE,
) -> PaddingMeta:
    """Calculate padding parameters to fit an image into a square.

    The image will be scaled to fit within the square while preserving aspect ratio,
    then centered with padding around it.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")

    # Calculate the scale to fit the image within the square
    scale = min(squareSize / width, squareSize / height)
    newWidth = int(width * scale)
    newHeight = int(height * scale)

    # Calculate padding to center the image
    padLeft = (squareSize - newWidth) // 2
    padRight = squareSize - newWidth - padLeft
    padTop = (squareSize - newHeight) // 2
    padBottom = squareSize - newHeight - padTop

    meta = PaddingMeta(
        originalWidth=width,
        originalHeight=height,
        squareSize=squareSize,
        padTop=padTop,
        padBottom=padBottom,
        padLeft=padLeft,
        padRight=padRight,
    )
    _debug_print(f"Calculated padding for {width}x{height} -> {squareSize}x{squareSize}: "
                 f"scale={scale:.4f}, resized={newWidth}x{newHeight}, "
                 f"padding=(top={padTop}, bottom={padBottom}, left={padLeft}, right={padRight})")
    return meta


def padForegroundToSquare(
    foreground: np.ndarray | Image.Image,
    squareSize: int = DEFAULT_SQUARE_SIZE,
    backgroundColor: Tuple[int, ...] = WHITE_COLOR,
) -> Tuple[np.ndarray, PaddingMeta]:
    """Pad a foreground RGBA image to a square with background color fill.

    The foreground is scaled to fit within the square while preserving aspect ratio,
    then centered on a background-colored canvas.

    Args:
        foreground: RGBA foreground image as numpy array (H, W, 4) or PIL Image
        squareSize: Target square size
        backgroundColor: RGB color tuple for background fill (default: white)

    Returns:
        Tuple of (padded_rgb_image, padding_metadata)
    """
    # Convert PIL to numpy if needed
    if isinstance(foreground, Image.Image):
        foreground = np.array(foreground)

    if foreground.ndim != 3 or foreground.shape[2] != 4:
        raise ValueError(f"Expected RGBA image (H, W, 4), got shape {foreground.shape}")

    height, width = foreground.shape[0], foreground.shape[1]

    # Calculate padding
    meta = calculatePadding(width, height, squareSize)

    # Check if already square and correct size
    if width == squareSize and height == squareSize:
        _debug_print(f"Image is already {squareSize}x{squareSize}, no padding needed")
        # Convert RGBA to RGB with background composite
        rgb = _compositeRgbaToRgb(foreground, backgroundColor)
        return rgb, meta

    # Calculate scale and new dimensions
    scale = min(squareSize / width, squareSize / height)
    newWidth = int(width * scale)
    newHeight = int(height * scale)

    # Resize foreground using PIL for high-quality scaling
    pilForeground = Image.fromarray(foreground, mode="RGBA")
    pilResized = pilForeground.resize((newWidth, newHeight), Image.Resampling.LANCZOS)
    resizedRgba = np.array(pilResized)

    # Create RGB canvas with background color
    padded = np.full((squareSize, squareSize, 3), backgroundColor, dtype=np.uint8)

    # Place the resized foreground on the canvas using alpha blending
    y1, y2 = meta.padTop, meta.padTop + newHeight
    x1, x2 = meta.padLeft, meta.padLeft + newWidth

    # Extract RGB and alpha from resized foreground
    fgRgb = resizedRgba[:, :, :3]
    fgAlpha = resizedRgba[:, :, 3:4].astype(np.float32) / 255.0

    # Alpha composite: result = fg * alpha + bg * (1 - alpha)
    bgRegion = padded[y1:y2, x1:x2].astype(np.float32)
    composited = (fgRgb.astype(np.float32) * fgAlpha + bgRegion * (1.0 - fgAlpha))
    padded[y1:y2, x1:x2] = np.clip(composited, 0, 255).astype(np.uint8)

    _debug_print(f"Padded foreground from {width}x{height} to {squareSize}x{squareSize}")
    return padded, meta


def padForegroundToSquareFile(
    inputPath: Path,
    outputPath: Path,
    squareSize: int = DEFAULT_SQUARE_SIZE,
    backgroundColor: Tuple[int, ...] = WHITE_COLOR,
) -> Tuple[Path, PaddingMeta]:
    """Load a foreground RGBA image, pad to square with background color, and save.

    Args:
        inputPath: Path to input RGBA image file
        outputPath: Path to save the padded RGB image
        squareSize: Target square size
        backgroundColor: RGB color tuple for background fill (default: white)

    Returns:
        Tuple of (output_path, padding_metadata)
    """
    _debug_print(f"Loading foreground from {inputPath}")
    foreground = Image.open(inputPath).convert("RGBA")
    foregroundArray = np.array(foreground)

    padded, meta = padForegroundToSquare(foregroundArray, squareSize, backgroundColor)

    # Save the padded image as RGB
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    pilPadded = Image.fromarray(padded, mode="RGB")
    pilPadded.save(outputPath)
    _debug_print(f"Saved padded foreground to {outputPath}")

    return outputPath, meta


def processPreviewFrame(
    renderedFrame: np.ndarray | Image.Image,
    previewWidth: int,
    previewHeight: int,
) -> np.ndarray:
    """Process a rendered frame for preview display.

    Simply resizes the rendered frame to the preview window dimensions.

    Args:
        renderedFrame: Rendered RGB frame from algorithm
        previewWidth: Target preview window width
        previewHeight: Target preview window height

    Returns:
        Resized RGB frame at preview window dimensions
    """
    # Convert PIL to numpy if needed
    if isinstance(renderedFrame, Image.Image):
        renderedFrame = np.array(renderedFrame)

    renderHeight, renderWidth = renderedFrame.shape[:2]

    # Simple resize
    pilFrame = Image.fromarray(renderedFrame, mode="RGB")
    resized = pilFrame.resize((previewWidth, previewHeight), Image.Resampling.LANCZOS)

    _debug_print(f"Processed preview frame: {renderWidth}x{renderHeight} -> {previewWidth}x{previewHeight}")
    return np.array(resized)


def _compositeRgbaToRgb(rgba: np.ndarray, backgroundColor: Tuple[int, ...]) -> np.ndarray:
    """Composite RGBA image onto a solid background color to produce RGB.

    Args:
        rgba: RGBA image as numpy array (H, W, 4)
        backgroundColor: RGB color tuple

    Returns:
        RGB image as numpy array (H, W, 3)
    """
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0

    bg = np.array(backgroundColor, dtype=np.float32).reshape(1, 1, 3)
    composited = rgb * alpha + bg * (1.0 - alpha)

    return np.clip(composited, 0, 255).astype(np.uint8)


def isSquareImage(width: int, height: int) -> bool:
    """Check if image dimensions are square."""
    return width == height


def needsPadding(width: int, height: int, squareSize: int = DEFAULT_SQUARE_SIZE) -> bool:
    """Check if an image needs padding (not already the target square size)."""
    return width != squareSize or height != squareSize


# Legacy function names for backward compatibility
def padToSquare(
    image: np.ndarray | Image.Image,
    squareSize: int = DEFAULT_SQUARE_SIZE,
    fillColor: Tuple[int, ...] | None = None,
) -> Tuple[np.ndarray, PaddingMeta]:
    """Legacy function: Pad an image to a square size.

    For RGBA foreground images, use padForegroundToSquare instead.
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    # If RGBA, use the new foreground padding
    if image.ndim == 3 and image.shape[2] == 4:
        bgColor = fillColor[:3] if fillColor and len(fillColor) >= 3 else WHITE_COLOR
        return padForegroundToSquare(image, squareSize, bgColor)

    # For non-RGBA images, use simple padding
    height, width = image.shape[0], image.shape[1]
    meta = calculatePadding(width, height, squareSize)

    if width == squareSize and height == squareSize:
        return image.copy(), meta

    # Determine fill color
    if fillColor is None:
        if image.ndim == 3:
            fillColor = (0,) * image.shape[2]
        else:
            fillColor = (0,)

    # Resize and pad
    scale = min(squareSize / width, squareSize / height)
    newWidth = int(width * scale)
    newHeight = int(height * scale)

    pilImage = Image.fromarray(image)
    pilResized = pilImage.resize((newWidth, newHeight), Image.Resampling.LANCZOS)
    resized = np.array(pilResized)

    if image.ndim == 3:
        padded = np.full((squareSize, squareSize, image.shape[2]), fillColor, dtype=image.dtype)
    else:
        padded = np.full((squareSize, squareSize), fillColor, dtype=image.dtype)

    padded[meta.padTop:meta.padTop + newHeight, meta.padLeft:meta.padLeft + newWidth] = resized

    return padded, meta


def padToSquareFile(
    inputPath: Path,
    outputPath: Path,
    squareSize: int = DEFAULT_SQUARE_SIZE,
    fillColor: Tuple[int, ...] | None = None,
) -> Tuple[Path, PaddingMeta]:
    """Legacy function: Load an image file, pad to square, and save."""
    image = Image.open(inputPath)
    imageArray = np.array(image)

    padded, meta = padToSquare(imageArray, squareSize, fillColor)

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    pilPadded = Image.fromarray(padded)
    pilPadded.save(outputPath)

    return outputPath, meta


def unpadToOriginal(
    image: np.ndarray | Image.Image,
    meta: PaddingMeta,
    targetWidth: int | None = None,
    targetHeight: int | None = None,
) -> np.ndarray:
    """Legacy function: Simple resize to target dimensions."""
    return processPreviewFrame(
        renderedFrame=image,
        previewWidth=targetWidth or meta.originalWidth,
        previewHeight=targetHeight or meta.originalHeight,
    )


def unpadToOriginalFile(
    inputPath: Path,
    outputPath: Path,
    meta: PaddingMeta,
) -> Path:
    """Legacy function: Load a padded image file, unpad, and save."""
    image = Image.open(inputPath)
    unpadded = unpadToOriginal(image, meta)

    outputPath.parent.mkdir(parents=True, exist_ok=True)
    pilUnpadded = Image.fromarray(unpadded)
    pilUnpadded.save(outputPath)

    return outputPath
