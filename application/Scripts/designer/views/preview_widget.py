from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QWidget


@dataclass(slots=True)
class CameraOrbitState:
    azimuthDeg: float = 0.0
    elevationDeg: float = 10.0
    distance: float = 2.5
    fovyDeg: float = 40.0

    def clamp(self) -> None:
        # Keep elevation in a friendly range.
        self.elevationDeg = max(-89.0, min(89.0, float(self.elevationDeg)))
        # Normalize azimuth to [-180, 180) for stable mapping.
        a = float(self.azimuthDeg)
        a = (a + 180.0) % 360.0 - 180.0
        self.azimuthDeg = a


class PreviewWidget(QWidget):
    """A lightweight preview widget.

    MVP: draw a background + a provided QImage frame.
    Rotation interaction is implemented via orbit camera state,
    emitted as a signal so the controller can update the displayed frame.

    Story 4.6: Supports wireframe overlay mode for mesh preview.
    """

    cameraChanged = pyqtSignal(object)  # CameraOrbitState
    interactionStateChanged = pyqtSignal(bool)  # isDragging
    sizeChanged = pyqtSignal(int, int)  # width, height

    # Wireframe overlay modes
    OVERLAY_NONE = "none"
    OVERLAY_WIREFRAME = "wireframe"
    OVERLAY_MIXED = "mixed"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._frame: Optional[QImage] = None
        self._wireframe_frame: Optional[QImage] = None
        self._scaled_frame_cache: Optional[QImage] = None
        self._scaled_wireframe_cache: Optional[QImage] = None
        self._scaled_frame_size: Tuple[int, int] = (0, 0)
        self._scaled_source_size: Tuple[int, int] = (0, 0)
        self._camera = CameraOrbitState()
        self._dragging = False
        self._last_pos: Optional[QPoint] = None
        self._overlay_mode = self.OVERLAY_NONE
        self._wireframe_color = QColor(255, 255, 255, 128)  # Semi-transparent white
        self._grid_enabled = True
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def cameraState(self) -> CameraOrbitState:
        return self._camera

    def setFrame(self, frame: Optional[QImage]) -> None:
        self._frame = frame
        self._scaled_frame_cache = None
        self.update()

    def setWireframeFrame(self, frame: Optional[QImage]) -> None:
        """Set wireframe frame for overlay mode (Story 4.6).

        Args:
            frame: Wireframe rendering as QImage.
        """
        self._wireframe_frame = frame
        self._scaled_wireframe_cache = None
        self.update()

    def setOverlayMode(self, mode: str) -> None:
        """Set wireframe overlay mode (Story 4.6).

        Args:
            mode: One of 'none', 'wireframe', or 'mixed'.
        """
        if mode not in (self.OVERLAY_NONE, self.OVERLAY_WIREFRAME, self.OVERLAY_MIXED):
            mode = self.OVERLAY_NONE
        if self._overlay_mode != mode:
            self._overlay_mode = mode
            self._scaled_frame_cache = None
            self._scaled_wireframe_cache = None
            self.update()

    def overlayMode(self) -> str:
        """Get current overlay mode."""
        return self._overlay_mode

    def setWireframeColor(self, color: QColor) -> None:
        """Set wireframe overlay color (Story 4.6).

        Args:
            color: Color for wireframe overlay.
        """
        self._wireframe_color = color
        self.update()

    def setGridEnabled(self, enabled: bool) -> None:
        """Enable or disable background grid.

        Args:
            enabled: Whether to show the background grid.
        """
        self._grid_enabled = enabled
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Background (simple radial-like gradient approximation).
        p.fillRect(self.rect(), Qt.GlobalColor.black)
        w = max(1, self.width())
        h = max(1, self.height())

        # Subtle grid for depth cue (optional).
        if self._grid_enabled:
            pen = QPen()
            pen.setColor(Qt.GlobalColor.darkGray)
            pen.setWidth(1)
            p.setPen(pen)
            step = 64
            for x in range(0, w, step):
                p.drawLine(x, 0, x, h)
            for y in range(0, h, step):
                p.drawLine(0, y, w, y)

        # Determine what to render based on overlay mode (Story 4.6)
        if self._overlay_mode == self.OVERLAY_WIREFRAME:
            # Pure wireframe mode
            self._drawFrame(p, self._wireframe_frame)
        elif self._overlay_mode == self.OVERLAY_MIXED:
            # Mixed mode: RGB frame with wireframe overlay
            self._drawFrame(p, self._frame)
            self._drawWireframeOverlay(p, self._wireframe_frame)
        else:
            # Default: RGB frame only
            self._drawFrame(p, self._frame)

        # Overlay: camera state (tiny, non-intrusive).
        p.setPen(Qt.GlobalColor.white)
        txt = (
            f"az={self._camera.azimuthDeg:.1f}°  "
            f"el={self._camera.elevationDeg:.1f}°  "
            f"r={self._camera.distance:.2f}"
        )
        p.drawText(12, 22, txt)

    def _drawFrame(self, p: QPainter, frame: Optional[QImage]) -> None:
        """Draw a frame with aspect ratio preservation.

        Args:
            p: QPainter instance.
            frame: QImage to draw.
        """
        if frame is None or frame.isNull():
            return

        target = self.rect()
        img = frame
        # Keep aspect ratio.
        scale = min(
            target.width() / max(1, img.width()),
            target.height() / max(1, img.height()),
        )
        tw = int(img.width() * scale)
        th = int(img.height() * scale)
        x0 = target.x() + (target.width() - tw) // 2
        y0 = target.y() + (target.height() - th) // 2

        cache_miss = (
            self._scaled_frame_cache is None
            or self._scaled_frame_size != (tw, th)
            or self._scaled_source_size != (img.width(), img.height())
        )
        if cache_miss:
            self._scaled_frame_cache = img.scaled(
                tw,
                th,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._scaled_frame_size = (tw, th)
            self._scaled_source_size = (img.width(), img.height())
        if self._scaled_frame_cache is not None:
            p.drawImage(x0, y0, self._scaled_frame_cache)

    def _drawWireframeOverlay(self, p: QPainter, frame: Optional[QImage]) -> None:
        """Draw wireframe frame as semi-transparent overlay (Story 4.6).

        Args:
            p: QPainter instance.
            frame: Wireframe QImage to draw as overlay.
        """
        if frame is None or frame.isNull():
            return

        target = self.rect()
        img = frame
        # Keep aspect ratio (same as main frame).
        scale = min(
            target.width() / max(1, img.width()),
            target.height() / max(1, img.height()),
        )
        tw = int(img.width() * scale)
        th = int(img.height() * scale)
        x0 = target.x() + (target.width() - tw) // 2
        y0 = target.y() + (target.height() - th) // 2

        # Scale wireframe frame
        cache_miss = (
            self._scaled_wireframe_cache is None
            or self._scaled_frame_size != (tw, th)
            or self._scaled_source_size != (img.width(), img.height())
        )
        if cache_miss:
            self._scaled_wireframe_cache = img.scaled(
                tw,
                th,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        if self._scaled_wireframe_cache is not None:
            # Draw with opacity using composition mode
            p.setOpacity(0.5)
            p.drawImage(x0, y0, self._scaled_wireframe_cache)
            p.setOpacity(1.0)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.RightButton:
            self._dragging = True
            self._last_pos = event.position().toPoint()
            self.interactionStateChanged.emit(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001
        if self._dragging and self._last_pos is not None:
            pos = event.position().toPoint()
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            self._last_pos = pos

            # Sensitivity tuned for discrete view selection.
            self._camera.azimuthDeg += dx * 0.5
            self._camera.elevationDeg += -dy * 0.35
            self._camera.clamp()
            self.cameraChanged.emit(self._camera)
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.RightButton and self._dragging:
            self._dragging = False
            self._last_pos = None
            self.interactionStateChanged.emit(False)
            self.cameraChanged.emit(self._camera)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: ANN001
        # Zoom in/out.
        delta = event.angleDelta().y()
        if delta == 0:
            return
        # Exponential zoom feels better.
        factor = math.exp(-delta / 1200.0)
        self._camera.distance = max(0.2, min(20.0, self._camera.distance * factor))
        self.cameraChanged.emit(self._camera)
        self.update()
        event.accept()

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        self._scaled_frame_cache = None
        self._scaled_wireframe_cache = None
        self.sizeChanged.emit(self.width(), self.height())
        super().resizeEvent(event)

