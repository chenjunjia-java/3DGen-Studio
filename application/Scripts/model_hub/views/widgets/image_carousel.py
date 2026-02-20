from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, QTimer, Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QGraphicsOpacityEffect,
    QLabel,
    QSizePolicy,
    QStackedLayout,
    QWidget,
)


class ImageCarouselWidget(QWidget):
    """A simple image carousel with fade transitions.

    - Accepts a list of image paths (Path objects)
    - Robust to empty lists and load failures (shows placeholder)
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("carousel")

        self._paths: list[Path] = []
        self._index = 0

        self._front = QLabel(self)
        self._back = QLabel(self)
        for lab in (self._front, self._back):
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lab.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            lab.setScaledContents(False)
            lab.setText("Loading...")

        self._front_effect = QGraphicsOpacityEffect(self._front)
        self._back_effect = QGraphicsOpacityEffect(self._back)
        self._front.setGraphicsEffect(self._front_effect)
        self._back.setGraphicsEffect(self._back_effect)
        self._front_effect.setOpacity(1.0)
        self._back_effect.setOpacity(0.0)

        layout = QStackedLayout(self)
        layout.setStackingMode(QStackedLayout.StackingMode.StackAll)
        layout.addWidget(self._back)
        layout.addWidget(self._front)
        self.setLayout(layout)

        self._timer = QTimer(self)
        self._timer.setInterval(2500)
        self._timer.timeout.connect(self._next)

        self._anim = QPropertyAnimation(self._back_effect, b"opacity", self)
        self._anim.setDuration(420)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._anim.finished.connect(self._swapLayers)

    def setImages(self, paths: list[Path]) -> None:
        self._paths = [p for p in paths if isinstance(p, Path)]
        self._index = 0
        if not self._paths:
            self._timer.stop()
            self._front.setText("Carousel images not found")
            self._front.setPixmap(QPixmap())
            self._back.setPixmap(QPixmap())
            self._back.setText("")
            self._front_effect.setOpacity(1.0)
            self._back_effect.setOpacity(0.0)
            return

        self._renderToLabel(self._front, self._paths[self._index])
        self._front_effect.setOpacity(1.0)
        self._back_effect.setOpacity(0.0)
        self._timer.start()

    def resizeEvent(self, event) -> None:  # noqa: ANN001 - Qt signature
        super().resizeEvent(event)
        # Re-render current images to fit new size.
        if self._paths:
            self._renderToLabel(self._front, self._paths[self._index])

    def _next(self) -> None:
        if not self._paths or self._anim.state() == QPropertyAnimation.State.Running:
            return

        next_index = (self._index + 1) % len(self._paths)
        self._renderToLabel(self._back, self._paths[next_index])
        self._back_effect.setOpacity(0.0)

        self._anim.stop()
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

        self._index = next_index

    def _swapLayers(self) -> None:
        # After fade-in completes: swap pixmaps/effects so front always shows current.
        self._front, self._back = self._back, self._front
        self._front_effect, self._back_effect = self._back_effect, self._front_effect
        self._front_effect.setOpacity(1.0)
        self._back_effect.setOpacity(0.0)

    def _renderToLabel(self, label: QLabel, path: Path) -> None:
        try:
            if not path.exists():
                raise FileNotFoundError(str(path))
            pix = QPixmap(str(path))
            if pix.isNull():
                raise ValueError(f"无法加载图片: {path.name}")
            target = label.size()
            scaled = pix.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            label.setPixmap(scaled)
            label.setText("")
        except Exception:
            label.setPixmap(QPixmap())
            label.setText("Image load failed")

