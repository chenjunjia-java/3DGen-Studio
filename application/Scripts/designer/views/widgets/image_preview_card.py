from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class ImagePreviewCard(QFrame):
    clicked = pyqtSignal()
    fileDropped = pyqtSignal(object)  # Path

    def __init__(
        self,
        *,
        title: str,
        parent: Optional[QWidget] = None,
        actionText: str = "",
    ) -> None:
        super().__init__(parent)
        self.setObjectName("imagePreviewCard")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAcceptDrops(True)

        self._interaction_enabled = True
        self._busy = False
        self._pixmap: Optional[QPixmap] = None
        self._image_path: Optional[Path] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)

        self._title = QLabel(str(title or ""), self)
        self._title.setObjectName("imagePreviewTitle")
        header.addWidget(self._title, 1)

        self._action_btn = QToolButton(self)
        self._action_btn.setObjectName("imagePreviewAction")
        self._action_btn.setText(str(actionText or ""))
        self._action_btn.setVisible(bool(actionText))
        self._action_btn.clicked.connect(self.clicked.emit)
        header.addWidget(self._action_btn, 0, Qt.AlignmentFlag.AlignRight)

        root.addLayout(header)

        self._stack = QStackedLayout()
        self._stack.setContentsMargins(0, 0, 0, 0)

        # 0: placeholder
        ph = QLabel("未选择图片", self)
        ph.setObjectName("imagePreviewPlaceholder")
        ph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ph.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._stack.addWidget(ph)

        # 1: busy
        busy = QWidget(self)
        busy.setObjectName("imagePreviewBusy")
        busy_lay = QVBoxLayout(busy)
        busy_lay.setContentsMargins(8, 8, 8, 8)
        busy_lay.setSpacing(8)
        self._busy_bar = QProgressBar(busy)
        self._busy_bar.setObjectName("imagePreviewBusyBar")
        self._busy_bar.setRange(0, 0)  # indeterminate
        self._busy_text = QLabel("处理中…", busy)
        self._busy_text.setObjectName("imagePreviewBusyText")
        self._busy_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        busy_lay.addStretch(1)
        busy_lay.addWidget(self._busy_bar)
        busy_lay.addWidget(self._busy_text)
        busy_lay.addStretch(1)
        self._stack.addWidget(busy)

        # 2: image
        self._img = QLabel("", self)
        self._img.setObjectName("imagePreviewImage")
        self._img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._img.setMinimumHeight(110)
        self._stack.addWidget(self._img)

        root.addLayout(self._stack, 1)

        self._stack.setCurrentIndex(0)

    def setActionText(self, text: str) -> None:
        t = str(text or "")
        self._action_btn.setText(t)
        self._action_btn.setVisible(bool(t))

    def setInteractionEnabled(self, enabled: bool) -> None:
        self._interaction_enabled = bool(enabled)
        self._action_btn.setEnabled(self._interaction_enabled and (not self._busy))

    def setBusy(self, busy: bool, message: str = "处理中…") -> None:
        self._busy = bool(busy)
        self._busy_text.setText(str(message or "处理中…"))
        self._action_btn.setEnabled(self._interaction_enabled and (not self._busy))
        if self._busy:
            self._stack.setCurrentIndex(1)
        else:
            self._syncStack()

    def isBusy(self) -> bool:
        return bool(self._busy)

    def hasImage(self) -> bool:
        return self._pixmap is not None

    def imagePath(self) -> Optional[Path]:
        return self._image_path

    def setImagePath(self, path: Optional[Path]) -> None:
        self._image_path = Path(path) if path else None
        self._pixmap = None
        if self._image_path and self._image_path.exists():
            pm = QPixmap(str(self._image_path))
            if not pm.isNull():
                self._pixmap = pm
        self._updateScaledPixmap()
        self._syncStack()

    def clearImage(self) -> None:
        self.setImagePath(None)

    def setPlaceholderText(self, text: str) -> None:
        w = self._stack.widget(0)
        if isinstance(w, QLabel):
            w.setText(str(text or ""))

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._interaction_enabled
            and (not self._busy)
        ):
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def dragEnterEvent(self, event) -> None:  # noqa: ANN001
        if not self._interaction_enabled or self._busy:
            event.ignore()
            return
        md = event.mimeData()
        if md is not None and md.hasUrls():
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: ANN001
        if not self._interaction_enabled or self._busy:
            event.ignore()
            return
        md = event.mimeData()
        if md is None or not md.hasUrls():
            event.ignore()
            return
        for url in md.urls():
            try:
                p = Path(url.toLocalFile())
            except Exception:
                continue
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                self.fileDropped.emit(p)
                event.acceptProposedAction()
                return
        event.ignore()

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        self._updateScaledPixmap()

    def _syncStack(self) -> None:
        if self._busy:
            self._stack.setCurrentIndex(1)
            return
        if self._pixmap is not None:
            self._stack.setCurrentIndex(2)
            return
        self._stack.setCurrentIndex(0)

    def _updateScaledPixmap(self) -> None:
        if self._pixmap is None:
            self._img.setPixmap(QPixmap())
            return
        target = self._img.size()
        if target.width() <= 1 or target.height() <= 1:
            return
        pm = self._pixmap.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._img.setPixmap(pm)

