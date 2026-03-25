from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QFont
from PyQt6.QtWidgets import (
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class PreviewCard(QWidget):
    """预览图卡片组件，显示单个历史记录的预览信息。

    Features:
    - 缩略图显示
    - 输入图片名称
    - 生成日期时间
    - 悬停效果
    - 删除按钮
    - 点击选择

    Signals:
    - clicked: 卡片点击时发出
    - deleteRequested: 删除按钮点击时发出
    """

    # Signals
    clicked = pyqtSignal()
    deleteRequested = pyqtSignal()

    # Card size constants
    CARD_WIDTH = 180
    CARD_HEIGHT = 200
    THUMBNAIL_HEIGHT = 120

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._record_path: Optional[Path] = None
        self._is_selected = False
        self._is_hovering = False
        self._buildUi()

    def _buildUi(self) -> None:
        """构建 UI 布局。"""
        self.setFixedSize(self.CARD_WIDTH, self.CARD_HEIGHT)
        self.setObjectName("previewCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        # 应用基础样式
        self._applyStyle()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # 缩略图
        self._thumbnail = QLabel(self)
        self._thumbnail.setObjectName("cardThumbnail")
        self._thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumbnail.setFixedHeight(self.THUMBNAIL_HEIGHT)
        self._thumbnail.setStyleSheet("""
            QLabel#cardThumbnail {
                background-color: #2a2a2a;
                border-radius: 4px;
            }
        """)
        layout.addWidget(self._thumbnail, 1)

        # 信息区域
        info_widget = QWidget(self)
        info_layout = QVBoxLayout(info_widget)
        info_layout.setContentsMargins(0, 4, 0, 0)
        info_layout.setSpacing(2)

        # 名称标签
        self._name_label = QLabel(info_widget)
        self._name_label.setObjectName("cardNameLabel")
        name_font = QFont()
        name_font.setPointSize(10)
        name_font.setBold(True)
        self._name_label.setFont(name_font)
        self._name_label.setWordWrap(True)
        self._name_label.setStyleSheet("color: #fff;")
        info_layout.addWidget(self._name_label)

        # 日期标签
        self._date_label = QLabel(info_widget)
        self._date_label.setObjectName("cardDateLabel")
        date_font = QFont()
        date_font.setPointSize(9)
        self._date_label.setFont(date_font)
        self._date_label.setStyleSheet("color: #888;")
        info_layout.addWidget(self._date_label)

        layout.addWidget(info_widget, 0)

        # 删除按钮（悬停时显示）
        self._delete_btn = QPushButton("×", self)
        self._delete_btn.setObjectName("cardDeleteButton")
        self._delete_btn.setFixedSize(24, 24)
        self._delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._delete_btn.setVisible(False)
        self._delete_btn.clicked.connect(self._onDeleteClicked)
        self._delete_btn.setStyleSheet("""
            QPushButton#cardDeleteButton {
                background-color: rgba(244, 67, 54, 180);
                color: white;
                border: none;
                border-radius: 12px;
                font-size: 16px;
                font-weight: bold;
            }
            QPushButton#cardDeleteButton:hover {
                background-color: rgba(244, 67, 54, 255);
            }
        """)

        # 定位删除按钮到右上角
        self._delete_btn.move(self.CARD_WIDTH - 32, 8)

    def _applyStyle(self) -> None:
        """应用卡片样式。"""
        selected = "true" if self._is_selected else "false"
        self.setStyleSheet(f"""
            QWidget#previewCard {{
                background-color: #3a3a3a;
                border: 2px solid {"#4CAF50" if self._is_selected else "#555"};
                border-radius: 8px;
            }}
            QWidget#previewCard:hover {{
                background-color: #4a4a4a;
                border-color: {"#4CAF50" if self._is_selected else "#777"};
            }}
        """)

    def enterEvent(self, event) -> None:
        """鼠标进入事件。"""
        self._is_hovering = True
        self._delete_btn.setVisible(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """鼠标离开事件。"""
        self._is_hovering = False
        self._delete_btn.setVisible(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        """鼠标点击事件。"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def _onDeleteClicked(self) -> None:
        """删除按钮点击处理。"""
        self.deleteRequested.emit()

    def setRecordPath(self, path: Path) -> None:
        """设置历史记录路径。"""
        self._record_path = path

    def recordPath(self) -> Optional[Path]:
        """获取历史记录路径。"""
        return self._record_path

    def setThumbnail(self, image_path: Optional[Path]) -> None:
        """设置缩略图。"""
        if image_path and image_path.exists():
            pixmap = QPixmap(str(image_path))
            if not pixmap.isNull():
                # 缩放保持比例
                scaled = pixmap.scaled(
                    self._thumbnail.size(),
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation
                )
                self._thumbnail.setPixmap(scaled)
                return

        # 默认显示占位图标
        self._thumbnail.setText("📷")
        self._thumbnail.setStyleSheet("""
            QLabel#cardThumbnail {
                background-color: #2a2a2a;
                border-radius: 4px;
                font-size: 32px;
            }
        """)

    def setInputImageName(self, name: str) -> None:
        """设置输入图片名称。"""
        self._name_label.setText(name or "未命名")

    def setCreatedAt(self, date_time: str) -> None:
        """设置生成日期时间。"""
        self._date_label.setText(date_time or "--:--")

    def setSelected(self, selected: bool) -> None:
        """设置选中状态。"""
        self._is_selected = selected
        self._applyStyle()

    def isSelected(self) -> bool:
        """获取选中状态。"""
        return self._is_selected
