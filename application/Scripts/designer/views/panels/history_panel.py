from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from designer.views.widgets.preview_card import PreviewCard


class HistoryPanel(QWidget):
    """历史资源面板，显示用户生成的模型预览图历史记录。

    Features:
    - 标题栏「历史记录」
    - 网格布局显示预览图卡片
    - 空状态提示
    - 清空全部按钮
    - 点击加载训练参数
    - 删除历史记录

    Signals:
    - historySelected: 点击历史记录时发出 (record_path: Path)
    - historyDeleted: 删除历史记录时发出 (record_path: Path)
    - clearAllRequested: 请求清空所有历史时发出
    """

    # Signals
    historySelected = pyqtSignal(Path)  # 点击历史记录
    historyDeleted = pyqtSignal(Path)  # 删除历史记录
    clearAllRequested = pyqtSignal()  # 清空所有历史

    # Layout constants
    CARDS_PER_ROW = 3  # 每行卡片数量
    CARD_SPACING = 8  # 卡片间距

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._history_records: list[dict] = []  # 历史记录数据
        self._preview_cards: list[PreviewCard] = []  # 预览卡片列表
        self._selected_card: Optional[PreviewCard] = None  # 当前选中的卡片
        self._buildUi()

    def _buildUi(self) -> None:
        """构建 UI 布局。"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # 标题栏
        header_frame = self._buildHeader()
        layout.addWidget(header_frame)

        # 内容区域（滚动区域）
        self._scroll_area = QScrollArea(self)
        self._scroll_area.setObjectName("historyScrollArea")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # 内容容器
        self._content_widget = QWidget(self._scroll_area)
        self._content_widget.setObjectName("historyContent")
        self._content_layout = QVBoxLayout(self._content_widget)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(8)

        # 空状态（初始显示）
        self._empty_state = self._buildEmptyState()
        self._content_layout.addWidget(self._empty_state, 1)

        # 网格容器
        self._grid_container = QWidget(self._content_widget)
        self._grid_container.setObjectName("historyGridContainer")
        self._grid_layout = QGridLayout(self._grid_container)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(self.CARD_SPACING)
        self._grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._grid_container.setVisible(False)
        self._content_layout.addWidget(self._grid_container, 1)

        self._content_layout.addStretch(1)
        self._scroll_area.setWidget(self._content_widget)
        layout.addWidget(self._scroll_area, 1)

    def _buildHeader(self) -> QFrame:
        """构建标题栏。"""
        frame = QFrame(self)
        frame.setObjectName("historyHeader")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # 标题
        title = QLabel("历史记录", frame)
        title.setObjectName("historyTitle")
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title, 1)

        # 清空全部按钮
        self._clear_btn = QPushButton("清空全部", frame)
        self._clear_btn.setObjectName("clearAllButton")
        self._clear_btn.setToolTip("清空所有历史记录")
        self._clear_btn.setVisible(False)  # 无历史记录时隐藏
        self._clear_btn.clicked.connect(self._onClearAllClicked)
        layout.addWidget(self._clear_btn)

        return frame

    def _buildEmptyState(self) -> QFrame:
        """构建空状态显示。"""
        frame = QFrame(self)
        frame.setObjectName("emptyStateFrame")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(20, 40, 20, 20)
        layout.setSpacing(12)

        # 空状态图标（使用文字图标）
        icon_label = QLabel("📁", frame)
        icon_label.setObjectName("emptyStateIcon")
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_label.setStyleSheet("font-size: 48px;")
        layout.addWidget(icon_label, 0, Qt.AlignmentFlag.AlignCenter)

        # 空状态提示文字
        text_label = QLabel("暂无历史记录，\n生成模型后将自动保存在这里", frame)
        text_label.setObjectName("emptyStateText")
        text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text_label.setWordWrap(True)
        text_label.setStyleSheet("color: #888; font-size: 12px;")
        layout.addWidget(text_label, 0, Qt.AlignmentFlag.AlignCenter)

        layout.addStretch(1)
        return frame

    def _onClearAllClicked(self) -> None:
        """清空全部按钮点击处理。"""
        self.clearAllRequested.emit()

    def setHistoryRecords(self, records: list[dict]) -> None:
        """设置历史记录数据并更新显示。

        Args:
            records: 历史记录列表，每条记录包含:
                - path: Path - 历史记录文件夹路径
                - input_image_name: str - 输入图片名称
                - created_at: str - 生成时间
                - preview_path: Path - 预览图路径
        """
        self._history_records = records
        self._updateDisplay()

    def _updateDisplay(self) -> None:
        """根据历史记录更新显示状态。"""
        has_records = bool(self._history_records)

        # 切换空状态/网格显示
        self._empty_state.setVisible(not has_records)
        self._grid_container.setVisible(has_records)
        self._clear_btn.setVisible(has_records)

        # 更新网格显示
        if has_records:
            self._populateGrid()

    def _populateGrid(self) -> None:
        """填充网格显示。"""
        # 清空现有卡片
        self._clearGrid()

        # 创建新卡片
        for i, record in enumerate(self._history_records):
            card = PreviewCard(self._grid_container)
            card.setRecordPath(record.get("path"))
            card.setThumbnail(record.get("preview_path"))
            card.setInputImageName(record.get("input_image_name", "未命名"))
            card.setCreatedAt(record.get("created_at", "--:--"))

            # 连接信号
            card.clicked.connect(lambda checked=False, r=record: self._onCardClicked(r, card))
            card.deleteRequested.connect(lambda checked=False, r=record: self._onCardDeleteRequested(r))

            # 计算网格位置
            row = i // self.CARDS_PER_ROW
            col = i % self.CARDS_PER_ROW
            self._grid_layout.addWidget(card, row, col)
            self._preview_cards.append(card)

    def _clearGrid(self) -> None:
        """清空网格内容。"""
        # 断开信号连接并删除卡片
        for card in self._preview_cards:
            try:
                card.clicked.disconnect()
                card.deleteRequested.disconnect()
            except TypeError:
                pass
            card.deleteLater()

        self._preview_cards.clear()
        self._selected_card = None

        # 清空布局
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _onCardClicked(self, record: dict, card: PreviewCard) -> None:
        """卡片点击处理。"""
        # 更新选中状态
        if self._selected_card and self._selected_card != card:
            self._selected_card.setSelected(False)

        card.setSelected(True)
        self._selected_card = card

        # 发出信号
        record_path = record.get("path")
        if record_path:
            self.historySelected.emit(record_path)

    def _onCardDeleteRequested(self, record: dict) -> None:
        """卡片删除请求处理。"""
        record_path = record.get("path")
        if record_path:
            self.historyDeleted.emit(record_path)

    def addHistoryRecord(self, record: dict) -> None:
        """添加单条历史记录。

        Args:
            record: 历史记录数据
        """
        self._history_records.insert(0, record)  # 新记录在前
        self._updateDisplay()

    def removeHistoryRecord(self, record_path: Path) -> None:
        """移除单条历史记录。

        Args:
            record_path: 历史记录路径
        """
        self._history_records = [
            r for r in self._history_records
            if r.get("path") != record_path
        ]
        self._updateDisplay()

    def clearAllRecords(self) -> None:
        """清空所有历史记录。"""
        self._history_records.clear()
        self._updateDisplay()
