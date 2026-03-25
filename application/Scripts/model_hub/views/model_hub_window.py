from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from model_hub.controllers.model_hub_controller import ModelHubController
from model_hub.views.widgets.image_carousel import ImageCarouselWidget
from model_hub.view_models import DownloadStateVM, ModelDetailsVM, ModelListItemVM


class ModelHubWindow(QMainWindow):
    """Model Hub main window (View)."""

    def __init__(self, controller: ModelHubController, project_root: Path) -> None:
        super().__init__()
        self._controller = controller
        self._project_root = project_root
        self._current_model_id: str | None = None
        self._dep_model_ids: set[str] = set()
        self._designer_window: QWidget | None = None

        self.setWindowTitle("3DGen Studio - Model Hub")
        self.resize(1365, 768)

        # Set window icon
        icon_path = project_root / "application" / "RawAssets" / "Sprites" / "Icons" / "Icon_3DDesigner.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        root = QWidget(self)
        root.setObjectName("modelHubRoot")
        self.setCentralWidget(root)

        self._buildUi(root)

        status = QStatusBar(self)
        self.setStatusBar(status)

        self._wireSignals()

    def _buildUi(self, root: QWidget) -> None:
        layout = QHBoxLayout(root)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(16)

        # Left sidebar
        sidebar = QFrame(root)
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(280)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 14, 14, 14)
        sidebar_layout.setSpacing(12)

        sidebar_title = QLabel("ALGORITHMS", sidebar)
        sidebar_title.setObjectName("sidebarTitle")

        # Algorithm list (structure-first): currently only DS3D is exposed.
        self._model_list = QListWidget(sidebar)
        self._model_list.setObjectName("modelList")
        self._model_list.setIconSize(self._model_list.iconSize())
        self._model_list.currentItemChanged.connect(self._onAlgorithmChanged)

        sidebar_layout.addWidget(sidebar_title)
        sidebar_layout.addWidget(self._model_list, 1)

        # Main content area
        main = QFrame(root)
        main.setObjectName("mainPanel")
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(14)

        # Top bar with settings button
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(12, 0, 12, 0)
        top_bar.addStretch(1)

        self._settings_btn = QPushButton(main)
        self._settings_btn.setObjectName("settingsButton")
        self._settings_btn.setFixedSize(32, 32)
        self._settings_btn.setToolTip("设置")
        settings_icon_path = self._project_root / "application" / "RawAssets" / "Sprites" / "Icons" / "Icon_setting.png"
        if settings_icon_path.exists():
            self._settings_btn.setIcon(QIcon(str(settings_icon_path)))
        self._settings_btn.clicked.connect(self._onSettingsClicked)
        top_bar.addWidget(self._settings_btn)

        main_layout.addLayout(top_bar)

        # Top: carousel + placeholder preview panel (right)
        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        carousel_frame = QFrame(main)
        carousel_frame.setObjectName("carouselFrame")
        carousel_layout = QVBoxLayout(carousel_frame)
        carousel_layout.setContentsMargins(12, 12, 12, 12)
        carousel_layout.setSpacing(8)

        carousel_label = QLabel("Interactive 3D Preview", carousel_frame)
        carousel_label.setObjectName("carouselLabel")
        self._carousel = ImageCarouselWidget(carousel_frame)
        self._carousel.setMinimumHeight(260)

        carousel_layout.addWidget(carousel_label)
        carousel_layout.addWidget(self._carousel, 1)

        preview_frame = QFrame(main)
        preview_frame.setObjectName("previewFrame")
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(12, 12, 12, 12)
        preview_layout.setSpacing(8)

        self._algo_desc_label = QLabel("ALGORITHM DESCRIPTION", preview_frame)
        self._algo_desc_label.setObjectName("algoDescLabel")

        self._algo_desc = QTextEdit(preview_frame)
        self._algo_desc.setObjectName("algoDescText")
        self._algo_desc.setReadOnly(True)
        self._algo_desc.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._algo_desc.setPlaceholderText("—")
        self._algo_desc.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._algo_desc.setText("")

        preview_layout.addWidget(self._algo_desc_label, 0)
        preview_layout.addWidget(self._algo_desc, 1)

        top_row.addWidget(carousel_frame, 3)
        top_row.addWidget(preview_frame, 2)

        # Middle: title + tag + description
        info_frame = QFrame(main)
        info_frame.setObjectName("infoFrame")
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(10, 0, 10, 0)
        info_layout.setSpacing(8)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        self._title = QLabel("—", info_frame)
        self._title.setObjectName("modelTitle")
        self._tag = QLabel("", info_frame)
        self._tag.setObjectName("modelTag")
        self._tag.setVisible(False)
        title_row.addWidget(self._title, 0)
        title_row.addWidget(self._tag, 0)
        title_row.addStretch(1)

        self._desc = QLabel("", info_frame)
        self._desc.setObjectName("modelDesc")
        self._desc.setWordWrap(True)

        info_layout.addLayout(title_row)
        info_layout.addWidget(self._desc)

        # Bottom: specs + download area
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(14)

        specs_frame = QFrame(main)
        specs_frame.setObjectName("specsFrame")
        specs_layout = QGridLayout(specs_frame)
        specs_layout.setContentsMargins(12, 12, 12, 12)
        specs_layout.setHorizontalSpacing(12)
        specs_layout.setVerticalSpacing(10)

        self._spec_file = self._makeSpecCard(specs_frame, "FILE SIZE", "—")
        self._spec_vram = self._makeSpecCard(specs_frame, "VRAM REQ", "—")
        self._spec_time = self._makeSpecCard(specs_frame, "EST. TIME", "—")

        specs_layout.addWidget(self._spec_file, 0, 0)
        specs_layout.addWidget(self._spec_vram, 0, 1)
        specs_layout.addWidget(self._spec_time, 0, 2)

        download_frame = QFrame(main)
        download_frame.setObjectName("downloadFrame")
        download_layout = QVBoxLayout(download_frame)
        download_layout.setContentsMargins(14, 14, 14, 14)
        download_layout.setSpacing(10)

        dep_label = QLabel("DS3D DEPENDENCIES", download_frame)
        dep_label.setObjectName("depTitle")
        self._dep_list = QListWidget(download_frame)
        self._dep_list.setObjectName("depList")
        self._dep_list.currentItemChanged.connect(self._onDependencyChanged)

        self._download_btn = QPushButton("DOWNLOAD MODEL", download_frame)
        self._download_btn.setObjectName("downloadButton")
        self._download_btn.clicked.connect(self._onDownloadClicked)
        self._download_btn.setEnabled(False)

        self._start_gen_btn = QPushButton("START GENERATION", download_frame)
        self._start_gen_btn.setObjectName("startGenerationButton")
        self._start_gen_btn.clicked.connect(self._onStartGenerationClicked)
        self._start_gen_btn.setEnabled(False)

        self._progress = QProgressBar(download_frame)
        self._progress.setObjectName("downloadProgress")
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        self._progress_text = QLabel("", download_frame)
        self._progress_text.setObjectName("progressText")
        self._pause_btn = QPushButton("II", download_frame)
        self._pause_btn.setObjectName("pauseButton")
        self._pause_btn.setFixedWidth(48)
        self._pause_btn.clicked.connect(self._onPauseResumeClicked)
        self._pause_btn.setVisible(False)
        progress_row.addWidget(self._progress_text, 1)
        progress_row.addWidget(self._pause_btn, 0)

        # File-level progress UI components
        self._file_name_label = QLabel("", download_frame)
        self._file_name_label.setObjectName("fileNameLabel")
        self._file_name_label.setVisible(False)

        self._file_progress = QProgressBar(download_frame)
        self._file_progress.setObjectName("fileProgress")
        self._file_progress.setRange(0, 100)
        self._file_progress.setValue(0)
        self._file_progress.setVisible(False)

        download_layout.addWidget(dep_label)
        download_layout.addWidget(self._dep_list, 1)
        download_layout.addWidget(self._download_btn)
        download_layout.addWidget(self._start_gen_btn)
        download_layout.addWidget(self._progress)
        download_layout.addLayout(progress_row)
        download_layout.addWidget(self._file_name_label)
        download_layout.addWidget(self._file_progress)
        download_layout.addStretch(1)

        bottom_row.addWidget(specs_frame, 3)
        bottom_row.addWidget(download_frame, 2)

        main_layout.addLayout(top_row, 4)
        main_layout.addWidget(info_frame, 1)
        main_layout.addLayout(bottom_row, 2)

        layout.addWidget(sidebar, 0)
        layout.addWidget(main, 1)

    def _wireSignals(self) -> None:
        self._controller.toastRequested.connect(self._onToastRequested)
        self._controller.modelListChanged.connect(self._onModelListChanged)
        self._controller.selectedModelChanged.connect(self._onSelectedModelChanged)
        self._controller.downloadStateChanged.connect(self._onDownloadStateChanged)
        self._controller.carouselImagesChanged.connect(self._onCarouselImagesChanged)

    def _onToastRequested(self, level: str, message: str) -> None:
        self.statusBar().showMessage(f"[{level}] {message}", 5000)

    def _onModelListChanged(self, items: object) -> None:
        # items are models from catalog; we expose only DS3D as an "algorithm"
        # and show ds3d_* entries as dependency models on the right panel.
        self._model_list.clear()
        self._dep_list.clear()
        try:
            model_items: list[ModelListItemVM] = list(items)  # type: ignore[arg-type]
        except Exception:
            model_items = []

        icon_path = (
            self._project_root
            / "application"
            / "RawAssets"
            / "Sprites"
            / "Loader"
            / "loader_transition_image_0.png"
        )
        icon = QIcon(str(icon_path)) if icon_path.exists() else QIcon()

        # Left: only DS3D algorithm
        algo_item = QListWidgetItem(icon, "DS3D")
        algo_item.setData(Qt.ItemDataRole.UserRole, "ds3d")
        self._model_list.addItem(algo_item)
        self._model_list.setCurrentRow(0)

        # Right: DS3D dependencies are catalog items with id prefix "ds3d_"
        deps = [x for x in model_items if str(x.id).startswith("ds3d_")]
        self._dep_model_ids = {x.id for x in deps}
        for mi in deps:
            di = QListWidgetItem(icon, mi.title)
            di.setData(Qt.ItemDataRole.UserRole, mi.id)
            self._dep_list.addItem(di)
        if self._dep_list.count() > 0:
            self._dep_list.setCurrentRow(0)
        self._refreshStartGenerationEnabled()

    def _onSelectedModelChanged(self, item: object) -> None:
        mi: ModelDetailsVM = item  # type: ignore[assignment]
        self._current_model_id = mi.id

        self._title.setText(mi.title)
        if mi.tag:
            self._tag.setText(mi.tag)
            self._tag.setVisible(True)
        else:
            self._tag.setVisible(False)
        self._desc.setText(mi.description)

        self._setSpecCardValue(self._spec_file, mi.fileSizeText)
        self._setSpecCardValue(self._spec_vram, mi.vramText)
        self._setSpecCardValue(self._spec_time, mi.estTimeText)

        self._download_btn.setEnabled(mi.downloadEnabled)
        self._download_btn.setText(mi.downloadButtonText)
        self._refreshStartGenerationEnabled()

    def _onDownloadStateChanged(self, model_id: str, state_obj: object) -> None:
        # Always update "start generation" gating when any dependency's state changes.
        if str(model_id) in getattr(self, "_dep_model_ids", set()):
            self._refreshStartGenerationEnabled()
        if self._current_model_id != model_id:
            return
        state: DownloadStateVM = state_obj  # type: ignore[assignment]

        if state.status in {"not_started", "failed"}:
            self._progress.setVisible(False)
            self._pause_btn.setVisible(False)
            self._progress_text.setText(state.errorText if state.status == "failed" else "")
            self._download_btn.setVisible(True)
            self._download_btn.setText("DOWNLOAD MODEL")
            self._file_name_label.setVisible(False)
            self._file_progress.setVisible(False)
        elif state.status in {"downloading", "paused"}:
            self._download_btn.setVisible(False)
            self._progress.setVisible(True)
            self._pause_btn.setVisible(True)
            pct = self._calcPercent(state.done, state.total)
            self._progress.setValue(pct)
            if state.speedText:
                self._progress_text.setText(f"{state.speedText}  •  {state.detailText}")
            else:
                self._progress_text.setText(state.detailText)
            self._pause_btn.setText("▶" if state.status == "paused" else "II")

            # Update file-level progress
            if state.currentFileName:
                self._file_name_label.setText(f"正在下载: {state.currentFileName}")
                self._file_name_label.setVisible(True)
                self._file_progress.setVisible(True)
                self._file_progress.setValue(state.currentFilePercent)
            else:
                self._file_name_label.setVisible(False)
                self._file_progress.setVisible(False)
        elif state.status == "completed":
            self._download_btn.setVisible(True)
            self._download_btn.setEnabled(False)
            self._download_btn.setText("COMPLETED")
            self._pause_btn.setVisible(False)
            self._progress.setVisible(False)
            self._progress_text.setText("")
            self._file_name_label.setVisible(False)
            self._file_progress.setVisible(False)

    def _onCarouselImagesChanged(self, paths_obj: object) -> None:
        try:
            paths: list[Path] = list(paths_obj)  # type: ignore[arg-type]
        except Exception:
            paths = []
        self._carousel.setImages(paths)

    def _onModelItemChanged(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            return
        model_id = current.data(Qt.ItemDataRole.UserRole)
        if model_id:
            self._controller.selectModel(str(model_id))

    def _onAlgorithmChanged(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        # Only one algorithm for now; keep hook for future algorithms.
        if current is None:
            return
        algo_id = str(current.data(Qt.ItemDataRole.UserRole) or "")
        try:
            desc = self._controller.getAlgorithmDescription(algo_id)
        except Exception:
            desc = ""
        self._algo_desc.setText(desc or "—")
        if algo_id != "ds3d":
            return
        # Ensure a dependency is selected (drives details panel + download).
        if self._dep_list.count() > 0 and self._dep_list.currentItem() is None:
            self._dep_list.setCurrentRow(0)

    def _onDependencyChanged(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            return
        model_id = current.data(Qt.ItemDataRole.UserRole)
        if model_id:
            self._controller.selectModel(str(model_id))

    def _onDownloadClicked(self) -> None:
        if not self._current_model_id:
            return
        self._controller.startDownload(self._current_model_id)

    def _onStartGenerationClicked(self) -> None:
        ready, missing = self._controller.getDs3dDependencyReadiness()
        if not ready:
            if missing:
                self._controller.toastRequested.emit(
                    "warning", "依赖未下载完成，无法开始生成：" + ", ".join(missing)
                )
            else:
                self._controller.toastRequested.emit("warning", "依赖未下载完成，无法开始生成。")
            return
        # Lazy import to keep model hub boot fast.
        from designer.views.design_window import DesignWindow

        self._designer_window = DesignWindow(
            project_root=self._project_root,
            model_hub_controller=self._controller,
            parent=None,
        )
        self._designer_window.show()
        self.close()  # Close the model hub window after opening designer

    def _refreshStartGenerationEnabled(self) -> None:
        try:
            ready, _missing = self._controller.getDs3dDependencyReadiness()
        except Exception:
            ready = False
        self._start_gen_btn.setEnabled(bool(ready))

    def _onPauseResumeClicked(self) -> None:
        # We infer pause/resume based on button text which is driven by state updates.
        if self._pause_btn.text() == "▶":
            self._controller.resumeDownload()
        else:
            self._controller.pauseDownload()

    def _onSettingsClicked(self) -> None:
        """Handle settings button click - open settings dialog."""
        from model_hub.views.dialogs.settings_dialog import SettingsDialog

        dialog = SettingsDialog(
            project_root=self._project_root,
            parent=self,
        )
        dialog.configSaved.connect(self._onConfigSaved)
        dialog.exec()

    def _onConfigSaved(self) -> None:
        """Handle configuration saved event - refresh config-dependent state."""
        # Re-apply HuggingFace environment with new config
        from shared.app_config import AppConfigStore

        store = AppConfigStore()
        config = store.load()
        store.applyHuggingFaceEnv(config)

        # Refresh controller paths and re-verify model download states
        self._controller.refreshPathsAndVerifyModels()

        # Refresh start generation button state based on new verification
        self._refreshStartGenerationEnabled()

        # Show success message
        self.statusBar().showMessage("配置已保存并生效", 3000)

    def _makeSpecCard(self, parent: QWidget, title: str, value: str) -> QFrame:
        frame = QFrame(parent)
        frame.setObjectName("specCard")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(2)
        t = QLabel(title, frame)
        t.setObjectName("specTitle")
        v = QLabel(value, frame)
        v.setObjectName("specValue")
        lay.addWidget(t)
        lay.addWidget(v)
        return frame

    def _setSpecCardValue(self, frame: QFrame, value: str) -> None:
        for child in frame.findChildren(QLabel):
            if child.objectName() == "specValue":
                child.setText(value)
                return

    @staticmethod
    def _calcPercent(done: int, total: int) -> int:
        if total <= 0:
            return 0
        return max(0, min(100, int(done * 100 / total)))

    @staticmethod
    def _formatBytes(value: int) -> str:
        if value <= 0:
            return "0 B"
        units = ["B", "KB", "MB", "GB", "TB"]
        v = float(value)
        i = 0
        while v >= 1024 and i < len(units) - 1:
            v /= 1024.0
            i += 1
        if units[i] in {"B", "KB"}:
            return f"{v:.0f} {units[i]}"
        return f"{v:.2f} {units[i]}"

    @staticmethod
    def _formatSpeed(bps: float) -> str:
        if bps <= 0:
            return ""
        return f"{ModelHubWindow._formatBytes(int(bps))}/s"

