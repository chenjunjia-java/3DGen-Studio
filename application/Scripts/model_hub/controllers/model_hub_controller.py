from __future__ import annotations

from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot

from model_hub.models.download_state import DownloadState
from model_hub.models.model_catalog import ModelCatalog, ModelItem
from model_hub.storage.app_paths import AppPaths
from model_hub.storage.state_store import StateSnapshot, StateStore
from model_hub.services.mock_downloader_worker import (
    MockDownloadJob,
    MockDownloaderWorker,
)
from model_hub.services.huggingface_downloader_worker import (
    HuggingFaceDownloadJob,
    HuggingFaceDownloaderWorker,
)
from model_hub.view_models import DownloadStateVM, ModelDetailsVM, ModelListItemVM


class ModelHubController(QObject):
    """Controller that exposes only signals + methods; it never holds a View.

    View is allowed to hold a controller reference and call methods to express
    user intent. Controller never imports or references views.
    """

    # View subscribes to these.
    toastRequested = pyqtSignal(str, str)  # level, message
    modelListChanged = pyqtSignal(object)  # list[ModelListItemVM]
    selectedModelChanged = pyqtSignal(object)  # ModelDetailsVM
    downloadStateChanged = pyqtSignal(str, object)  # modelId, DownloadStateVM
    carouselImagesChanged = pyqtSignal(object)  # list[Path]

    # Internal signals used to dispatch work to the worker thread via queued connections.
    _workerStartRequested = pyqtSignal(object)  # MockDownloadJob | HuggingFaceDownloadJob
    _workerPauseRequested = pyqtSignal()
    _workerResumeRequested = pyqtSignal()
    _workerCancelRequested = pyqtSignal()

    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self._project_root = project_root
        self._paths = AppPaths.default()
        self._paths.ensure()
        self._state_store = StateStore(self._paths.stateFile)
        self._snapshot = StateSnapshot(downloads={})
        self._catalog_items: list[ModelItem] = []
        self._selected_model_id: str | None = None
        self._last_state_save_at = 0.0
        self._download_thread: QThread | None = None
        self._download_worker: QObject | None = None
        self._download_worker_kind: str | None = None  # mock | huggingface
        self._downloading_model_id: str | None = None

    def startup(self) -> None:
        self._loadCatalog()
        self._loadState()
        self._loadCarouselImages()
        # Prefer DS3D dependencies as the default selection for this app.
        prefer = ["ds3d_sd15", "ds3d_zero123", "ds3d_blip"]
        for mid in prefer:
            if any(x.id == mid for x in self._catalog_items):
                self.selectModel(mid)
                return
        if self._catalog_items:
            self.selectModel(self._catalog_items[0].id)

    def shutdown(self) -> None:
        """Best-effort cleanup for background threads."""
        try:
            self._workerCancelRequested.emit()
        except Exception:
            pass

        if self._download_thread is not None:
            self._download_thread.quit()
            self._download_thread.wait(1500)
            self._download_thread = None
            self._download_worker = None

    def selectModel(self, model_id: str) -> None:
        model_id = str(model_id)
        self._selected_model_id = model_id
        item = next((x for x in self._catalog_items if x.id == model_id), None)
        if item is None:
            self.toastRequested.emit("error", f"未找到模型：{model_id}")
            return
        self.selectedModelChanged.emit(self._toDetailsVM(item))
        self.downloadStateChanged.emit(
            model_id, self._toDownloadVM(self._getOrInitState(model_id, item))
        )

    def getSelectedModelId(self) -> str | None:
        return self._selected_model_id

    def startDownload(self, model_id: str) -> None:
        if self._downloading_model_id is not None and self._downloading_model_id != model_id:
            self.toastRequested.emit("warning", "已有下载任务进行中，请先暂停/完成后再切换下载。")
            return
        item = next((x for x in self._catalog_items if x.id == model_id), None)
        if item is None:
            self.toastRequested.emit("error", f"未找到模型：{model_id}")
            return

        # Check if files are already complete before starting download
        if self._verifyModelCompleteness(model_id, item):
            state = self._getOrInitState(model_id, item)
            completed_state = state.withProgress(
                bytes_downloaded=state.totalBytes if state.totalBytes > 0 else 1,
                total_bytes=state.totalBytes if state.totalBytes > 0 else 1,
                speed_bps=0.0,
                status="completed",
            )
            self._snapshot.downloads[model_id] = completed_state
            self._saveStateThrottled()
            self.downloadStateChanged.emit(model_id, self._toDownloadVM(completed_state))
            self.toastRequested.emit("info", f"模型文件已存在，无需重复下载")
            return

        state = self._getOrInitState(model_id, item)
        if state.status in {"downloading"}:
            return

        download_type = (item.downloadType or "mock").lower()
        self._ensureDownloader(download_type)
        self._downloading_model_id = model_id

        if download_type == "huggingface":
            if not item.hfRepoId:
                self.toastRequested.emit("error", "huggingface 下载缺少 hfRepoId 配置")
                return
            # Unify with guidance-side HF cache structure:
            # <cacheDir>/huggingface/hub/models--<org>--<name>/...
            repo_folder = f"models--{str(item.hfRepoId).replace('/', '--')}"
            local_dir = (self._paths.hfCacheDir / "hub" / repo_folder).resolve()
            new_state = DownloadState.initial(
                model_id,
                part_path="",
                final_path=local_dir.as_posix(),
            ).withProgress(
                bytes_downloaded=state.bytesDownloaded,
                total_bytes=max(1, state.totalBytes),
                speed_bps=0.0,
                status="downloading",
                progress_kind="files",
            )
            self._snapshot.downloads[model_id] = new_state
            self._saveStateThrottled()
            self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

            job = HuggingFaceDownloadJob(
                modelId=model_id,
                repoId=item.hfRepoId,
                revision=item.hfRevision or "main",
                localDir=local_dir,
                cacheDir=self._paths.hfCacheDir,
                allowPatterns=list(item.hfAllowPatterns or []),
                ignorePatterns=list(item.hfIgnorePatterns or []),
            )
            self._workerStartRequested.emit(job)
            return

        # default: mock downloader
        part_path = Path(state.partFilePath)
        final_path = Path(state.finalFilePath)
        total = item.fileSizeBytes if item.fileSizeBytes > 0 else 200_000_000
        start_bytes = state.bytesDownloaded
        new_state = state.withProgress(
            bytes_downloaded=start_bytes,
            total_bytes=total,
            speed_bps=0.0,
            status="downloading",
            progress_kind="bytes",
        )
        self._snapshot.downloads[model_id] = new_state
        self._saveStateThrottled()
        self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

        job = MockDownloadJob(
            modelId=model_id,
            partPath=part_path,
            finalPath=final_path,
            totalBytes=total,
            startBytes=start_bytes,
        )
        self._workerStartRequested.emit(job)

    def pauseDownload(self) -> None:
        if self._download_worker is None or self._downloading_model_id is None:
            return
        self._workerPauseRequested.emit()
        model_id = self._downloading_model_id
        state = self._snapshot.downloads.get(model_id)
        if state:
            new_state = state.withProgress(
                bytes_downloaded=state.bytesDownloaded,
                total_bytes=state.totalBytes,
                speed_bps=state.speedBytesPerSec,
                status="paused",
            )
            self._snapshot.downloads[model_id] = new_state
            self._saveStateThrottled()
            self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

    def resumeDownload(self) -> None:
        # If the app was restarted, we don't have an active downloading_model_id.
        # In that case, treat resume as "continue selected model from persisted paused state".
        if self._downloading_model_id is None:
            selected = self.getSelectedModelId()
            if not selected:
                return
            state = self._snapshot.downloads.get(selected)
            if state and state.status == "paused":
                self.startDownload(selected)
            return

        self._workerResumeRequested.emit()
        model_id = self._downloading_model_id
        state = self._snapshot.downloads.get(model_id)
        if state:
            new_state = state.withProgress(
                bytes_downloaded=state.bytesDownloaded,
                total_bytes=state.totalBytes,
                speed_bps=state.speedBytesPerSec,
                status="downloading",
            )
            self._snapshot.downloads[model_id] = new_state
            self._saveStateThrottled()
            self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

    def cancelDownload(self) -> None:
        if self._download_worker is None or self._downloading_model_id is None:
            return
        self._workerCancelRequested.emit()
        self._downloading_model_id = None

    def _ensureDownloader(self, kind: str) -> None:
        kind = (kind or "mock").lower()
        if (
            self._download_thread is not None
            and self._download_worker is not None
            and self._download_worker_kind == kind
        ):
            return

        # Recreate worker if kind changed.
        if self._download_thread is not None:
            self._workerCancelRequested.emit()
            self._download_thread.quit()
            self._download_thread.wait(800)
            self._download_thread = None
            self._download_worker = None
            self._download_worker_kind = None

        thread = QThread(self)
        worker: QObject
        if kind == "huggingface":
            worker = HuggingFaceDownloaderWorker()
        else:
            worker = MockDownloaderWorker()
        worker.moveToThread(thread)
        thread.start()

        self._workerStartRequested.connect(worker.start, type=Qt.ConnectionType.QueuedConnection)
        self._workerPauseRequested.connect(worker.pause, type=Qt.ConnectionType.QueuedConnection)
        self._workerResumeRequested.connect(worker.resume, type=Qt.ConnectionType.QueuedConnection)
        self._workerCancelRequested.connect(worker.cancel, type=Qt.ConnectionType.QueuedConnection)

        # type: ignore[attr-defined] - Qt signals defined on workers
        worker.progress.connect(self._onWorkerProgress)  # type: ignore[attr-defined]
        worker.finished.connect(self._onWorkerFinished)  # type: ignore[attr-defined]
        worker.error.connect(self._onWorkerError)  # type: ignore[attr-defined]
        worker.fileProgress.connect(self._onWorkerFileProgress)  # type: ignore[attr-defined]

        self._download_thread = thread
        self._download_worker = worker
        self._download_worker_kind = kind

    @pyqtSlot(str, int, int, float)
    def _onWorkerProgress(self, model_id: str, bytes_done: int, total: int, speed_bps: float) -> None:
        state = self._snapshot.downloads.get(model_id)
        if state is None:
            # If we somehow get progress without state, create a minimal one.
            state = DownloadState.initial(model_id)
        new_state = state.withProgress(
            bytes_downloaded=bytes_done,
            total_bytes=total,
            speed_bps=speed_bps,
            status="downloading",
        )
        self._snapshot.downloads[model_id] = new_state
        self._saveStateThrottled()
        self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

    @pyqtSlot(str, str)
    def _onWorkerFinished(self, model_id: str, final_path: str) -> None:
        state = self._snapshot.downloads.get(model_id)
        if state is None:
            state = DownloadState.initial(model_id)
        new_state = state.withProgress(
            bytes_downloaded=state.totalBytes or state.bytesDownloaded,
            total_bytes=state.totalBytes,
            speed_bps=0.0,
            status="completed",
        )
        new_state = new_state.withFinalPath(final_path)
        self._snapshot.downloads[model_id] = new_state
        self._saveStateThrottled()
        self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))
        self.toastRequested.emit("info", f"下载完成：{Path(final_path).name}")
        self._downloading_model_id = None

    @pyqtSlot(str, str)
    def _onWorkerError(self, model_id: str, message: str) -> None:
        state = self._snapshot.downloads.get(model_id)
        if state is None:
            state = DownloadState.initial(model_id)
        new_state = state.withError(message)
        self._snapshot.downloads[model_id] = new_state
        self._saveStateThrottled()
        self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))
        self.toastRequested.emit("error", f"下载失败：{message}")
        self._downloading_model_id = None

    @pyqtSlot(str, str, int, int)
    def _onWorkerFileProgress(
        self, model_id: str, filename: str, bytes_done: int, total_bytes: int
    ) -> None:
        """Handle file-level progress updates from the download worker."""
        state = self._snapshot.downloads.get(model_id)
        if state is None:
            return
        # Update file-level progress (using withFileProgress method)
        new_state = state.withFileProgress(
            current_file_name=filename,
            current_file_bytes=bytes_done,
            current_file_total_bytes=total_bytes,
        )
        self._snapshot.downloads[model_id] = new_state
        # Don't save state for file-level progress (too frequent, temporary data)
        # Just emit the signal to update UI
        self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

    def _loadCatalog(self) -> None:
        catalog_path = (
            self._project_root
            / "application"
            / "RawAssets"
            / "config"
            / "model_catalog.json"
        )
        catalog = ModelCatalog(catalog_path=catalog_path)
        items, err = catalog.load()
        self._catalog_items = items
        self.modelListChanged.emit([self._toListItemVM(x) for x in items])
        if err:
            self.toastRequested.emit("warning", err)

    def _loadState(self) -> None:
        snapshot, err = self._state_store.load()
        # If the app was closed during a download, treat it as paused on next start.
        normalized: dict[str, DownloadState] = {}
        for model_id, st in snapshot.downloads.items():
            if st.status == "downloading":
                normalized[model_id] = st.withProgress(
                    bytes_downloaded=st.bytesDownloaded,
                    total_bytes=st.totalBytes,
                    speed_bps=0.0,
                    status="paused",
                )
            else:
                normalized[model_id] = st
        self._snapshot = StateSnapshot(downloads=normalized)

        # Verify completeness of DS3D dependencies after loading state
        for model_id in ["ds3d_sd15", "ds3d_zero123", "ds3d_blip"]:
            item = next((x for x in self._catalog_items if x.id == model_id), None)
            if item is None:
                continue

            state = self._snapshot.downloads.get(model_id)
            # Only check if state is not already completed
            if state is None or state.status in {"not_started", "paused", "downloading", "failed"}:
                if self._verifyModelCompleteness(model_id, item):
                    # Files are complete, mark as completed
                    if state is None:
                        state = DownloadState.initial(model_id)
                    completed_state = state.withProgress(
                        bytes_downloaded=state.totalBytes if state.totalBytes > 0 else 1,
                        total_bytes=state.totalBytes if state.totalBytes > 0 else 1,
                        speed_bps=0.0,
                        status="completed",
                    )
                    self._snapshot.downloads[model_id] = completed_state

        if err:
            self.toastRequested.emit("warning", err)

    def _saveStateThrottled(self) -> None:
        now = monotonic()
        if (now - self._last_state_save_at) < 0.8:
            return
        ok, err = self._state_store.save(self._snapshot)
        self._last_state_save_at = now
        if (not ok) and err:
            self.toastRequested.emit("warning", err)

    def _getOrInitState(self, model_id: str, item: ModelItem) -> DownloadState:
        existing = self._snapshot.downloads.get(model_id)
        if existing is not None:
            return existing
        if (item.downloadType or "mock").lower() == "huggingface":
            part = ""
            repo_folder = f"models--{str(item.hfRepoId or item.id).replace('/', '--')}"
            final = (self._paths.hfCacheDir / "hub" / repo_folder).as_posix()
        else:
            part = (self._paths.modelsDir / f"{item.artifactName}.part").as_posix()
            final = (self._paths.modelsDir / item.artifactName).as_posix()
        state = DownloadState.initial(model_id, part_path=part, final_path=final)
        self._snapshot.downloads[model_id] = state
        self._saveStateThrottled()
        return state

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
    def _formatSpeed(bps: float, kind: str) -> str:
        if kind == "files":
            return ""
        if bps <= 0:
            return ""
        return f"{ModelHubController._formatBytes(int(bps))}/s"

    def _toListItemVM(self, item: ModelItem) -> ModelListItemVM:
        return ModelListItemVM(id=item.id, title=item.displayName, tag=item.tag)

    def _toDetailsVM(self, item: ModelItem) -> ModelDetailsVM:
        size_text = self._formatBytes(item.fileSizeBytes) if item.fileSizeBytes else "—"
        return ModelDetailsVM(
            id=item.id,
            title=item.displayName,
            tag=item.tag,
            description=item.description,
            fileSizeText=size_text,
            vramText=item.vramRequirement or "—",
            estTimeText=item.estTimeText or "—",
            downloadButtonText="DOWNLOAD MODEL",
            downloadEnabled=True,
        )

    def _toDownloadVM(self, state: DownloadState) -> DownloadStateVM:
        if state.progressKind == "files":
            detail = f"{state.bytesDownloaded} / {state.totalBytes} files"
        else:
            detail = f"{self._formatBytes(state.bytesDownloaded)} / {self._formatBytes(state.totalBytes)}"

        # Calculate current file percentage
        file_percent = 0
        if state.currentFileTotalBytes > 0:
            file_percent = int((state.currentFileBytes / state.currentFileTotalBytes) * 100)
            file_percent = max(0, min(100, file_percent))

        return DownloadStateVM(
            id=state.modelId,
            status=state.status,
            progressKind=state.progressKind,
            done=state.bytesDownloaded,
            total=state.totalBytes,
            speedText=self._formatSpeed(state.speedBytesPerSec, state.progressKind),
            detailText=detail,
            errorText=state.errorMessage if state.status == "failed" else "",
            currentFileName=state.currentFileName,
            currentFilePercent=file_percent,
        )

    def _loadCarouselImages(self) -> None:
        loader_dir = (
            self._project_root
            / "application"
            / "RawAssets"
            / "Sprites"
            / "Loader"
        )
        try:
            paths = sorted(loader_dir.glob("*.png"))
            self.carouselImagesChanged.emit(paths)
            if not paths:
                self.toastRequested.emit("warning", "轮播图目录为空：未找到 png 图片。")
        except Exception as exc:  # noqa: BLE001 - resilient UI startup
            self.carouselImagesChanged.emit([])
            self.toastRequested.emit("warning", f"读取轮播图失败：{exc}")

    def _verifyModelCompleteness(self, model_id: str, item: ModelItem) -> bool:
        """Check if model files are complete on disk.

        Returns True if all required files exist, False otherwise.
        """
        # Only check DS3D dependencies
        if not model_id.startswith("ds3d_"):
            return False

        # Map model IDs to their repo IDs and required files
        model_key = model_id.replace("ds3d_", "")

        def _missing_files(base: Path, key: str) -> list[str]:
            if key in {"sd15", "zero123"}:
                req = [
                    "model_index.json",
                    "unet/config.json",
                    "vae/config.json",
                    "scheduler/scheduler_config.json",
                ]
                return [r for r in req if not (base / r).exists()]
            if key == "blip":
                miss: list[str] = []
                if not any((base / f).exists() for f in ["pytorch_model.bin", "model.safetensors"]):
                    miss.append("pytorch_model.bin|model.safetensors")
                for r in ["config.json", "preprocessor_config.json"]:
                    if not (base / r).exists():
                        miss.append(r)
                return miss
            return ["<unknown_key>"]

        def _find_latest_snapshot(repo_id: str) -> Path | None:
            try:
                hf_cache = self._paths.hfCacheDir.resolve()
                models_dir = (hf_cache / "hub" / f"models--{repo_id.replace('/', '--')}").resolve()
                snapshots = models_dir / "snapshots"
                if not snapshots.exists():
                    return None
                candidates = []
                for p in snapshots.iterdir():
                    try:
                        if p.is_dir():
                            candidates.append(p)
                    except OSError:
                        continue
                if not candidates:
                    return None
                # newest mtime first
                candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
                return candidates[0]
            except Exception:
                return None

        # Check HuggingFace cache directory
        if item.hfRepoId:
            snap = _find_latest_snapshot(item.hfRepoId)
            if snap is not None and snap.exists():
                snap_missing = _missing_files(snap, model_key)
                if not snap_missing:
                    return True

        return False

