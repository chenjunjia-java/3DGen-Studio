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
        self._algorithm_descriptions: dict[str, str] = {}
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
        # Keep it data-driven: the order comes from model_catalog.json.
        ds3d_items = [x for x in self._catalog_items if str(x.id).startswith("ds3d_")]
        if ds3d_items:
            self.selectModel(ds3d_items[0].id)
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

    def getAlgorithmDescription(self, algo_id: str) -> str:
        algo_id = str(algo_id or "").strip()
        if not algo_id:
            return ""
        return str(self._algorithm_descriptions.get(algo_id, "") or "")

    def getDs3dDependencyReadiness(self) -> tuple[bool, list[str]]:
        """Return (ready, missingDisplayNames) for DS3D dependency models."""
        deps = [x for x in self._catalog_items if str(x.id).startswith("ds3d_")]
        if not deps:
            return False, []

        missing: list[str] = []
        any_state_updated = False
        for item in deps:
            model_id = str(item.id)
            state = self._snapshot.downloads.get(model_id)

            # If not marked completed, re-check disk completeness to handle:
            # - first launch without saved state
            # - state drift after manual file copy
            if state is None or state.status != "completed":
                if self._verifyModelCompleteness(model_id, item):
                    if state is None:
                        state = self._getOrInitState(model_id, item)
                    completed_state = state.withProgress(
                        bytes_downloaded=state.totalBytes if state.totalBytes > 0 else 1,
                        total_bytes=state.totalBytes if state.totalBytes > 0 else 1,
                        speed_bps=0.0,
                        status="completed",
                    )
                    self._snapshot.downloads[model_id] = completed_state
                    any_state_updated = True
                    # Keep the current view consistent if it's displaying this model.
                    self.downloadStateChanged.emit(model_id, self._toDownloadVM(completed_state))
                    continue

            # If still not completed, treat it as missing.
            state = state or self._getOrInitState(model_id, item)
            if state.status != "completed":
                missing.append(str(item.displayName or model_id))

        if any_state_updated:
            self._saveStateThrottled()

        return (len(missing) == 0), missing

    def refreshPathsAndVerifyModels(self) -> None:
        """Refresh paths from config and re-verify model download states.

        Call this after cache directory is changed in settings to update
        the internal paths and re-check if models need to be downloaded.
        """
        # Reload paths from updated config
        self._paths = AppPaths.default()
        self._paths.ensure()

        # Re-verify all DS3D dependency models and update their states
        self._reverifyAllModels()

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
            self.toastRequested.emit("info", "模型文件已存在，无需重复下载")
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
        if err:
            self.toastRequested.emit("warning", err)

        # Load algorithm descriptions BEFORE emitting modelListChanged
        # so that getAlgorithmDescription() works when UI updates
        algo_desc, algo_err = catalog.loadAlgorithmDescriptions()
        self._algorithm_descriptions = algo_desc
        if algo_err:
            self.toastRequested.emit("warning", algo_err)

        self.modelListChanged.emit([self._toListItemVM(x) for x in items])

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
        for item in self._catalog_items:
            model_id = str(item.id)
            if not model_id.startswith("ds3d_"):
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

        def _hasWildcard(p: str) -> bool:
            return any(ch in p for ch in ["*", "?", "[", "]"])

        def _existsOrLink(p: Path) -> bool:
            """True if path exists OR is a symlink entry (even if broken)."""
            try:
                return p.exists() or p.is_symlink()
            except OSError:
                return False

        def _isSnapshotComplete(base: Path, patterns: list[str]) -> bool:
            pats = [str(x).strip() for x in (patterns or []) if str(x).strip()]
            if not pats:
                # Best-effort generic heuristic when no allow patterns are provided.
                # New DS3D deps should set hfAllowPatterns in model_catalog.json to avoid this path.
                for f in ["model_index.json", "pytorch_model.bin", "model.safetensors", "config.json"]:
                    if _existsOrLink(base / f):
                        return True
                try:
                    return any(base.rglob("*"))
                except Exception:
                    return False

            # More general rule:
            # - Treat allowPatterns primarily as a download allowlist, not strict "all must exist".
            # - Still enforce any *explicit file paths* listed (no wildcards).
            # - Then use an offline heuristic: require "some config" + "some weights".
            explicit_other_required: list[str] = []
            explicit_weight_candidates: list[str] = []
            for pat in pats:
                p = str(pat).strip().lstrip("/\\")
                if not p:
                    continue
                if _hasWildcard(p):
                    continue
                # Don't treat directory-ish patterns as explicit requirements.
                if p.endswith("/") or p.endswith("\\"):
                    continue
                lower = p.lower()
                if lower.endswith(".bin") or lower.endswith(".safetensors"):
                    explicit_weight_candidates.append(p)
                else:
                    explicit_other_required.append(p)

            for p in explicit_other_required:
                if not _existsOrLink(base / p):
                    return False

            if explicit_weight_candidates:
                if not any(_existsOrLink(base / p) for p in explicit_weight_candidates):
                    return False

            # Core config signals (diffusers/transformers style).
            has_config = any(
                _existsOrLink(base / name)
                for name in ["model_index.json", "config.json", "preprocessor_config.json"]
            )
            if not has_config:
                # some repos keep config nested; be permissive
                try:
                    has_config = any(base.rglob("config.json")) or any(base.rglob("model_index.json"))
                except Exception:
                    has_config = False
            if not has_config:
                return False

            # Core weights: accept either safetensors or bin anywhere under snapshot.
            has_weights = False
            try:
                has_weights = any(base.rglob("*.safetensors")) or any(base.rglob("*.bin"))
            except Exception:
                has_weights = False
            if not has_weights:
                return False

            return True

        def _find_complete_snapshot(repo_id: str, patterns: list[str]) -> Path | None:
            """Return the newest *complete* snapshot dir, if any.

            Important: HuggingFace cache may contain multiple snapshot folders,
            and the newest one can be incomplete (e.g., interrupted download).
            """
            try:
                hf_cache = self._paths.hfCacheDir.resolve()
                models_dir = (hf_cache / "hub" / f"models--{repo_id.replace('/', '--')}").resolve()
                snapshots = models_dir / "snapshots"
                if not snapshots.exists():
                    return None

                candidates: list[Path] = []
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
                for snap in candidates:
                    if _isSnapshotComplete(snap, patterns):
                        return snap
                return None
            except Exception:
                return None

        # Check HuggingFace cache directory
        if item.hfRepoId:
            hf_cache = self._paths.hfCacheDir.resolve()
            models_dir = (hf_cache / "hub" / f"models--{item.hfRepoId.replace('/', '--')}").resolve()
            allow = list(item.hfAllowPatterns or [])

            snap = _find_complete_snapshot(item.hfRepoId, allow)
            if snap is not None and snap.exists():
                return True

            # Fallback: if user manually copied files into the repo folder (no snapshots),
            # consider it complete when patterns are satisfied there.
            if models_dir.exists():
                return _isSnapshotComplete(models_dir, allow)

        return False

    def _reverifyAllModels(self) -> None:
        """Re-verify download states for all catalog models after path change."""
        any_state_updated = False
        for item in self._catalog_items:
            model_id = str(item.id)
            state = self._snapshot.downloads.get(model_id)

            # Check if files are complete at the new location
            is_complete = self._verifyModelCompleteness(model_id, item)

            if is_complete:
                # Mark as completed if not already
                if state is None or state.status != "completed":
                    if state is None:
                        state = self._getOrInitState(model_id, item)
                    completed_state = state.withProgress(
                        bytes_downloaded=state.totalBytes if state.totalBytes > 0 else 1,
                        total_bytes=state.totalBytes if state.totalBytes > 0 else 1,
                        speed_bps=0.0,
                        status="completed",
                    )
                    self._snapshot.downloads[model_id] = completed_state
                    any_state_updated = True
                    self.downloadStateChanged.emit(model_id, self._toDownloadVM(completed_state))
            else:
                # Files not found at new location - reset to not_started if was completed
                if state is not None and state.status == "completed":
                    new_state = state.withProgress(
                        bytes_downloaded=0,
                        total_bytes=state.totalBytes,
                        speed_bps=0.0,
                        status="not_started",
                    )
                    self._snapshot.downloads[model_id] = new_state
                    any_state_updated = True
                    self.downloadStateChanged.emit(model_id, self._toDownloadVM(new_state))

        if any_state_updated:
            self._saveStateThrottled()

