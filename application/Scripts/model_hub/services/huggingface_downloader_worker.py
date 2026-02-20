from __future__ import annotations

import fnmatch
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from time import sleep

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot


@dataclass(frozen=True, slots=True)
class HuggingFaceDownloadJob:
    modelId: str
    repoId: str
    revision: str
    localDir: Path
    cacheDir: Path
    allowPatterns: list[str]
    ignorePatterns: list[str]


class HuggingFaceDownloaderWorker(QObject):
    """Download a HuggingFace repo snapshot to localDir in a background thread.

    Notes:
    - Uses huggingface_hub for resume/caching, so interrupted downloads can resume.
    - Pause/cancel are cooperative and checked between files (not mid-file).
    - Emits progress in **files** units: (done_files, total_files).
    """

    progress = pyqtSignal(str, int, int, float)  # modelId, doneFiles, totalFiles, speedBps(0)
    fileProgress = pyqtSignal(str, str, int, int)  # modelId, fileName, bytesDownloaded, totalBytes
    finished = pyqtSignal(str, str)  # modelId, finalPath(localDir)
    error = pyqtSignal(str, str)  # modelId, message

    def __init__(self) -> None:
        super().__init__()
        self._paused = threading.Event()
        self._cancelled = threading.Event()
        self._thread: threading.Thread | None = None

    @pyqtSlot(object)
    def start(self, job: HuggingFaceDownloadJob) -> None:
        if self._thread and self._thread.is_alive():
            self.error.emit(job.modelId, "HuggingFaceDownloader: 任务已在运行中")
            return
        self._paused.clear()
        self._cancelled.clear()
        self._thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        self._thread.start()

    @pyqtSlot()
    def pause(self) -> None:
        self._paused.set()

    @pyqtSlot()
    def resume(self) -> None:
        self._paused.clear()

    @pyqtSlot()
    def cancel(self) -> None:
        self._cancelled.set()
        self._paused.clear()

    @staticmethod
    def _injectHfEnv() -> Path:
        """Ensure HF_* cache env vars point to AppConfigStore paths.

        Returns the huggingface cache root (i.e. <cacheDir>/huggingface).
        """
        scripts_root = Path(__file__).resolve().parents[2]
        if str(scripts_root) not in sys.path:
            sys.path.insert(0, str(scripts_root))

        from shared.app_config import AppConfigStore  # noqa: E402

        store = AppConfigStore()
        cfg = store.applyHuggingFaceEnv()
        return cfg.huggingfaceCacheDir

    def _run(self, job: HuggingFaceDownloadJob) -> None:
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except Exception as exc:  # noqa: BLE001
            self.error.emit(job.modelId, f"缺少 huggingface_hub 依赖：{exc}")
            return

        try:
            # Unify with guidance-side HF cache structure:
            # <cacheDir>/huggingface/hub/models--<org>--<name>/...
            hf_cache_root = self._injectHfEnv()
            hub_cache_dir = (hf_cache_root / "hub").resolve()
            hub_cache_dir.mkdir(parents=True, exist_ok=True)

            api = HfApi()
            files = api.list_repo_files(repo_id=job.repoId, revision=job.revision)
            # Skip LFS pointer metadata and keep only actual files.
            files = [f for f in files if f and not f.endswith(".gitattributes")]

            allow = [str(x).strip() for x in (job.allowPatterns or []) if str(x).strip()]
            ignore = [str(x).strip() for x in (job.ignorePatterns or []) if str(x).strip()]

            def _matches_any(name: str, patterns: list[str]) -> bool:
                return any(fnmatch.fnmatch(name, p) for p in patterns)

            if allow:
                files = [f for f in files if _matches_any(f, allow)]
            if ignore:
                files = [f for f in files if not _matches_any(f, ignore)]
            total = len(files)
            done = 0

            for filename in files:
                if self._cancelled.is_set():
                    return
                while self._paused.is_set() and (not self._cancelled.is_set()):
                    sleep(0.1)
                if self._cancelled.is_set():
                    return

                # Get file size from API to estimate progress
                try:
                    file_info = api.repo_info(repo_id=job.repoId, revision=job.revision, files_metadata=True)
                    file_size = 0
                    for sibling in getattr(file_info, 'siblings', []):
                        if getattr(sibling, 'rfilename', None) == filename:
                            file_size = getattr(sibling, 'size', 0)
                            break

                    # Emit start of file download
                    self.fileProgress.emit(job.modelId, filename, 0, file_size)
                except Exception:
                    # If we can't get file size, just emit with 0
                    self.fileProgress.emit(job.modelId, filename, 0, 0)

                # Resume download is handled by huggingface_hub internally.
                hf_hub_download(
                    repo_id=job.repoId,
                    filename=filename,
                    revision=job.revision,
                    cache_dir=str(hub_cache_dir),
                    resume_download=True,
                )

                # Emit completion of file download
                try:
                    if file_size > 0:
                        self.fileProgress.emit(job.modelId, filename, file_size, file_size)
                except Exception:
                    pass

                done += 1
                self.progress.emit(job.modelId, done, total, 0.0)

            repo_dir = hub_cache_dir / f"models--{job.repoId.replace('/', '--')}"
            self.finished.emit(job.modelId, repo_dir.as_posix())
        except Exception as exc:  # noqa: BLE001
            self.error.emit(job.modelId, str(exc))

