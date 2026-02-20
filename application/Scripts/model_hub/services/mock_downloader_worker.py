from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot


@dataclass(frozen=True, slots=True)
class MockDownloadJob:
    modelId: str
    partPath: Path
    finalPath: Path
    totalBytes: int
    startBytes: int


class MockDownloaderWorker(QObject):
    """Runs in a dedicated QThread and performs file IO (mock download)."""

    progress = pyqtSignal(str, int, int, float)  # modelId, bytes, total, speedBps
    fileProgress = pyqtSignal(str, str, int, int)  # modelId, fileName, bytesDownloaded, totalBytes
    finished = pyqtSignal(str, str)  # modelId, finalPath
    error = pyqtSignal(str, str)  # modelId, message

    def __init__(self) -> None:
        super().__init__()
        self._paused = False
        self._cancelled = False
        self._job: MockDownloadJob | None = None
        self._file = None
        self._bytes_done = 0
        self._total = 0
        self._last_report_at = 0.0
        self._last_bytes = 0

        # File-level progress tracking
        self._mock_files: list[tuple[str, int]] = []  # [(filename, size), ...]
        self._current_file_index = 0
        self._current_file_bytes = 0

        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._tick)

    @pyqtSlot(object)
    def start(self, job: MockDownloadJob) -> None:
        # Reset state and start timer-driven download so pause/resume signals can be processed.
        self._cleanupFileHandle()
        self._job = job
        self._paused = False
        self._cancelled = False
        self._bytes_done = max(0, int(job.startBytes))
        self._total = max(0, int(job.totalBytes))
        self._last_report_at = monotonic()
        self._last_bytes = self._bytes_done

        # Generate mock file list (simulate 10-15 files with varying sizes)
        self._mock_files = self._generateMockFiles(self._total)
        self._current_file_index = 0
        self._current_file_bytes = 0

        try:
            job.partPath.parent.mkdir(parents=True, exist_ok=True)
            if not job.partPath.exists():
                job.partPath.touch()

            self._file = job.partPath.open("ab")
            self._timer.start()
        except Exception as exc:  # noqa: BLE001
            self._timer.stop()
            self._cleanupFileHandle()
            self.error.emit(job.modelId, str(exc))

    @pyqtSlot()
    def pause(self) -> None:
        self._paused = True

    @pyqtSlot()
    def resume(self) -> None:
        self._paused = False

    @pyqtSlot()
    def cancel(self) -> None:
        self._cancelled = True
        self._paused = False

    def _tick(self) -> None:
        job = self._job
        f = self._file
        if job is None or f is None:
            self._timer.stop()
            return
        if self._cancelled:
            self._timer.stop()
            self._cleanupFileHandle()
            return
        if self._paused:
            return

        try:
            if self._bytes_done >= self._total:
                self._finish(job)
                return

            remaining = self._total - self._bytes_done
            # To avoid writing multi-GB files in mock mode, we decouple:
            # - **simulated bytes**: used for progress and state persistence
            # - **disk bytes**: minimal bytes written to keep a tangible .part file
            simulated_step = min(8 * 1024 * 1024, remaining)  # 8MB per tick (simulated)
            disk_step = min(64 * 1024, simulated_step)  # 64KB per tick (actual IO)
            f.write(b"\0" * disk_step)
            f.flush()
            self._bytes_done += simulated_step

            # Update file-level progress
            self._updateFileProgress(job.modelId, simulated_step)

            now = monotonic()
            dt = now - self._last_report_at
            if dt >= 0.25 or self._bytes_done >= self._total:
                speed = (self._bytes_done - self._last_bytes) / max(dt, 1e-6)
                self.progress.emit(job.modelId, self._bytes_done, self._total, float(speed))
                self._last_report_at = now
                self._last_bytes = self._bytes_done
        except Exception as exc:  # noqa: BLE001
            self._timer.stop()
            self._cleanupFileHandle()
            self.error.emit(job.modelId, str(exc))

    def _finish(self, job: MockDownloadJob) -> None:
        self._timer.stop()
        self._cleanupFileHandle()
        try:
            try:
                if job.finalPath.exists():
                    job.finalPath.unlink()
            except OSError:
                pass
            job.partPath.replace(job.finalPath)
            self.finished.emit(job.modelId, job.finalPath.as_posix())
        except Exception as exc:  # noqa: BLE001
            self.error.emit(job.modelId, str(exc))

    def _cleanupFileHandle(self) -> None:
        if self._file is None:
            return
        try:
            self._file.close()
        except Exception:
            pass
        self._file = None

    def _generateMockFiles(self, total_bytes: int) -> list[tuple[str, int]]:
        """Generate a list of mock files with varying sizes."""
        import random

        file_templates = [
            "model_index.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "text_encoder/pytorch_model.bin",
            "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "feature_extractor/preprocessor_config.json",
        ]

        files = []
        remaining = total_bytes
        num_files = min(len(file_templates), 12)

        for i in range(num_files):
            if i == num_files - 1:
                # Last file gets all remaining bytes
                size = remaining
            else:
                # Random size between 10MB and 500MB
                min_size = min(10 * 1024 * 1024, remaining // (num_files - i))
                max_size = min(500 * 1024 * 1024, remaining // (num_files - i))
                size = random.randint(min_size, max_size)
                remaining -= size

            files.append((file_templates[i], size))

        return files

    def _updateFileProgress(self, model_id: str, bytes_added: int) -> None:
        """Update file-level progress tracking."""
        if not self._mock_files or self._current_file_index >= len(self._mock_files):
            return

        self._current_file_bytes += bytes_added

        current_file_name, current_file_size = self._mock_files[self._current_file_index]

        # Check if current file is complete
        if self._current_file_bytes >= current_file_size:
            # Emit completion for current file
            self.fileProgress.emit(model_id, current_file_name, current_file_size, current_file_size)

            # Move to next file
            self._current_file_index += 1
            self._current_file_bytes = 0

            # Emit start of next file if available
            if self._current_file_index < len(self._mock_files):
                next_file_name, next_file_size = self._mock_files[self._current_file_index]
                self.fileProgress.emit(model_id, next_file_name, 0, next_file_size)
        else:
            # Emit progress for current file
            self.fileProgress.emit(
                model_id, current_file_name, self._current_file_bytes, current_file_size
            )

