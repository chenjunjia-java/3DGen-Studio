from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PyQt6.QtCore import QObject, QProcess, QTimer, pyqtSignal


@dataclass(frozen=True, slots=True)
class HfSnapshotSpec:
    jobId: str
    repoId: str
    revision: str
    modelRoot: Path
    targetDir: Path
    repoType: str = "model"


class HfSnapshotDownloadRunner(QObject):
    """Download a HuggingFace repo snapshot in a subprocess (resume supported).

    The subprocess emits JSONL events to stdout. This runner parses those events
    and exposes them as Qt signals for the UI/controller.
    """

    started = pyqtSignal(str)  # jobId
    stageChanged = pyqtSignal(str, str)  # jobId, stageName
    progressChanged = pyqtSignal(str, int, int)  # jobId, currentBytes, totalBytes
    logEmitted = pyqtSignal(str, str, str)  # jobId, level, message
    errorEmitted = pyqtSignal(str, str, str)  # jobId, message, details
    finished = pyqtSignal(str, int)  # jobId, exitCode
    localDirReady = pyqtSignal(str, str)  # jobId, localDir

    def __init__(self, *, project_root: Path, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._proc = QProcess(self)
        self._buf = ""
        self._job_id: str | None = None

        self._proc.readyReadStandardOutput.connect(self._onStdout)
        self._proc.readyReadStandardError.connect(self._onStderr)
        self._proc.finished.connect(self._onFinished)  # type: ignore[arg-type]

        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._onKillTimeout)

    def isRunning(self) -> bool:
        return self._proc.state() != QProcess.ProcessState.NotRunning

    def start(self, spec: HfSnapshotSpec) -> None:
        if self.isRunning():
            raise RuntimeError("HfSnapshotDownloadRunner: already running")

        worker = (
            self._project_root
            / "application"
            / "Scripts"
            / "model_hub"
            / "services"
            / "hf_download_worker_main.py"
        )
        if not worker.exists():
            raise FileNotFoundError(f"HF download worker not found: {worker}")

        spec.targetDir.mkdir(parents=True, exist_ok=True)

        self._job_id = spec.jobId
        self._buf = ""

        args = [
            str(worker),
            "--job-id",
            spec.jobId,
            "--repo-id",
            spec.repoId,
            "--revision",
            spec.revision,
            "--repo-type",
            spec.repoType,
            "--model-root",
            str(spec.modelRoot),
            "--target-dir",
            str(spec.targetDir),
        ]

        self._proc.setProgram(sys.executable)
        self._proc.setArguments(args)
        self._proc.setWorkingDirectory(str(self._project_root))
        self._proc.start()
        if not self._proc.waitForStarted(3000):
            raise RuntimeError("HfSnapshotDownloadRunner: failed to start worker")
        self.started.emit(spec.jobId)

    def stop(self) -> None:
        if not self.isRunning():
            return
        self._proc.terminate()
        self._kill_timer.start(2500)

    def _onKillTimeout(self) -> None:
        if self.isRunning():
            self._proc.kill()

    def _onStdout(self) -> None:
        data = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not data:
            return
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            self._handleLine(line)

    def _onStderr(self) -> None:
        data = bytes(self._proc.readAllStandardError()).decode("utf-8", errors="replace")
        if not data:
            return
        job_id = self._job_id or ""
        for raw in data.splitlines():
            msg = raw.strip()
            if msg:
                self.logEmitted.emit(job_id, "stderr", msg)

    def _handleLine(self, line: str) -> None:
        job_id = self._job_id or ""
        try:
            ev = json.loads(line)
            if not isinstance(ev, dict):
                return
            ev_type = str(ev.get("type", ""))
            ev_job = str(ev.get("jobId", job_id))
            if ev_type == "stage":
                self.stageChanged.emit(ev_job, str(ev.get("name", "")))
            elif ev_type == "progress":
                self.progressChanged.emit(
                    ev_job, int(ev.get("current", 0) or 0), int(ev.get("total", 0) or 0)
                )
            elif ev_type == "artifact":
                kind = str(ev.get("kind", ""))
                value = str(ev.get("path", ""))
                if kind == "local_dir":
                    self.localDirReady.emit(ev_job, value)
            elif ev_type == "log":
                self.logEmitted.emit(ev_job, str(ev.get("level", "")), str(ev.get("message", "")))
            elif ev_type == "error":
                self.errorEmitted.emit(
                    ev_job, str(ev.get("message", "")), str(ev.get("details", ""))
                )
            else:
                self.logEmitted.emit(ev_job, "debug", line)
        except Exception:
            self.logEmitted.emit(job_id, "stdout", line)

    def _onFinished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:  # noqa: ANN001
        self._kill_timer.stop()
        job_id = self._job_id or ""
        self._job_id = None
        self.finished.emit(job_id, int(exit_code))

