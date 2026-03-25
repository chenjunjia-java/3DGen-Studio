from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PyQt6.QtCore import QObject, QProcess, QTimer, pyqtSignal


@dataclass(frozen=True, slots=True)
class DS3DJobSpec:
    jobId: str
    imagePath: Path
    configPath: Path
    modelRoot: Path
    outputDir: Path
    gpu: str = "0"
    mode: str = "train"  # train/test/export
    preprocessOnly: bool = False
    enableBgRemove: bool = True
    enableDepth: bool = True
    enableNormal: bool = True
    enableBlip: bool = True
    overrides: list[str] = None  # type: ignore[assignment]

    # Export configuration (used when mode="export")
    exportRemeshType: str = "none"  # none/triangle/quad
    exportVertexCount: int = -1  # -1 means keep original
    exportSmoothIter: int = 2
    exportCreaseAngle: float = -1.0  # -1 means auto
    exportAlignToBoundaries: bool = False
    exportFormat: str = "obj-mtl"  # obj-mtl or obj
    exportTextureSize: int = 1024
    exportSaveName: str = "model"
    # Resume from checkpoint for export mode
    resumeCheckpoint: Optional[Path] = None

    def __post_init__(self) -> None:
        # dataclass with default list needs normalization
        object.__setattr__(self, "overrides", list(self.overrides or []))


class DS3DJobRunner(QObject):
    """Run DS3D jobs as a subprocess and stream JSONL events via signals.

    This is intended to be used by the Model Hub UI layer:
    - UI triggers start(spec)
    - UI subscribes to signals to update progress
    - UI can cancel via stop()
    """

    started = pyqtSignal(str)  # jobId
    stageChanged = pyqtSignal(str, str)  # jobId, stageName
    progressChanged = pyqtSignal(str, str, int, int, str)  # jobId, stage, current, total, message
    artifactEmitted = pyqtSignal(str, str, str)  # jobId, kind, pathOrValue
    renderPortEmitted = pyqtSignal(str, int)  # jobId, port
    previewFrameEmitted = pyqtSignal(str, object)  # jobId, {"meta": dict, "jpeg": bytes}
    logEmitted = pyqtSignal(str, str, str)  # jobId, level, message
    errorEmitted = pyqtSignal(str, str, str)  # jobId, message, details
    finished = pyqtSignal(str, int)  # jobId, exitCode

    def __init__(self, *, project_root: Path, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._proc = QProcess(self)
        self._stdout_buf = ""
        self._current_job_id: str | None = None
        # Guard against unbounded stdout growth (e.g. progress bars using '\r' without '\n').
        self._stdout_buf_max_chars = 2 * 1024 * 1024  # ~2MB of decoded text

        self._proc.readyReadStandardOutput.connect(self._onStdout)
        self._proc.readyReadStandardError.connect(self._onStderr)
        self._proc.finished.connect(self._onFinished)  # type: ignore[arg-type]
        self._preview_sock: Optional[socket.socket] = None
        self._preview_port: int = 0
        self._preview_reader_thread: Optional[threading.Thread] = None
        self._preview_stop_event = threading.Event()
        self._preview_send_lock = threading.Lock()

        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._onKillTimeout)

    def isRunning(self) -> bool:
        return self._proc.state() != QProcess.ProcessState.NotRunning

    def start(self, spec: DS3DJobSpec) -> None:
        if self.isRunning():
            raise RuntimeError("DS3DJobRunner: process already running")

        worker_main = (
            self._project_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "worker_main.py"
        )
        if not worker_main.exists():
            raise FileNotFoundError(f"DS3D worker_main.py not found: {worker_main}")

        spec.outputDir.mkdir(parents=True, exist_ok=True)

        args: list[str] = [
            str(worker_main),
            "--job-id",
            spec.jobId,
            "--image",
            str(spec.imagePath),
            "--config",
            str(spec.configPath),
            "--model-root",
            str(spec.modelRoot),
            "--output",
            str(spec.outputDir),
            "--gpu",
            str(spec.gpu),
            "--mode",
            str(spec.mode),
            "--pp-depth",
            "1" if spec.enableDepth else "0",
            "--pp-normal",
            "1" if spec.enableNormal else "0",
            "--pp-blip",
            "1" if spec.enableBlip else "0",
            "--bg-remove",
            "1" if spec.enableBgRemove else "0",
        ]
        if spec.preprocessOnly:
            args.append("--preprocess-only")
        for ov in spec.overrides:
            args += ["--override", ov]

        # Export configuration
        if spec.mode == "export":
            args += [
                "--export-remesh-type", spec.exportRemeshType,
                "--export-vertex-count", str(spec.exportVertexCount),
                "--export-smooth-iter", str(spec.exportSmoothIter),
                "--export-crease-angle", str(spec.exportCreaseAngle),
                "--export-texture-size", str(spec.exportTextureSize),
                "--export-save-name", spec.exportSaveName,
            ]
            if spec.exportAlignToBoundaries:
                args.append("--export-align-to-boundaries")
            if spec.resumeCheckpoint:
                args += ["--resume-checkpoint", str(spec.resumeCheckpoint)]

        self._stdout_buf = ""
        self._current_job_id = spec.jobId
        self._preview_port = 0
        self._closePreviewSocket()

        self._proc.setProgram(sys.executable)
        self._proc.setArguments(args)
        # Working directory is not relied upon, but set it for predictable relative paths/logs.
        self._proc.setWorkingDirectory(str(self._project_root))
        self._proc.start()

        if not self._proc.waitForStarted(3000):
            raise RuntimeError("DS3DJobRunner: failed to start DS3D worker process")

        self.started.emit(spec.jobId)

    def stop(self) -> None:
        """Request the subprocess to stop. Escalate to kill after timeout."""
        if not self.isRunning():
            return
        self._closePreviewSocket()
        self._proc.terminate()
        self._kill_timer.start(2500)

    def sendPreviewRequest(self, payload: dict[str, Any]) -> bool:
        sock = self._preview_sock
        if sock is None and self._preview_port > 0:
            self._connectPreviewSocket(self._preview_port)
            sock = self._preview_sock
        if sock is None:
            return False
        try:
            line = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
            with self._preview_send_lock:
                if self._preview_sock is None:
                    return False
                self._preview_sock.sendall(line)
            return True
        except OSError:
            self._closePreviewSocket()
            return False

    def _onKillTimeout(self) -> None:
        if self.isRunning():
            self._proc.kill()

    def _onStdout(self) -> None:
        data = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not data:
            return
        # Normalize carriage returns so "single-line" progress bars don't explode the buffer.
        data = data.replace("\r", "\n")
        self._stdout_buf += data
        if len(self._stdout_buf) > int(self._stdout_buf_max_chars):
            # Keep only the tail; prefer cutting at a newline boundary if possible.
            tail = self._stdout_buf[-int(self._stdout_buf_max_chars // 4) :]
            cut = tail.rfind("\n")
            self._stdout_buf = tail[cut + 1 :] if cut >= 0 else tail
            job_id = self._current_job_id or ""
            self.logEmitted.emit(job_id, "warn", "stdout 输出过多，已截断缓冲区以防卡死。")
        while "\n" in self._stdout_buf:
            line, self._stdout_buf = self._stdout_buf.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            self._handleJsonlLine(line)

    def _onStderr(self) -> None:
        # We still forward stderr as log events so UI can show diagnostics.
        data = bytes(self._proc.readAllStandardError()).decode("utf-8", errors="replace")
        if not data:
            return
        job_id = self._current_job_id or ""
        for raw in data.splitlines():
            msg = raw.strip()
            if msg:
                self.logEmitted.emit(job_id, "stderr", msg)

    def _handleJsonlLine(self, line: str) -> None:
        job_id = self._current_job_id or ""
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
                    ev_job,
                    str(ev.get("stage", "")),
                    int(ev.get("current", 0) or 0),
                    int(ev.get("total", 0) or 0),
                    str(ev.get("message", "")),
                )
            elif ev_type == "artifact":
                self.artifactEmitted.emit(ev_job, str(ev.get("kind", "")), str(ev.get("path", "")))
            elif ev_type == "render_port":
                port = int(ev.get("port", 0) or 0)
                if port > 0:
                    self._preview_port = port
                    self.renderPortEmitted.emit(ev_job, port)
                    self._connectPreviewSocket(port)
            elif ev_type == "log":
                self.logEmitted.emit(ev_job, str(ev.get("level", "")), str(ev.get("message", "")))
            elif ev_type == "error":
                self.errorEmitted.emit(
                    ev_job, str(ev.get("message", "")), str(ev.get("details", ""))
                )
            else:
                # Unknown event types are forwarded as logs for visibility.
                self.logEmitted.emit(ev_job, "debug", line)
        except Exception:
            # Non-JSON output: forward as log to avoid losing info.
            self.logEmitted.emit(job_id, "stdout", line)

    def _onFinished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:  # noqa: ANN001
        self._kill_timer.stop()
        self._preview_port = 0
        self._closePreviewSocket()
        job_id = self._current_job_id or ""
        self._current_job_id = None
        self.finished.emit(job_id, int(exit_code))

    def _connectPreviewSocket(self, port: int) -> None:
        self._closePreviewSocket()
        try:
            sock = socket.create_connection(("127.0.0.1", int(port)), timeout=2.0)
            sock.settimeout(0.5)
            self._preview_sock = sock
            self._preview_stop_event.clear()
            self._preview_reader_thread = threading.Thread(
                target=self._previewReaderLoop,
                name="ds3d-preview-reader",
                daemon=True,
            )
            self._preview_reader_thread.start()
        except OSError:
            self._preview_sock = None

    def _closePreviewSocket(self) -> None:
        self._preview_stop_event.set()
        with self._preview_send_lock:
            if self._preview_sock is not None:
                try:
                    self._preview_sock.close()
                except OSError:
                    pass
            self._preview_sock = None
        self._preview_reader_thread = None

    def _previewReaderLoop(self) -> None:
        while not self._preview_stop_event.is_set():
            sock = self._preview_sock
            if sock is None:
                return
            try:
                header_len = _recv_exact(sock, 4)
                if header_len is None:
                    return
                hlen = struct.unpack(">I", header_len)[0]
                header_data = _recv_exact(sock, hlen)
                if header_data is None:
                    return
                payload_len = _recv_exact(sock, 4)
                if payload_len is None:
                    return
                plen = struct.unpack(">I", payload_len)[0]
                jpeg_data = _recv_exact(sock, plen)
                if jpeg_data is None:
                    return
                meta = json.loads(header_data.decode("utf-8"))
                self.previewFrameEmitted.emit(self._current_job_id or "", {"meta": meta, "jpeg": jpeg_data})
            except socket.timeout:
                continue
            except Exception:
                return


def _recv_exact(sock: socket.socket, size: int) -> Optional[bytes]:
    if size <= 0:
        return b""
    buf = b""
    while len(buf) < size:
        try:
            chunk = sock.recv(size - len(buf))
        except socket.timeout:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf += chunk
    return buf

