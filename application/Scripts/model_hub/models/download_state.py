from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class DownloadState:
    modelId: str
    status: str  # not_started/downloading/paused/completed/failed
    progressKind: str  # bytes | files
    bytesDownloaded: int
    totalBytes: int
    speedBytesPerSec: float
    partFilePath: str
    finalFilePath: str
    updatedAt: str
    errorMessage: str
    currentFileName: str  # Current file being downloaded
    currentFileBytes: int  # Bytes downloaded for current file
    currentFileTotalBytes: int  # Total bytes for current file

    @staticmethod
    def initial(model_id: str, part_path: str = "", final_path: str = "") -> "DownloadState":
        return DownloadState(
            modelId=model_id,
            status="not_started",
            progressKind="bytes",
            bytesDownloaded=0,
            totalBytes=0,
            speedBytesPerSec=0.0,
            partFilePath=part_path,
            finalFilePath=final_path,
            updatedAt=_now_iso(),
            errorMessage="",
            currentFileName="",
            currentFileBytes=0,
            currentFileTotalBytes=0,
        )

    def withProgress(
        self,
        *,
        bytes_downloaded: int,
        total_bytes: int,
        speed_bps: float,
        status: str,
        progress_kind: str | None = None,
    ) -> "DownloadState":
        return DownloadState(
            modelId=self.modelId,
            status=status,
            progressKind=progress_kind or self.progressKind,
            bytesDownloaded=max(0, int(bytes_downloaded)),
            totalBytes=max(0, int(total_bytes)),
            speedBytesPerSec=float(speed_bps),
            partFilePath=self.partFilePath,
            finalFilePath=self.finalFilePath,
            updatedAt=_now_iso(),
            errorMessage=self.errorMessage,
            currentFileName=self.currentFileName,
            currentFileBytes=self.currentFileBytes,
            currentFileTotalBytes=self.currentFileTotalBytes,
        )

    def withError(self, message: str) -> "DownloadState":
        return DownloadState(
            modelId=self.modelId,
            status="failed",
            progressKind=self.progressKind,
            bytesDownloaded=self.bytesDownloaded,
            totalBytes=self.totalBytes,
            speedBytesPerSec=0.0,
            partFilePath=self.partFilePath,
            finalFilePath=self.finalFilePath,
            updatedAt=_now_iso(),
            errorMessage=message,
            currentFileName="",
            currentFileBytes=0,
            currentFileTotalBytes=0,
        )

    def withFinalPath(self, final_path: str) -> "DownloadState":
        return DownloadState(
            modelId=self.modelId,
            status=self.status,
            progressKind=self.progressKind,
            bytesDownloaded=self.bytesDownloaded,
            totalBytes=self.totalBytes,
            speedBytesPerSec=self.speedBytesPerSec,
            partFilePath=self.partFilePath,
            finalFilePath=str(final_path or ""),
            updatedAt=_now_iso(),
            errorMessage=self.errorMessage,
            currentFileName=self.currentFileName,
            currentFileBytes=self.currentFileBytes,
            currentFileTotalBytes=self.currentFileTotalBytes,
        )

    def withFileProgress(
        self,
        *,
        current_file_name: str,
        current_file_bytes: int,
        current_file_total_bytes: int,
    ) -> "DownloadState":
        return DownloadState(
            modelId=self.modelId,
            status=self.status,
            progressKind=self.progressKind,
            bytesDownloaded=self.bytesDownloaded,
            totalBytes=self.totalBytes,
            speedBytesPerSec=self.speedBytesPerSec,
            partFilePath=self.partFilePath,
            finalFilePath=self.finalFilePath,
            updatedAt=_now_iso(),
            errorMessage=self.errorMessage,
            currentFileName=str(current_file_name),
            currentFileBytes=max(0, int(current_file_bytes)),
            currentFileTotalBytes=max(0, int(current_file_total_bytes)),
        )

    def toJson(self) -> dict[str, Any]:
        return {
            "modelId": self.modelId,
            "status": self.status,
            "progressKind": self.progressKind,
            "bytesDownloaded": self.bytesDownloaded,
            "totalBytes": self.totalBytes,
            "speedBytesPerSec": self.speedBytesPerSec,
            "partFilePath": self.partFilePath,
            "finalFilePath": self.finalFilePath,
            "updatedAt": self.updatedAt,
            "errorMessage": self.errorMessage,
            "currentFileName": self.currentFileName,
            "currentFileBytes": self.currentFileBytes,
            "currentFileTotalBytes": self.currentFileTotalBytes,
        }

    @staticmethod
    def fromMapping(raw: Mapping[str, Any], model_id: str) -> "DownloadState":
        return DownloadState(
            modelId=model_id,
            status=str(raw.get("status", "not_started")),
            progressKind=str(raw.get("progressKind", "bytes")),
            bytesDownloaded=int(raw.get("bytesDownloaded", 0) or 0),
            totalBytes=int(raw.get("totalBytes", 0) or 0),
            speedBytesPerSec=float(raw.get("speedBytesPerSec", 0.0) or 0.0),
            partFilePath=str(raw.get("partFilePath", "")),
            finalFilePath=str(raw.get("finalFilePath", "")),
            updatedAt=str(raw.get("updatedAt", _now_iso())),
            errorMessage=str(raw.get("errorMessage", "")),
            currentFileName=str(raw.get("currentFileName", "")),
            currentFileBytes=int(raw.get("currentFileBytes", 0) or 0),
            currentFileTotalBytes=int(raw.get("currentFileTotalBytes", 0) or 0),
        )

