from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelListItemVM:
    id: str
    title: str
    tag: str


@dataclass(frozen=True, slots=True)
class ModelDetailsVM:
    id: str
    title: str
    tag: str
    description: str
    fileSizeText: str
    vramText: str
    estTimeText: str
    downloadButtonText: str
    downloadEnabled: bool


@dataclass(frozen=True, slots=True)
class DownloadStateVM:
    id: str
    status: str  # not_started/downloading/paused/completed/failed
    progressKind: str  # bytes/files
    done: int
    total: int
    speedText: str
    detailText: str
    errorText: str
    currentFileName: str  # Current file being downloaded
    currentFilePercent: int  # 0-100, percentage of current file downloaded

