from __future__ import annotations

import json
import socket
import struct
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from ds3d_api.events import EventEmitter
from ds3d_api.preprocess.pad_utils import processPreviewFrame


@dataclass(slots=True)
class PreviewRequest:
    requestId: int
    azimuthDeg: float
    elevationDeg: float
    distance: float
    fovyDeg: float
    width: int
    height: int
    numSamplesPerRay: int
    maxRayBatch: int
    isDragging: bool
    renderMode: str

    @staticmethod
    def from_payload(payload: dict) -> "PreviewRequest":
        render_mode = str(payload.get("renderMode", "rgb")).strip().lower() or "rgb"
        if render_mode not in {"rgb", "normal", "wireframe", "pbr"}:
            render_mode = "rgb"
        return PreviewRequest(
            requestId=int(payload.get("requestId", 0)),
            azimuthDeg=float(payload.get("azimuthDeg", 0.0)),
            elevationDeg=float(payload.get("elevationDeg", 0.0)),
            distance=float(payload.get("distance", 2.5)),
            fovyDeg=float(payload.get("fovyDeg", 40.0)),
            width=max(16, int(payload.get("width", 64))),
            height=max(16, int(payload.get("height", 64))),
            numSamplesPerRay=max(8, int(payload.get("numSamplesPerRay", 64))),
            maxRayBatch=max(4096, int(payload.get("maxRayBatch", 160000))),
            isDragging=bool(payload.get("isDragging", False)),
            renderMode=render_mode,
        )


class PreviewSocketServer:
    def __init__(self, emitter: EventEmitter, host: str = "127.0.0.1", port: int = 0) -> None:
        self._emitter = emitter
        self._host = host
        self._port = int(port)
        self._server_sock: Optional[socket.socket] = None
        self._client_sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._send_lock = threading.Lock()

        self._latest_request: Optional[PreviewRequest] = None
        self._last_camera_request: Optional[PreviewRequest] = None
        self._dragging_active: bool = False

    @property
    def port(self) -> int:
        return self._port

    def start(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self._host, self._port))
        server.listen(1)
        server.settimeout(0.5)
        self._server_sock = server
        self._port = int(server.getsockname()[1])
        self._emitter.render_port(self._port)

        self._thread = threading.Thread(target=self._serve_loop, name="ds3d-preview-socket", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._send_lock:
            if self._client_sock is not None:
                try:
                    self._client_sock.close()
                except OSError:
                    pass
                self._client_sock = None
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

    def popLatestRequest(self) -> Optional[PreviewRequest]:
        with self._state_lock:
            req = self._latest_request
            self._latest_request = None
            return req

    def isDraggingActive(self) -> bool:
        with self._state_lock:
            return self._dragging_active

    def getLastCameraRequest(self) -> Optional[PreviewRequest]:
        with self._state_lock:
            return self._last_camera_request

    def sendFrame(
        self,
        *,
        image: np.ndarray,
        request_id: int,
        is_dragging: bool,
        error: str = "",
        jpeg_quality: int = 75,
        preview_width: int | None = None,
        preview_height: int | None = None,
    ) -> None:
        """Send a rendered frame to the preview client.

        Args:
            image: Rendered RGB frame (square, from algorithm)
            request_id: Request ID for tracking
            is_dragging: Whether user is currently dragging
            error: Error message if any
            jpeg_quality: JPEG encoding quality
            preview_width: Target preview width (uses last request if not provided)
            preview_height: Target preview height (uses last request if not provided)
        """
        client = self._client_sock
        if client is None:
            return

        # Get preview dimensions from last request if not provided
        if preview_width is None or preview_height is None:
            last_req = self.getLastCameraRequest()
            if last_req is not None:
                preview_width = preview_width or last_req.width
                preview_height = preview_height or last_req.height
            else:
                preview_width = preview_width or image.shape[1]
                preview_height = preview_height or image.shape[0]

        # Process frame: resize to preview window size
        output_image = image
        try:
            output_image = processPreviewFrame(
                renderedFrame=image,
                previewWidth=preview_width,
                previewHeight=preview_height,
            )
        except Exception as e:
            self._emitter.log("warning", f"[PreviewSocket] Frame processing failed: {e}")

        try:
            jpeg = _encode_jpeg(output_image, quality=jpeg_quality)
            header = {
                "type": "preview_frame",
                "requestId": int(request_id),
                "isDragging": bool(is_dragging),
                "width": int(output_image.shape[1]),
                "height": int(output_image.shape[0]),
                "error": str(error or ""),
            }
            header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
            packet = (
                struct.pack(">I", len(header_bytes))
                + header_bytes
                + struct.pack(">I", len(jpeg))
                + jpeg
            )
            with self._send_lock:
                if self._client_sock is not None:
                    self._client_sock.sendall(packet)
        except OSError:
            with self._send_lock:
                if self._client_sock is not None:
                    try:
                        self._client_sock.close()
                    except OSError:
                        pass
                    self._client_sock = None

    def _serve_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._server_sock is None:
                return
            try:
                client, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return

            with self._send_lock:
                if self._client_sock is not None:
                    try:
                        self._client_sock.close()
                    except OSError:
                        pass
                self._client_sock = client

            client.settimeout(0.5)
            self._recv_client_loop(client)

    def _recv_client_loop(self, client: socket.socket) -> None:
        buf = b""
        while not self._stop_event.is_set():
            try:
                chunk = client.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                self._handle_request_payload(payload)

    def _handle_request_payload(self, payload: dict) -> None:
        if str(payload.get("type", "")) != "preview_request":
            return
        req = PreviewRequest.from_payload(payload)
        with self._state_lock:
            self._latest_request = req
            self._last_camera_request = req
            self._dragging_active = bool(req.isDragging)


def _encode_jpeg(image: np.ndarray, quality: int = 75) -> bytes:
    img = image
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img, mode="RGB")
    from io import BytesIO

    bio = BytesIO()
    pil.save(bio, format="JPEG", quality=max(20, min(95, int(quality))), optimize=False)
    return bio.getvalue()
