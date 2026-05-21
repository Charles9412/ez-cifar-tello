from __future__ import annotations

import cv2


def _require_djitellopy():
    try:
        from djitellopy import Tello  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "djitellopy is not installed. Install dependencies with "
            "`pip install -r requirements.txt` inside your virtual environment."
        ) from exc
    return Tello


class TelloCamera:
    def __init__(self, timeout_seconds: int) -> None:
        tello_cls = _require_djitellopy()
        self._tello = tello_cls()
        self._tello.RESPONSE_TIMEOUT = timeout_seconds
        self._frame_reader = None
        self._is_flying = False

    def connect(self) -> None:
        self._tello.connect()

    def get_battery(self) -> int:
        return int(self._tello.get_battery())

    def start_stream(self) -> None:
        self._tello.streamoff()
        self._tello.streamon()
        self._frame_reader = self._tello.get_frame_read()

    def takeoff(self) -> None:
        self._tello.takeoff()
        self._is_flying = True

    def land(self) -> None:
        if not self._is_flying:
            return
        self._tello.land()
        self._is_flying = False

    def get_frame(self):
        if self._frame_reader is None:
            raise RuntimeError("Video stream has not been started.")
        # djitellopy decodes frames with PIL, which produces RGB arrays.
        # Convert once here so the rest of the app can use OpenCV-style BGR.
        return cv2.cvtColor(self._frame_reader.frame, cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        try:
            self.land()
        except Exception:
            pass
        try:
            self._tello.streamoff()
        except Exception:
            pass
        try:
            self._tello.end()
        except Exception:
            pass
