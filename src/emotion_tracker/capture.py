"""Video source abstraction.

Wraps cv2.VideoCapture so the rest of the app does not care whether frames
come from a webcam, a video file, or (later) a recorded session.
"""

from __future__ import annotations

from typing import Iterator, Union

import cv2

from .config import CaptureConfig


class VideoSource:
    """Context-managed video source yielding BGR frames.

    Usage:
        with VideoSource(source=0, config=cfg) as src:
            for frame in src.frames():
                ...
    """

    def __init__(self, source: Union[int, str], config: CaptureConfig) -> None:
        self.source = source
        self.config = config
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> "VideoSource":
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open video source {self.source!r}. "
                "If this is a webcam, check the camera index and grant camera "
                "permission to your terminal/IDE (macOS: System Settings > "
                "Privacy & Security > Camera)."
            )
        # Only meaningful for live cameras; harmless for files.
        if isinstance(self.source, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        return self

    def frames(self) -> Iterator["cv2.typing.MatLike"]:
        """Yield frames until the source is exhausted or stopped."""
        assert self._cap is not None, "VideoSource must be used as a context manager"
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            if self.config.flip_horizontal and isinstance(self.source, int):
                frame = cv2.flip(frame, 1)
            yield frame

    def __exit__(self, *exc) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
