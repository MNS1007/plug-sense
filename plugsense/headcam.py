"""Head camera (the iPhone through Continuity Camera): every frame, its arrival time, and an H.264 file.

The robot never sees this camera. It feeds only the caption baseline, so it is recorded at the
phone's own resolution and frame rate, outside the LeRobot dataset, by its own threads:
one reads frames as fast as the phone delivers them, one pipes them into ffmpeg.

Times are time.monotonic() at the moment OpenCV handed over the frame. Continuity Camera adds
a fixed delay on top of that (unmeasured); the sync check shows it against a clap.
"""
from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2

ENCODERS = {
    # hardware encoder: almost no CPU, so the 30 Hz teleop loop is not disturbed
    "videotoolbox": ["-c:v", "h264_videotoolbox", "-b:v", "16M", "-allow_sw", "1"],
    "x264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"],
}


class HeadCam:
    def __init__(self, index: int, width: int = 1920, height: int = 1080, fps: int = 30, encoder: str = "videotoolbox"):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found (brew install ffmpeg)")
        self.index, self.fps, self.encoder = index, fps, encoder
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.size: tuple[int, int] | None = None
        self.latest = None
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self._q: queue.Queue | None = None
        self._writer: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._times: list[float] = []
        self.dropped = 0
        threading.Thread(target=self._read_loop, daemon=True).start()
        t0 = time.monotonic()
        while self.size is None and time.monotonic() - t0 < 6.0:
            time.sleep(0.05)
        if self.size is None:
            raise RuntimeError(f"head camera {index} gives no frames (is the iPhone connected and unlocked?)")

    def _read_loop(self):
        while not self.stop_flag.is_set():
            ok, frame = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.005)
                continue
            if self.size is None:
                self.size = (frame.shape[1], frame.shape[0])
            with self.lock:
                self.latest = frame
                q = self._q
            if q is not None:
                try:
                    q.put_nowait((t, frame))
                except queue.Full:
                    self.dropped += 1  # the encoder fell behind: the frame is lost and its time is not logged

    def snapshot(self, path: Path) -> bool:
        with self.lock:
            frame = None if self.latest is None else self.latest.copy()
        return frame is not None and cv2.imwrite(str(path), frame)

    def start(self, path: Path) -> None:
        """Start writing every new frame to path (an .mp4)."""
        w, h = self.size
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", *ENCODERS[self.encoder], "-pix_fmt", "yuv420p", str(path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._times, self.dropped = [], 0
        q: queue.Queue = queue.Queue(maxsize=90)
        self._writer = threading.Thread(target=self._write_loop, args=(q, self._proc), daemon=True)
        self._writer.start()
        with self.lock:
            self._q = q

    def _write_loop(self, q: queue.Queue, proc: subprocess.Popen):
        while True:
            item = q.get()
            if item is None:
                break
            t, frame = item
            try:
                proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, ValueError):
                break
            self._times.append(t)

    def stop(self) -> list[float]:
        """Stop writing; returns the arrival time of every frame in the file, in order."""
        with self.lock:
            q, self._q = self._q, None
        if q is None:
            return []
        q.put(None)
        self._writer.join()
        self._proc.stdin.close()
        self._proc.wait(timeout=60)
        if self._proc.returncode != 0:
            print(f"[head] ffmpeg exited with {self._proc.returncode}; the head video may be damaged")
        return list(self._times)

    def close(self):
        self.stop()
        self.stop_flag.set()
        time.sleep(0.05)
        self.cap.release()
