"""The media folder: finished videos, and the images asked for as links.

A file is `<32 hex digits>.<extension>`; a video has a `.meta` file of the same stem beside it, its API object, so it
outlives the job, the model and the server."""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "webm": "video/webm",
        "avi": "video/x-msvideo", "mp4": "video/mp4"}
NAME = re.compile(rf"[0-9a-f]{{32}}\.(?:{'|'.join(MIME)})")
STEM = re.compile(r"[0-9a-f]{32}")
CLEAN_EVERY_S = 60.0


class MediaStore:
    def __init__(self, folder: str, base_url: str = "", ttl: float = 0):
        self.folder, self.base_url, self.ttl = Path(folder), base_url, ttl
        self.lock = threading.Lock()
        self.cleaned = 0.0

    def _write(self, name: str, data: bytes) -> None:
        """Whole or not at all: a reader never meets half a file."""
        self.folder.mkdir(parents=True, exist_ok=True)
        part = self.folder / f"{name}.{secrets.token_hex(4)}.part"
        try:
            part.write_bytes(data)
            os.replace(part, self.folder / name)
        finally:
            part.unlink(missing_ok=True)

    def save(self, data: bytes, extension: str, stem: str | None = None) -> str:
        """Write one file and return its name."""
        self.clean()
        name = f"{stem or secrets.token_hex(16)}.{extension}"
        self._write(name, data)
        return name

    def save_video(self, data: bytes, extension: str, stem: str, video: dict) -> str:
        """Write a finished video, then its object: a video with an object always has its file."""
        name = self.save(data, extension, stem)
        self._write(f"{stem}.meta", json.dumps({"video": {**video, "file": name}, "file": name},
                                               ensure_ascii=False).encode())
        return name

    def _fresh(self, path: Path) -> bool:
        try:
            return not self.ttl or time.time() - path.stat().st_mtime < self.ttl
        except OSError:
            return False

    def path(self, name: str) -> Path | None:
        """The file of that name, or None: a name of another form, no such file, or one past its time."""
        self.clean()
        path = self.folder / name
        return path if NAME.fullmatch(name) and path.is_file() and self._fresh(path) else None

    def video(self, stem: str) -> dict | None:
        """The stored object of a video whose file is still there."""
        if not STEM.fullmatch(stem):
            return None
        try:
            meta = json.loads((self.folder / f"{stem}.meta").read_text(encoding="utf-8"))
            video, name = meta["video"], meta["file"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return video if isinstance(video, dict) and isinstance(name, str) and self.path(name) else None

    def videos(self) -> list[dict]:
        found = (self.video(p.stem) for p in self.folder.glob("*.meta"))
        return [v for v in found if v is not None]

    def delete_video(self, stem: str) -> bool:
        video = self.video(stem)
        if video is None:
            return False
        for name in (f"{stem}.meta", video["file"]):
            (self.folder / name).unlink(missing_ok=True)
        return True

    def clean(self) -> None:
        """Delete the files past their time, at most once a minute; only files this folder's names fit."""
        now = time.monotonic()
        with self.lock:
            if not self.ttl or self.cleaned and now - self.cleaned < CLEAN_EVERY_S:
                return
            self.cleaned = now
        for path in self.folder.glob("*"):
            ours = NAME.fullmatch(path.name) or path.suffix == ".meta" and STEM.fullmatch(path.stem)
            if ours and not self._fresh(path):
                try:
                    path.unlink()
                except OSError:                     # being served on Windows: the next round takes it
                    pass
