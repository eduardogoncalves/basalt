"""MP4 files, which sd-server does not write: FFmpeg makes them, H.264 and AAC, from the video sd-server hands over."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from serve.engine import lifeline

CHECK_TIMEOUT_S = 30.0
CONVERT_TIMEOUT_S = 1800.0
ENCODER = "libx264"
# H.264's 4:2:0 needs even sides. The colours are converted and marked as BT.709, which players assume of a file without a mark
PICTURE = ("scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
           "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709")
CODECS = ("-c:v", ENCODER, "-preset", "medium", "-crf", "18", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart")
RAW_MAX_BYTES = 1 << 30                 # the uncompressed video of a longer or larger one takes too much RAM


class ConvertError(Exception):
    pass


def source_format(offered: list[str], width: int, height: int, frames: int) -> str | None:
    """What to ask of sd-server to make an MP4 of: uncompressed while it is small enough, so the video is compressed once."""
    raw = 0 < width * height * frames * 3 <= RAW_MAX_BYTES
    return next((f for f in (("avi_raw",) if raw else ()) + ("webm", "avi") if f in offered), None)


class Mp4:
    def __init__(self, asked: str | None = None, folder: str | None = None):
        """`asked` is the config's program; without one, FFmpeg in `folder` (basalt's own) and then on the PATH."""
        self.asked, self.folder = asked, folder
        self.checked: str | None = None                 # the program that was seen to work

    def exe(self) -> str | None:
        if self.asked:
            return self.asked
        beside = Path(self.folder or ".", "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        return str(beside) if self.folder and beside.is_file() else shutil.which("ffmpeg")

    def problem(self) -> str | None:
        """Why no MP4 can be made, or None. Looked up again until it works: FFmpeg may be added while the server runs."""
        exe = self.exe()
        if not exe:
            return f"FFmpeg was not found{f' in {self.folder}' if self.folder else ''} or on the PATH"
        if exe != self.checked:
            try:
                code, said = self._run([exe, "-hide_banner", "-encoders"], CHECK_TIMEOUT_S)
            except ConvertError as e:
                return str(e)
            if code or ENCODER not in said:
                return f"{exe} has no {ENCODER} encoder"
            self.checked = exe
        return None

    def convert(self, data: bytes, extension: str, folder: Path) -> bytes:
        """`data`, a video file with that extension, as an MP4. `folder` holds the two files meanwhile."""
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(prefix="mp4-", dir=folder) as work:
                source, out = Path(work, f"in.{extension}"), Path(work, "out.mp4")
                source.write_bytes(data)
                code, said = self._run([self.exe() or "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source),
                                        "-map", "0:v:0", "-map", "0:a:0?", "-vf", PICTURE, *CODECS, str(out)], CONVERT_TIMEOUT_S)
                if code or not out.is_file():
                    raise ConvertError(f"FFmpeg ended with exit code {code}: {said.strip()[-500:]}")
                return out.read_bytes()
        except OSError as e:
            raise ConvertError(f"{e.strerror or e}") from None

    @staticmethod
    def _run(command: list[str], timeout: float) -> tuple[int, str]:
        try:
            proc = lifeline.popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as e:
            raise ConvertError(f"{command[0]} did not start: {e.strerror or e}") from None
        try:
            said = proc.communicate(timeout=timeout)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise ConvertError(f"FFmpeg was not done after {timeout:.0f} s") from None
        return proc.returncode, said.decode("utf-8", "replace")
