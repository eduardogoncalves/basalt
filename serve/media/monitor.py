"""The image and video requests on the console's Requests page: serve/monitor.py's records, of jobs instead of streams."""
from __future__ import annotations

from serve.monitor import Monitor

PROMPTS = ("prompt", "negative_prompt")
LONG = 2048                             # characters of a field other than a prompt: past this it is a picture


def shortened(value, name: str = ""):
    """A request without its pictures, which would fill the record: each is its size instead."""
    if isinstance(value, dict):
        return {k: shortened(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [shortened(v, name) for v in value]
    if isinstance(value, bytes):
        return f"[{len(value) / 1024:.0f} KB]"
    if isinstance(value, str) and name not in PROMPTS and len(value) > LONG:
        return f"[{len(value) * 3 / 4 / 1024:.0f} KB]"
    return value


class MediaMonitor(Monitor):
    """A job ends on another thread than its request's, so a record is handed over instead of kept per thread."""

    def open(self, path: str, req: dict, form: str) -> dict:
        record = self.begin(path, shortened(req))
        record["response_format"] = form
        self.trace.record = None
        return record

    def note(self, record: dict, progress: int) -> None:
        """The generation runs, `progress` percent done."""
        with self.lock:
            record["state"] = "generating"
            self._bufs(record)["output"].reset(f"{progress}%")

    def close(self, record: dict, code: int, reply: dict, text: str = "") -> None:
        """The job ended: the status and the reply its client gets, and `text`, where the results are."""
        with self.lock:
            self._bufs(record)["output"].reset(text)
        self.trace.record = record
        self.json(code, shortened(reply))
        self.finish()
