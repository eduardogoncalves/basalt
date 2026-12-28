"""The HTTP side of the image and video models: OpenAI's /v1/images and /v1/videos, and /v1/media for the files."""
from __future__ import annotations

import base64
import json
import re
from urllib.parse import parse_qs, urlsplit

from serve.engine.errors import ClientGone, EngineDied, ModelBusy
from serve.handler import request_path
from serve.media.config import FORMATS
from serve.media.fields import generation, truth
from serve.media.jobs import Job, JobRefused, QUEUED, RUNNING
from serve.media.multipart import parse_form
from serve.media.store import MIME

GENERATIONS, EDITS, VIDEOS = "/v1/images/generations", "/v1/images/edits", "/v1/videos"
FAMILIES = ("/v1/images", VIDEOS, "/v1/media")
LOAD_PATHS, UNLOAD_PATHS = ("/v1/load", "/models/load"), ("/v1/unload", "/models/unload")
CLIENT_POLL_S = 0.5                 # how soon a waiting request notices its client left
CHUNK = 1 << 20


def is_media_path(path: str) -> bool:
    return any(path == f or path.startswith(f + "/") for f in FAMILIES)


def error_of(refused: JobRefused) -> dict:
    kind = "invalid_request_error" if refused.status < 500 else "server_error"
    return {"error": {"type": kind, "param": None, "code": refused.code, "message": str(refused)}}


class Answered(ClientGone):
    """The request has its answer: do_POST ends it without another, as for a client that left."""


def media_handler(handler, router, serves):
    """`handler`, make_handler's class over `router`, with the routes of the router's image and video models.
    `serves(path)` is whether this listener answers a path."""
    class MediaHandler(handler):
        def do_GET(self):
            path = request_path(self.path)
            if not (is_media_path(path) and serves(path)):
                return super().do_GET()
            if self._authorized():
                self._media_get(path)

        def do_DELETE(self):
            """Images and videos are what this server keeps and can delete; no other route takes a DELETE."""
            path = request_path(self.path)
            if not (is_media_path(path) and serves(path)):
                return self.send_error(501, f"Unsupported method ({self.command!r})")
            if self._authorized() and not self._foreign_page():
                self._media_delete(path)

        def _is_json_content_type(self) -> bool:
            return self.command == "DELETE" or super()._is_json_content_type()      # a DELETE has no body to be JSON

        def _routed(self, path: str, body: bytes) -> bytes:
            """Answer a POST that is for an image or video model; any other goes on to the chat models' routes."""
            if is_media_path(path):
                self._media_post(path, body)
                raise Answered
            req = json.loads(body or b"{}")
            if isinstance(req, dict) and self._media_model(path, req):
                raise Answered
            return body

        def _link(self, name: str) -> str:
            """The address of a stored file, as this client reaches the server."""
            base = router.store.base_url
            if not base:
                def forwarded(header, form):
                    value = (self.headers.get(header) or "").split(",")[0].strip()
                    return value if re.fullmatch(form, value) else ""
                host = forwarded("X-Forwarded-Host", r"[\w.:\[\]-]+") or forwarded("Host", r"[\w.:\[\]-]+")
                base = f"{forwarded('X-Forwarded-Proto', 'https?') or 'http'}://{host}" if host else ""
            return f"{base}/v1/media/{name}"

        def _image_data(self, job: Job) -> list[dict]:
            return [{"url": self._link(x["file"])} if "file" in x else x for x in job.images]

        def _image_job(self, job: Job, data: bool = True) -> dict:
            out = {"id": job.id, "object": "image.generation", "model": job.model, "status": job.status,
                   "progress": job.progress, "created_at": job.created, "completed_at": job.finished,
                   "error": job.error_body(), **job.where()}
            return {**out, "data": self._image_data(job)} if data and job.images else out

        def _find(self, kind: str, job_id: str) -> tuple[object, Job] | None:
            for svc in router.media:
                job = svc.job(job_id)
                if job is not None and job.ask.kind == kind:
                    return svc, job
            return None

        def _not_found(self, what: str) -> None:
            self._json(404, {"error": {"type": "invalid_request_error", "param": None, "code": "not_found",
                                       "message": f"no such {what}"}})

        def _unknown_url(self, path: str) -> None:
            self._json(404, {"error": {"type": "invalid_request_error", "param": None, "code": "unknown_url",
                                       "message": f"Invalid URL ({self.command} {path})"}})

        # --- POST

        def _media_post(self, path: str, body: bytes) -> None:
            """Start an image or a video. A wrong field is a ValueError, which do_POST answers with 400."""
            if path not in (GENERATIONS, EDITS, VIDEOS):
                return self._unknown_url(path)
            content_type = self.headers.get("Content-Type") or ""
            if content_type.lower().startswith("multipart/form-data"):
                req = parse_form(content_type, body)
            else:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
            name = req.get("model") or None
            svc = router.media_for(name)
            if svc is None:
                if name is not None and router.service_for(name) is not None:
                    raise ValueError(f"model: {name} is a chat model; the image and video models are "
                                     + ", ".join(m.model for m in router.media))
                return self._unknown_model(path, name)
            router.check_open()
            form = "video" if path == VIDEOS else req.get("response_format") or router.response_format
            record = svc.monitor.open(path, req, str(form))
            try:
                if form not in (*FORMATS, "video"):
                    raise ValueError('response_format: "b64_json" or "url"')
                later = path == VIDEOS or truth("async", router.later if req.get("async") is None else req["async"])
                ask = generation("video", req) if path == VIDEOS else generation("image", req, edit=path == EDITS)
                job = Job(svc.model, ask, links=form == "url", path=path, base=self._link(""))
                job.record = record
                svc.submit(job)
            except (ValueError, EngineDied) as e:
                svc.monitor.close(record, 400 if isinstance(e, ValueError) else 503, {"error": {"message": str(e)}})
                raise
            if path == VIDEOS:
                return self._json(200, job.video())
            if later:
                return self._json(202, self._image_job(job))
            gone = self._client_cancel()
            while not job.done.wait(CLIENT_POLL_S):
                if gone.is_set():
                    svc.forget(job)
                    raise ClientGone
            svc.forget(job)
            if job.error:
                return self._json(job.error.status, error_of(job.error))
            self._json(200, job.reply())

        def _media_model(self, path: str, req: dict) -> bool:
            """Answer a load or an unload that names an image or video model; False for a request about another. Any
            other route of the chat models refuses it."""
            svc = router.media_for(req["model"]) if req.get("model") is not None else None
            if svc is None:
                return False
            if path in UNLOAD_PATHS:
                result = router.unload(svc)
                if result == "busy":
                    raise ModelBusy("a generation is running or queued")
            elif path in LOAD_PATHS:
                turn, gone = router.join(svc), self._client_cancel()
                try:
                    while not router.wait(turn, CLIENT_POLL_S):
                        if gone.is_set():
                            raise ClientGone
                    if not svc.loaded():
                        svc.load()
                finally:
                    router.leave(turn)
                result = "loaded"
            else:
                raise ValueError(f"model: {svc.model} makes {' and '.join(f'{k}s' for k in svc.modes())}: use "
                                 f"{GENERATIONS}, {EDITS} or {VIDEOS}, and /v1/unload to free the card")
            self._json(200, {"status": result, "model": svc.model})
            return True

        # --- GET

        def _media_get(self, path: str) -> None:
            query = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
            if path in (GENERATIONS, EDITS):
                return self._json(405, {"error": {"type": "invalid_request_error",
                                                  "message": f"{path} answers a POST, not a GET"}}, {"Allow": "POST"})
            family, _, rest = path.removeprefix("/v1/").partition("/")
            if family == "media":
                file = router.store.path(rest)
                return self._send_file(file) if file else self._not_found("file")
            if not rest:
                return self._media_list("image" if family == "images" else "video", query)
            job_id, _, tail = rest.partition("/")
            if tail not in ("", "preview", "content") or tail == "content" and family == "images":
                return self._unknown_url(path)
            if tail == "preview":
                return self._preview(self._find("image" if family == "images" else "video", job_id))
            if family == "images":
                found = self._find("image", job_id)
                return self._json(200, self._image_job(found[1])) if found else self._not_found("image generation")
            found, stored = self._find("video", job_id), router.store.video(job_id.removeprefix("video_"))
            if not found and not stored:
                return self._not_found("video")
            if not tail:
                return self._json(200, found[1].video() if found else stored)
            if stored:
                file = router.store.path(stored["file"])
                return self._send_file(file) if file else self._not_found("video")
            job = found[1]
            if job.status in (QUEUED, RUNNING):
                message = f"the video is not ready: {job.status}, {job.progress}%"
            else:
                message = str(job.error) if job.error else "the video's file is gone"
            self._json(409, {"error": {"type": "invalid_request_error", "param": None, "code": "video_not_ready",
                                       "message": message}})

        def _preview(self, found) -> None:
            """The picture sd-server made of a running generation at its last step."""
            seen = found and found[1].preview
            if not seen:
                return self._not_found("preview: a generation has one from its first step to its end")
            data = base64.b64decode(seen["b64_json"])
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _media_list(self, kind: str, query: dict) -> None:
            """The jobs of every image and video model, or of `?model=`, newest first; stored videos among them."""
            name = query.get("model")
            if name is not None and router.media_for(name) is None:
                return self._unknown_model(self.path, name)
            jobs = [j for m in router.media if name in (None, m.model) for j in m.listed(kind)]
            if kind == "image":
                rows = {j.id: self._image_job(j, data=False) for j in jobs}
            else:
                rows = {v["id"]: v for v in router.store.videos() if name in (None, v.get("model"))}
                rows.update((j.id, j.video()) for j in jobs)
            data = sorted(rows.values(), key=lambda r: r.get("created_at") or 0, reverse=True)
            self._json(200, {"object": "list", "data": data, "has_more": False,
                             "first_id": data[0]["id"] if data else None, "last_id": data[-1]["id"] if data else None})

        def _send_file(self, file) -> None:
            """A file whole, or the one range asked for: a browser's player seeks with ranges."""
            with file.open("rb") as f:
                size = f.seek(0, 2)
                start, end, status = 0, size - 1, 200
                asked = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
                if asked and (asked[1] or asked[2]):
                    if asked[1]:
                        start, end = int(asked[1]), min(int(asked[2] or size), size - 1)
                    else:
                        start = max(0, size - int(asked[2]))
                    status = 206 if start <= end else 416
                self.send_response(status)
                self.send_header("Content-Type", MIME[file.suffix[1:]])
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Accept-Ranges", "bytes")
                if status != 200:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}" if status == 206 else f"bytes */{size}")
                left = 0 if status == 416 else end - start + 1
                self.send_header("Content-Length", str(left))
                self._cors()
                self.end_headers()
                f.seek(start if left else 0)
                while left > 0:
                    piece = f.read(min(CHUNK, left))
                    if not piece:
                        break
                    self.wfile.write(piece)
                    left -= len(piece)

        # --- DELETE

        def _media_delete(self, path: str) -> None:
            """Forget an image job or a video, ending one that has not finished; a stored video's file goes too."""
            family, _, job_id = path.removeprefix("/v1/").partition("/")
            if family not in ("images", "videos") or not job_id or "/" in job_id:
                return self._unknown_url(path)
            kind = "image" if family == "images" else "video"
            found = self._find(kind, job_id)
            if found:
                found[0].forget(found[1])
            stored = kind == "video" and router.store.delete_video(job_id.removeprefix("video_"))
            if not found and not stored:
                return self._not_found("video" if kind == "video" else "image generation")
            self._json(200, {"id": job_id, "object": "video.deleted" if kind == "video" else "image.generation.deleted",
                             "deleted": True})

    return MediaHandler
