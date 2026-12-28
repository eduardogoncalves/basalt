"""An image or video model as the router sees it, and its generations: one after the other, holding a turn on the card.

A generation is a job of sd-server's native API, so an image and a video take the same path: submit, follow, collect. The
turn is the router's own, so a chat request that waits gets the card between two generations, as between two chats. While
nothing else needs the card, the queued generations go on in one turn (MediaRouter.keeps)."""
from __future__ import annotations

import base64
import collections
import secrets
import threading
import time

from serve.engine.errors import EngineDied, EngineStuck, GpuBusy, QueueFull, ServerPaused
from serve.media.config import MediaModel
from serve.media.eta import Eta, Pace, clock_time
from serve.media.fields import Generation
from serve.media.monitor import MediaMonitor
from serve.media.mp4 import ConvertError, Mp4, source_format
from serve.media.process import CAPABILITIES, SdServer
from serve.media.store import MediaStore
from serve.router import Turn
from serve.service_core import REQUESTS_SHOWN

POLL_S = 1.0                            # how often a running generation is looked at
CANCEL_WAIT_S = 3.0                     # what sd-server gets to end a cancelled one before its process is ended
FINISHED_KEPT_S = 600.0                 # how long a finished job is remembered; a stored video does not need it
QUEUED, RUNNING, COMPLETED, FAILED = "queued", "in_progress", "completed", "failed"
MODES = {"image": "img_gen", "video": "vid_gen"}
# what sd-server writes, until its first load says which of them it was built with
FORMATS = {"image": ("png", "jpeg", "webp"), "video": ("webm", "webp", "avi", "avi_raw")}
VIDEO_FORMATS = ("mp4", "webm")         # what browsers play, taken before whatever else there is
SAMPLING = "sampling"                   # the stage that counts its steps
AFTER_SAMPLING = ("vae_decode", "audio_decode", "encoding")
PREVIEW = "proj"                        # sd-server's cheapest picture of a step: small, and no model decodes it
SAMPLING_SPAN = (5, 90)                 # the share of a job's progress its sampling steps cover


class JobRefused(Exception):
    """A generation that ends without a result: the HTTP status, the error's code and its message."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


class Job:
    """One generation, from the request to its result."""

    def __init__(self, model: str, ask: Generation, links: bool = False, *, path: str = "", base: str = ""):
        self.stem = secrets.token_hex(16)               # a video's file has the same name
        self.id = f"{'img' if ask.kind == 'image' else 'video'}_{self.stem}"
        self.model, self.ask, self.links = model, ask, links
        self.path, self.base = path, base               # the request's route, and the start of its files' links
        self.record: dict | None = None                 # its entry on the Requests page
        self.started: float | None = None               # when its generation began
        self.status, self.progress = QUEUED, 0
        self.stage: str | None = None                   # sd-server's name for what it does now, or "converting"
        self.step = self.steps = None                   # the sampling's, once it began
        self.eta: Eta | None = None                     # the time it still takes, while it runs
        self.preview: dict | None = None                # sd-server's last picture of it, and which one that is
        self.previews = 0
        self.created, self.finished = int(time.time()), None
        self.error: JobRefused | None = None
        self.images: list[dict] = []                    # {"b64_json": ...}, or {"file": name} with `links`
        self.output_format: str | None = None
        self.file: str | None = None                    # a video's file in the store
        self.convert = False                            # sd-server's file is made an MP4
        self.size, self.seconds = ask.size, ask.seconds
        self.cancelled = threading.Event()
        self.done = threading.Event()

    def end(self, error: JobRefused | None = None) -> None:
        self.error, self.finished, self.stage, self.eta, self.preview = error, int(time.time()), None, None, None
        self.status = FAILED if error else COMPLETED
        if not error:
            self.progress = 100
        self.done.set()

    def where(self) -> dict:
        """What the generation is at, while it runs."""
        steps = {"step": self.step, "steps": self.steps} if self.stage == SAMPLING and self.steps else {}
        left = self.eta.left() if self.eta else None
        seen = {"preview": {"n": self.previews, "frames": self.preview.get("frames") or 1}} if self.preview else {}
        return {"stage": self.stage, **steps, **({"eta_s": left} if left else {}), **seen} if self.stage else {}

    def error_body(self) -> dict | None:
        return {"code": self.error.code, "message": str(self.error)} if self.error else None

    def reply(self) -> dict:
        """What the client is told of the job's end."""
        if self.error:
            return {"error": {"message": str(self.error), "code": self.error.code}}
        if self.ask.kind == "video":
            return self.video()
        return {"created": self.finished, "output_format": self.output_format,
                "data": [{"url": self.base + x["file"]} if "file" in x else x for x in self.images]}

    def results(self) -> str:
        """Where the results are, one line each."""
        if self.error:
            return ""
        if self.ask.kind == "video":
            return self.base + self.file
        return "\n".join(self.base + x["file"] if "file" in x else f"{self.output_format} (b64_json)" for x in self.images)

    def video(self) -> dict:
        """OpenAI's video object."""
        out = {"id": self.id, "object": "video", "model": self.model, "status": self.status, "progress": self.progress,
               "created_at": self.created, "completed_at": self.finished, "expires_at": None, "size": self.size,
               "seconds": f"{self.seconds:g}" if self.seconds else None, "prompt": self.ask.prompt,
               "error": self.error_body(), **self.where()}
        return {**out, "file": self.file} if self.file else out


class MediaService:
    """One image or video model: what Router asks of a Service, over an sd-server process."""
    vision = vision_card = None
    external_sleep = False                              # POST /sleep holds the card
    loading, load_kind = False, "weights"

    def __init__(self, spec: MediaModel, exe: str, store: MediaStore, mp4: Mp4 | None = None):
        self.model, self.store, self.mp4 = spec.name, store, mp4 or Mp4()
        self.engine = SdServer(spec.name, exe, spec.args, spec.gpu)
        self.gpu_index, self.gpu_indices = spec.gpu, [spec.gpu]
        self.idle_unload, self.makes, self.lora = spec.idle_unload, spec.makes, spec.lora
        self.router = None                              # set by the router it joins
        self.started_at, self.last_request_at = time.time(), None
        self.facts: dict | None = None                  # sd-server's capabilities, from its last load
        self.cv = threading.Condition()
        self.jobs: collections.OrderedDict[str, Job] = collections.OrderedDict()
        self.pending: collections.deque[Job] = collections.deque()
        self.worker: threading.Thread | None = None
        self.stopping = False
        # what the console and the Requests page read of each model; a generation has no tokens to report
        self.status_lock = threading.Lock()
        self.history: collections.deque[dict] = collections.deque(maxlen=REQUESTS_SHOWN)
        self.monitor = MediaMonitor(self)
        self.pace = Pace()
        self.running: Job | None = None                 # the job whose generation runs
        self.turn: Turn | None = None                   # the worker's, kept from one generation to the next

    # --- the router's side

    def served_names(self) -> list[str]:
        return [self.model]

    def loaded(self) -> bool:
        return self.engine.alive()

    def load(self) -> None:
        self.engine.start()
        status, facts = self.engine.json("GET", CAPABILITIES)
        if status != 200:
            raise EngineDied(f"sd-server gave no capabilities: {facts.get('error')}")
        self.facts = facts

    def swap_out(self) -> None:
        """Another model needs the card. The process ends whole: these weights are not worth the RAM asleep."""
        self.engine.unload()

    def unload(self, idle_for: float | None = None) -> str:
        if not self.loaded():
            return "not loaded"
        self.engine.unload()
        return "unloaded"

    def sleep(self, external: bool = False) -> str:
        """The card is asked for: an sd-server has no sleep of its own, so it ends and the next turn starts it."""
        self.engine.unload()
        self.external_sleep = external
        return "asleep"

    def wake(self) -> str:
        self.external_sleep = False
        return "awake"

    def run_state(self) -> dict:
        job = self.running
        state = "generating" if job else "loading" if self.loading else "unloaded" if not self.loaded() else "idle"
        return {"state": state, "prompt_tokens": None, "generated": None, "tok_s": None, "phase": None,
                "elapsed_s": round(time.time() - job.started, 1) if job else None, "prefill_tok_s_mean": None}

    @property
    def live_reqs(self) -> dict:
        """The jobs that have not ended, by id."""
        with self.cv:
            return {j.id: j for j in self.jobs.values() if not j.done.is_set()}

    def generation(self) -> dict | None:
        """The generation that runs, for the console's map; None without one."""
        job = self.running
        return job and {"id": job.id, "model": self.model, "kind": job.ask.kind, "progress": job.progress,
                        "cancelling": job.cancelled.is_set(), **job.where()}

    def waiting(self) -> list[dict]:
        """The console's queue rows of the jobs whose generation has not begun."""
        now = time.time()
        return [{"api": f"{j.ask.kind}s".capitalize(), "model": self.model, "prompt_tokens": None,
                 "waited_s": round(max(0.0, now - j.created), 1)} for j in self.live_reqs.values() if j.status == QUEUED]

    def telemetry_extra(self) -> dict:
        return {"tok_s": None, "slot_tok_s": []}

    def vram(self, reserve_mib) -> dict:
        raise ValueError("an image or video model has no VRAM reserve: sd-server's own flags size it")

    def clear_cache(self) -> dict:
        return {}

    def modes(self) -> list[str]:
        """What the model makes: sd-server's word once it has loaded, before that the config's, else both."""
        supported = (self.facts or {}).get("supported_modes")
        if supported is None:
            return [self.makes] if self.makes else list(MODES)
        return [kind for kind, mode in MODES.items() if mode in supported]

    def model_entry(self) -> dict:
        """This model's row in /v1/models."""
        return {"id": self.model, "object": "model", "created": int(self.started_at), "owned_by": "basalt",
                "source": "preset",
                "status": {"value": "loading" if self.loading else "loaded" if self.loaded() else "unloaded"},
                "asleep": False,
                "architecture": {"input_modalities": ["text", "image"], "output_modalities": self.modes()}}

    # --- the requests' side

    def submit(self, job: Job) -> Job:
        if job.ask.kind not in self.modes():
            raise ValueError(f"model: {self.model} does not make {job.ask.kind}s")
        self._check_ask(job.ask)
        with self.cv:
            if self.stopping:
                raise EngineDied("the server is stopping")
            self._forget_old()
            self.jobs[job.id] = job
            self.pending.append(job)
            if self.worker is None:
                self.worker = threading.Thread(target=self._run, daemon=True, name=f"media {self.model}")
                self.worker.start()
            self.cv.notify_all()
        return job

    def _check_ask(self, ask: Generation) -> None:
        """Refuse at once what sd-server would refuse when the job's turn comes, as far as it can be known by now."""
        asked = ask.native.get("output_format")
        offered = self._formats(ask.kind)
        if asked == "mp4" and asked not in offered and ask.kind == "video" and source_format(offered, 1, 1, 1):
            problem = self.mp4.problem()
            if problem:
                raise ValueError(f"output_format: no 'mp4' here: {problem}. Without it: {', '.join(offered)}")
            asked = None
        if asked is not None and asked not in offered:
            raise ValueError(f"output_format: {asked!r} is not a format of {ask.kind}s here, expected one of: {', '.join(offered)}")
        if self.loaded():                               # else the folder is read again by the load, with files added since
            for entry in ask.lora or ():
                try:
                    self._lora_path(entry["path"], (self.facts or {}).get("loras") or [])
                except JobRefused as e:
                    raise ValueError(str(e)) from None

    def _formats(self, kind: str) -> list[str]:
        """What sd-server writes of that kind."""
        return list(((self.facts or {}).get("output_formats_by_mode") or {}).get(MODES[kind]) or FORMATS[kind])

    def job(self, job_id: str) -> Job | None:
        with self.cv:
            self._forget_old()
            return self.jobs.get(job_id)

    def listed(self, kind: str) -> list[Job]:
        with self.cv:
            self._forget_old()
            return [j for j in self.jobs.values() if j.ask.kind == kind]

    def forget(self, job: Job) -> None:
        """Drop a job, ending it when it has not ended."""
        job.cancelled.set()
        with self.cv:
            self.jobs.pop(job.id, None)
            waited = job in self.pending
            if waited:
                self.pending.remove(job)
        if waited:
            self._end(job, JobRefused(409, "cancelled", "the generation was cancelled"))

    def _end(self, job: Job, error: JobRefused | None) -> None:
        """End a job, and add it to the console's requests. Never with `cv` held: the monitor reads `live_reqs`."""
        job.end(error)
        finish = "stop" if not error else "cancelled" if error.code == "cancelled" else "error"
        with self.status_lock:
            self.history.append({"id": job.id[:12], "path": job.path, "slot": None, "time": job.created,
                                 "duration_s": round(time.time() - (job.started or job.created), 1), "finish": finish,
                                 "prompt_tokens": None, "output_tokens": None, "decode_tok_s": None})
        if job.record is not None:
            self.monitor.close(job.record, error.status if error else 200, job.reply(), job.results())

    def _forget_old(self) -> None:
        now = time.time()
        for job in [j for j in self.jobs.values() if j.finished and now - j.finished > FINISHED_KEPT_S]:
            del self.jobs[job.id]

    def stop(self) -> None:
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
        self.engine.close()

    # --- the worker

    def _run(self) -> None:
        while True:
            with self.cv:
                idle = self.idle_unload if self.idle_unload and self.loaded() else None
                self.cv.wait_for(lambda: self.pending or self.stopping or self.turn, idle)
                left = list(self.pending) if self.stopping else []
                if self.stopping:
                    self.pending.clear()
                job = self.pending.popleft() if self.pending else None
            for waited in left:
                self._end(waited, JobRefused(503, "server_error", "the server is stopping"))
            if job is None and self.turn:                # the job it was kept for was cancelled
                self.router.leave(self.turn)
                self.turn = None
                continue
            if self.stopping and job is None:
                return
            if job is None:
                if self.router.unload(self, idle_for=self.idle_unload) == "unloaded":
                    print(f"[server] unloaded {self.model}: idle {self.idle_unload:g} s", flush=True)
                continue
            self._end(job, self._work(job))
            self.last_request_at = time.time()

    def _work(self, job: Job) -> JobRefused | None:
        """Take a turn and run `job` in it; why it failed, or None."""
        turn, t = self.turn or self.router.join(self), time.time()
        try:
            while not self.router.wait(turn, POLL_S):
                self._check(job)
            self._check(job)
            job.started = time.time()
            job.status, self.running = RUNNING, job
            self._show(job)
            if not self.loaded():                       # ended by itself, or by POST /sleep, since the turn's load
                self.load()
                self._check(job)
            self._generate(job)
        except JobRefused as e:
            error = e
        except QueueFull as e:
            error = JobRefused(429, "rate_limit_exceeded", str(e))
        except (EngineDied, EngineStuck, GpuBusy, ServerPaused) as e:
            error = JobRefused(503, "server_error", str(e))
        except Exception as e:  # noqa: BLE001 - one job's failure must not end the worker
            error = JobRefused(500, "server_error", f"{type(e).__name__}: {e}")
        else:
            error = None
        finally:
            self.running = None
            self.turn = turn if self.router.keeps(turn) and self.pending else None
            if self.turn is None:
                self.router.leave(turn)
        print(f"[server] {self.model}: {job.ask.kind} {f'failed ({error})' if error else 'done'} in {time.time() - t:.1f} s",
              flush=True)
        return error

    @staticmethod
    def _check(job: Job) -> None:
        if job.cancelled.is_set():
            raise JobRefused(409, "cancelled", "the generation was cancelled")

    def _body(self, job: Job) -> dict:
        """The native request, completed with what only the loaded model says."""
        ask, facts, mode = job.ask, self.facts or {}, MODES[job.ask.kind]
        if ask.kind not in self.modes():
            raise JobRefused(400, "invalid_request", f"{self.model} does not make {ask.kind}s")
        body = {"preview": PREVIEW, **ask.native}
        asked = self.lora if ask.lora is None and "lora" not in body else ask.lora
        if asked:
            body["lora"] = [{**entry, "path": self._lora_path(entry["path"], facts.get("loras") or [])}
                            for entry in asked]
        defaults = (facts.get("defaults_by_mode") or {}).get(mode) or {}
        if ask.kind == "video":
            fps = body.get("fps") or defaults.get("fps")
            if ask.seconds and fps:
                body["video_frames"] = max(1, round(ask.seconds * fps))
            if not job.size and (defaults.get("width") or 0) > 0 and (defaults.get("height") or 0) > 0:
                job.size = f"{defaults['width']}x{defaults['height']}"
            offered = self._formats("video")
            width, height = (int(x) for x in (job.size or "0x0").split("x"))
            source = source_format(offered, width, height, int(body.get("video_frames") or defaults.get("video_frames") or 0))
            if "output_format" not in body:
                ours = ["mp4"] if source and not self.mp4.problem() else []
                body["output_format"] = next((f for f in VIDEO_FORMATS if f in offered + ours), offered[0])
            job.convert = body["output_format"] == "mp4" and "mp4" not in offered
            if job.convert:
                body["output_format"] = source
        shape = [int(body.get(k) or defaults.get(k) or 0) for k in ("width", "height", "video_frames")]
        job.eta = Eta(self.pace, (shape[0], shape[1], shape[2] or 1), int(body.get("batch_count") or 1))
        return body

    @staticmethod
    def _lora_path(asked: str, offered: list[dict]) -> str:
        """The path sd-server lists for a LoRA asked for by path, file name or name without its extension."""
        def plain(path) -> str:
            return str(path or "").replace("\\", "/")
        want = plain(asked)
        for match in (lambda p: p == want, lambda p: p.rsplit("/", 1)[-1] == want,
                      lambda p: p.rsplit("/", 1)[-1].rsplit(".", 1)[0] == want):
            found = [x["path"] for x in offered if match(plain(x.get("path")))]
            if len(found) == 1:
                return found[0]
            if found:
                raise JobRefused(400, "invalid_request", f"lora: {asked!r} is more than one file: {', '.join(found)}")
        names = ", ".join(plain(x.get("path")) for x in offered)
        raise JobRefused(400, "invalid_request", f"lora: no file {asked!r} " + (
            f"in the LoRA folder, which has: {names}" if names else
            "(the model's \"lora-model-dir\" is not set or holds no LoRA)"))

    def _generate(self, job: Job) -> None:
        status, reply = self.engine.json("POST", f"/sdcpp/v1/{MODES[job.ask.kind]}", self._body(job))
        if status >= 400:
            raise JobRefused(status if status < 500 else 502, "invalid_request" if status < 500 else "server_error",
                             str(reply.get("error")))
        sd_id, asked_to_stop = reply.get("id"), None
        path = f"/sdcpp/v1/jobs/{sd_id}"
        while True:
            status, state = self.engine.json("GET", path)
            if status >= 400:
                raise JobRefused(502, "server_error", f"sd-server lost the job: {state.get('error')}")
            if state.get("status") not in ("queued", "generating"):
                break
            if job.cancelled.is_set() and asked_to_stop is None:
                self.engine.request("POST", f"{path}/cancel")
                asked_to_stop = time.monotonic()
            elif asked_to_stop is not None and time.monotonic() - asked_to_stop >= CANCEL_WAIT_S:
                # it only stops between two steps, and one of a video's can take a minute. A new process is up in seconds
                print(f"[server] {self.model}: ending sd-server, still in the step of a cancelled {job.ask.kind}", flush=True)
                self.engine.unload()
                break
            seen = state.get("preview")
            if seen and seen.get("b64_json") and seen != job.preview:
                job.preview, job.previews = seen, job.previews + 1
            self._note_progress(job, state.get("progress") or {})
            time.sleep(POLL_S)
        self._check(job)
        if state["status"] != "completed":
            error = state.get("error") or {}
            raise JobRefused(500, str(error.get("code") or "generation_failed"),
                             str(error.get("message") or f"sd-server ended the job as {state['status']}"))
        self._collect(job, path, state.get("result") or {})
        job.eta.ended()

    def _show(self, job: Job) -> None:
        if job.record is not None:
            at = job.where()
            step = f" {at['step']}/{at['steps']}" if "step" in at else ""
            left = f", about {clock_time(at['eta_s'])} left" if "eta_s" in at else ""
            self.monitor.note(job.record, f"{job.progress}%" + (f" {at['stage']}{step}{left}" if at else ""))

    def _note_progress(self, job: Job, progress: dict) -> None:
        job.stage = str(progress.get("stage") or "") or None
        if job.stage == SAMPLING and progress.get("total"):
            low, high = SAMPLING_SPAN
            job.step, job.steps = progress.get("completed") or 0, progress["total"]
            job.progress = max(job.progress, low + int((high - low) * (progress.get("completed") or 0) / progress["total"]))
            job.eta.sampling(job.step, job.steps, progress.get("pass") or 1)
        elif job.stage in AFTER_SAMPLING and job.steps:         # its last step can end between two looks
            job.progress = max(job.progress, SAMPLING_SPAN[1])
            job.eta.after()
        self._show(job)

    def _collect(self, job: Job, path: str, result: dict) -> None:
        job.output_format = result.get("output_format")
        if job.ask.kind == "image":
            job.images = [{"b64_json": x["b64_json"]} for x in result.get("images") or []]
            if job.links:
                job.images = [{"file": self.store.save(base64.b64decode(x["b64_json"]), job.output_format or "png")}
                              for x in job.images]
            return
        if result.get("media_url"):
            status, data = self.engine.request("GET", f"{path}/media")
            if status != 200:
                raise JobRefused(502, "server_error", "sd-server did not hand over the finished video")
        else:
            data = base64.b64decode(result.get("b64_json") or "")
        fps, frames = result.get("fps"), result.get("frame_count")
        if fps and frames:
            job.seconds = round(frames / fps, 2)
        extension = str(job.output_format or "webm").removesuffix("_raw")
        if job.convert:
            job.stage = "converting"
            self._show(job)
            try:
                data, extension = self.mp4.convert(data, extension, self.store.folder), "mp4"
                job.output_format = extension
            except ConvertError as e:                   # the minutes it took are not thrown away: the file stays as it came
                print(f"[server] {self.model}: no MP4, kept as {extension}: {e}", flush=True)
            job.stage = None
        # the stored object is the finished one, as the API gives it once the job is forgotten
        whole = {**job.video(), "status": COMPLETED, "progress": 100, "completed_at": int(time.time())}
        job.file = self.store.save_video(data, extension, job.stem, whole)
        if job.cancelled.is_set():                      # deleted while its file was being written
            self.store.delete_video(job.stem)
