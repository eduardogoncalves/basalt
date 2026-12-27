"""The router of a server that also has image and video models."""
from __future__ import annotations

from serve.engine.errors import GpuBusy, ServerPaused
from serve.media.config import BATCH_S, FORMATS
from serve.media.jobs import MediaService
from serve.media.store import MediaStore
from serve.router import GRANTED, Router, Turn
from serve.service_core import REQUESTS_SHOWN


class MediaRouter(Router):
    """Router with image and video models beside the chat models. They take turns and make room like any model, and are
    kept out of what is about chat: `services`, the model the status routes and the speeds are about, the model cache."""

    def __init__(self, services: list, *args, media: list[MediaService], store: MediaStore,
                 response_format: str = FORMATS[0], later: bool = False, batch: float = BATCH_S, **kwargs):
        self.media, self.store = tuple(media), store
        self.response_format, self.later = response_format, later     # of the image requests that do not say
        self.batch = batch                              # how long a waiting image or video model lets another's jobs go on
        super().__init__(services, *args, **kwargs)
        for svc in self.media:
            svc.router = self

    @property
    def multi(self) -> bool:
        return True

    @property
    def one_name(self) -> bool:
        return not super().multi

    def media_for(self, name) -> MediaService | None:
        """The image or video model of that name; the only one there is, for a request that names none."""
        if name is None and len(self.media) == 1:
            return self.media[0]
        return next((m for m in self.media if m.model == name), None)

    def check_open(self) -> None:
        """Refuse a generation at once while its turn could not come."""
        with self.cv:
            if self.paused:
                raise ServerPaused("the server is paused; POST /wake to serve requests again")
            if self.slept or self._sleep_control:
                raise GpuBusy("GPU control is held; POST /wake before using the model")

    def keeps(self, turn: Turn) -> bool:
        """Whether a model whose generation ended may start its next one in the same turn. The queued jobs of one model run
        together, as each change of model reads tens of GiB again; a chat ends that at once, and goes before the other
        image and video models, and one of those ends it after `batch` seconds in the queue."""
        with self.cv:
            if turn.state != GRANTED or self.stopping or self.paused or self.slept or self._sleep_control:
                return False
            chats = [t for t in self.queue if t.svc not in self.media]
            if chats:
                rest = [t for t in self.queue if t.svc in self.media]
                self.queue.clear()
                self.queue.extend(chats + rest)
                return False
            return all(self.clock() - t.at < self.batch for t in self.queue if t.svc is not turn.svc)

    def shown(self):
        with self.cv:
            target = self.swap["svc"] if self.swap else self.external_sleep or self.current
            if target in self.media:
                target = next((s for s in reversed(self.active) if s not in self.media), None)
        return target or self.front

    @property
    def monitored(self) -> list:
        return [*super().monitored, *self.media]

    def models(self) -> list[dict]:
        return super().models() + [self._row(m) for m in self.media]

    def _row(self, svc) -> dict:
        row = super()._row(svc)
        if svc in self.media:
            row["running"], row["queued"] = int(svc.running is not None), len(svc.waiting())
        return row

    def metrics(self, svc, *args, combined: bool = False, **kwargs) -> dict:
        """The console's state has the image and video jobs in its queue and, beside the chat models' as with several
        models loaded, in its requests. The speeds, the slots and the experts stay the shown chat model's; `media` is the
        generation that runs, which the page draws in the experts' place."""
        out = super().metrics(svc, *args, combined=combined, **kwargs)
        if not combined:
            return out
        live = out["live"] = dict(out["live"])
        jobs, names = [row for m in self.media for row in m.waiting()], {m.model for m in self.media}
        chats = [q for q in live["queue"] if q.get("model") not in names]      # a media model's turn: one of its jobs
        live["queued"] += len(jobs) - (len(live["queue"]) - len(chats))
        live["queue"] = sorted(chats + jobs, key=lambda q: q.get("waited_s") or 0, reverse=True)
        live["media"] = next(filter(None, (m.generation() for m in self.media)), None)
        with self.cv:
            loaded = list(self.active)
        if any(m in loaded or m.running or m.history for m in self.media):
            live["models"] = [{"model": s.model, **self._run_state(s)} for s in loaded]
            listed = dict.fromkeys([*(s for s in loaded if s not in self.media), svc, *self.media])
            out["loaded_requests"] = sorted((dict(r, model=s.model) for s in listed for r in self._requests_of(s)),
                                            key=lambda r: r["time"], reverse=True)[:REQUESTS_SHOWN]
        return out

    def _park(self, svc) -> None:
        if svc in self.media:
            svc.swap_out()
        else:
            super()._park(svc)

    def stop(self) -> None:
        for svc in self.media:                          # first: a load or a generation under way ends with its process
            svc.stop()
        super().stop()
