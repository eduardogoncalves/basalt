"""The router of a server that also has image and video models."""
from __future__ import annotations

from serve.engine.errors import GpuBusy, ServerPaused
from serve.media.jobs import MediaService
from serve.media.store import MediaStore
from serve.router import Router


class MediaRouter(Router):
    """Router with image and video models beside the chat models. They take turns and make room like any model, and are
    kept out of what is about chat: `services`, the model the status routes and the console show, the model cache."""

    def __init__(self, services: list, *args, media: list[MediaService], store: MediaStore, **kwargs):
        self.media, self.store = tuple(media), store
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

    def shown(self):
        with self.cv:
            target = self.swap["svc"] if self.swap else self.external_sleep or self.current
            if target in self.media:
                target = next((s for s in reversed(self.active) if s not in self.media), None)
        return target or self.front

    def models(self) -> list[dict]:
        return super().models() + [self._row(m) for m in self.media]

    def metrics(self, svc, *args, **kwargs) -> dict:
        """The console's models are the ones its chat, its load buttons and its figures are about."""
        out = {**super().metrics(svc, *args, **kwargs), "models": super().models()}
        if out["live"].get("models"):
            names = {m.model for m in self.media}
            out["live"] = {**out["live"], "models": [m for m in out["live"]["models"] if m["model"] not in names]}
        return out

    def starting_frame(self) -> dict:
        return {**super().starting_frame(), "models": super().models()}

    def _park(self, svc) -> None:
        if svc in self.media:
            svc.swap_out()
        else:
            super()._park(svc)

    def stop(self) -> None:
        for svc in self.media:                          # first: a load or a generation under way ends with its process
            svc.stop()
        super().stop()
