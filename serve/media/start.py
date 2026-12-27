"""What the server's start (serve/server.py) does for a config's `media` block."""
from __future__ import annotations

from pathlib import Path

from serve.config import load_config_file
from serve.media.config import MediaConfig, default_exe, missing_files
from serve.media.jobs import MediaService
from serve.media.mp4 import Mp4
from serve.media.router import MediaRouter
from serve.media.store import MediaStore
from serve.router import Router
from serve.util.console import tagged


def media_of(settings: list[tuple], ap, engine_bin) -> MediaConfig | None:
    """The `media` block of the config the models came from; None without one."""
    config = settings[0][0].config
    media = load_config_file(config, ap).media if config else None
    if media:
        media.exe = media.exe or default_exe(engine_bin)
    return media


def media_problems(media: MediaConfig | None, settings: list[tuple]) -> list[str]:
    """What keeps the image and video models from ever running, one line each."""
    if not media:
        return []
    chat = {m[0].alias for m in settings if m[0].alias}
    return missing_files(media) + [f"--config: {m.name!r} names two models: give each its own alias"
                                   for m in media.models if m.name in chat]


def router_of(media: MediaConfig | None, engine_bin=None, **limits) -> Router:
    """The server's router, still without its chat models."""
    if not media:
        return Router([], **limits)
    store = MediaStore(media.folder, media.base_url, media.ttl)
    print(tagged("media", f"{', '.join(m.name for m in media.models)}  files in {media.folder}"), flush=True)
    mp4 = Mp4(media.ffmpeg, str(Path(engine_bin).parent) if engine_bin else None)
    problem = mp4.problem()
    print(tagged("media", f"mp4 off, {problem}" if problem else f"mp4 on, {mp4.exe()}"), flush=True)
    return MediaRouter([], media=[MediaService(m, media.exe, store, mp4) for m in media.models], store=store,
                       response_format=media.response_format, later=media.later, batch=media.batch, **limits)
