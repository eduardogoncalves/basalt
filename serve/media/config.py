"""The config file's "media" section: the image and video models that `sd-server` runs.

    "media": {
      "sd-server": "bin/sd-server.exe",            default: sd-server beside the engine binary
      "ffmpeg": "bin/ffmpeg.exe",                  default: ffmpeg beside the engine binary, else on the PATH; writes the MP4s
      "dir": "media", "base-url": "", "ttl": 0,    where files go, the links' base, seconds a file is kept (0: for good)
      "response-format": "b64_json", "async": false,       what an image request that does not say gets
      "batch": 1800,                               seconds one model's queued jobs go on while another model here waits
      "models": [{"alias": "h3-video", "model": "h3.gguf", "vae": "vae.safetensors", "llm": "qwen.gguf", "offload-to-cpu": true}]
    }

A model entry's own keys are `alias`, `model`, `makes`, `gpu`, `idle-unload`, `lora` and `sd-args`. Every other key is a flag of
sd-server, spelled as sd-server spells it: true is a bare flag, false leaves it out, anything else is the flag's value. This server
keeps no list of them, so a new sd-server's flags work; sd-server names the ones it does not know when it starts.
"""
from __future__ import annotations

import math
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from serve.media.fields import loras

SECTION_KEYS = ("sd-server", "ffmpeg", "dir", "base-url", "ttl", "response-format", "async", "batch", "models")
BATCH_S = 1800.0
FORMATS = ("b64_json", "url")                             # how an image request gets its images
# sd-server's own spelling of the flags it writes with an underscore
UNDERSCORED = {"clip-l": "clip_l", "clip-g": "clip_g", "clip-vision": "clip_vision", "llm-vision": "llm_vision"}
# with one of these beside it, `model` is the diffusion model alone and not a whole checkpoint
COMPANIONS = frozenset({"vae", "taesd", "tae", "clip_l", "clip_g", "clip_vision", "t5xxl", "llm", "llm_vision"})
# the flags that name a file or a folder: relative to the config file, and checked when the server starts
PATH_FLAGS = COMPANIONS | {
    "model", "diffusion-model", "high-noise-diffusion-model", "uncond-diffusion-model", "audio-vae", "audio-encoder",
    "embeddings-connectors", "tokenizer", "control-net", "upscale-model", "ip-adapter", "motion-module", "photo-maker",
    "pulid-weights", "ad-model", "lora-model-dir", "embd-dir", "hires-upscalers-dir"}
KINDS = ("image", "video")                               # what a model can make
LISTEN_FLAGS = ("-l", "--listen-ip", "--listen-port")       # the address is this server's to choose


@dataclass
class MediaModel:
    name: str
    args: list[str]                                         # sd-server's command line, without its address
    gpu: int = 0
    idle_unload: float = 0
    files: list[tuple[str, str]] = field(default_factory=list)      # (flag, path) of every file and folder it names
    lora: list[dict] = field(default_factory=list)          # of the requests that do not say
    makes: str | None = None                                # one of KINDS; None: known once sd-server has loaded it


@dataclass
class MediaConfig:
    models: list[MediaModel]
    exe: str | None = None
    ffmpeg: str | None = None                               # None: looked for (serve/media/mp4.py)
    folder: str = "media"
    base_url: str = ""
    ttl: float = 0
    response_format: str = FORMATS[0]                       # of the image requests that do not say
    later: bool = False                                     # "async": likewise
    batch: float = BATCH_S                                  # seconds one model's queued jobs go on while another waits


def split_args(text: str) -> list[str]:
    """`sd-args` as words: single and double quotes group, and a backslash is itself (Windows paths)."""
    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split, lexer.commenters, lexer.escape = True, "", ""
    try:
        return list(lexer)
    except ValueError:
        raise ValueError("a quote is not closed") from None


def _seconds(where: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{where}: a number of seconds, 0 or more")
    return value


def _text(where: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a string")
    return value


def _flag_words(where: str, name: str, value) -> list[str]:
    if isinstance(value, bool):
        return [f"--{name}"] if value else []
    if not isinstance(value, (str, int, float)):
        raise ValueError(f"{where}: a string, a number, or true/false for a switch")
    return [f"--{name}", str(value)]


def _model(where: str, entry, here: Path) -> MediaModel:
    if not isinstance(entry, dict):
        raise ValueError(f"{where}: expected an object")
    flags: dict[str, object] = {}
    files: list[tuple[str, str]] = []
    alias, makes, gpu, idle, extra, lora = None, None, 0, 0.0, [], []
    for key, value in entry.items():
        name = str(key).strip().removeprefix("--")
        name = UNDERSCORED.get(name, name)
        at = f"{where}.{key}"
        if name == "alias":
            alias = _text(at, value)
        elif name == "makes":
            if value not in KINDS:
                raise ValueError(f'{at}: "image" or "video"')
            makes = value
        elif name == "gpu":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{at}: one card's number")
            gpu = value
        elif name == "idle-unload":
            idle = _seconds(at, value)
        elif name == "lora":
            try:
                lora = loras(value)
            except ValueError as e:
                raise ValueError(f"{where}.{e}") from None
        elif name == "sd-args":
            if not isinstance(value, str):
                raise ValueError(f"{at}: expected a string")
            try:
                extra = split_args(value)
            except ValueError as e:
                raise ValueError(f"{at}: {e}") from None
        else:
            if name in PATH_FLAGS:
                value = str(here / os.path.expanduser(_text(at, value)))
                files.append((name, value))
            flags[name] = value
        if f"--{name}" in LISTEN_FLAGS or name == "sd-args" and any(w.split("=")[0] in LISTEN_FLAGS for w in extra):
            raise ValueError(f"{at}: this server chooses sd-server's address")
    if "model" not in flags and "diffusion-model" not in flags:
        raise ValueError(f'{where}: "model" names the model file')
    if lora and "lora-model-dir" not in flags:
        raise ValueError(f'{where}.lora: "lora-model-dir" names the folder of these files')
    args: list[str] = []
    for name, value in flags.items():
        if name == "model" and "diffusion-model" not in flags and COMPANIONS & flags.keys():
            name = "diffusion-model"
        args += _flag_words(f"{where}.{name}", name, value)
    main = str(flags.get("model") or flags["diffusion-model"])
    return MediaModel(alias or Path(main).name, args + extra, gpu, idle, files, lora, makes)


def media_config(section, here: Path) -> MediaConfig | None:
    """The "media" section as settings, paths relative to `here`; None without one. ValueError names the wrong setting."""
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ValueError('"media" must be an object')
    for key in section:
        if key not in SECTION_KEYS:
            raise ValueError(f"media.{key}: not a media setting (sd-server's flags go in a model entry)")
    entries = section.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError('media.models: a list of at least one {"alias": NAME, "model": FILE, ...}')
    models = [_model(f"media.models[{i}]", entry, here) for i, entry in enumerate(entries)]
    seen: set[str] = set()
    for i, model in enumerate(models):
        if model.name in seen:
            raise ValueError(f"media.models[{i}]: {model.name!r} names two models: give each its own alias")
        seen.add(model.name)
    out = MediaConfig(models, folder=str(here / os.path.expanduser(_text("media.dir", section.get("dir", "media")))),
                      ttl=_seconds("media.ttl", section.get("ttl", 0)),
                      batch=_seconds("media.batch", section.get("batch", BATCH_S)))
    if section.get("sd-server") is not None:
        out.exe = str(here / os.path.expanduser(_text("media.sd-server", section["sd-server"])))
    if section.get("ffmpeg") is not None:
        out.ffmpeg = str(here / os.path.expanduser(_text("media.ffmpeg", section["ffmpeg"])))
    base = section.get("base-url", "")
    if not isinstance(base, str) or base and not base.startswith(("http://", "https://")):
        raise ValueError("media.base-url: an address that starts with http:// or https://")
    out.base_url = base.rstrip("/")
    out.response_format, out.later = section.get("response-format", FORMATS[0]), section.get("async", False)
    if out.response_format not in FORMATS:
        raise ValueError('media.response-format: "b64_json" or "url"')
    if not isinstance(out.later, bool):
        raise ValueError("media.async: true or false")
    return out


def default_exe(engine_bin: str | None) -> str | None:
    """sd-server beside the engine binary, where a release archive puts it."""
    if not engine_bin:
        return None
    return str(Path(engine_bin).with_name("sd-server.exe" if os.name == "nt" else "sd-server"))


def missing_files(config: MediaConfig) -> list[str]:
    """One line for each file the section names that is not there."""
    out = []
    if not config.exe or not os.path.isfile(config.exe):
        out.append(f'media: sd-server was not found at {config.exe} (the "sd-server" key of "media")')
    if config.ffmpeg and not os.path.isfile(config.ffmpeg):
        out.append(f'media: ffmpeg was not found at {config.ffmpeg} (the "ffmpeg" key of "media")')
    for model in config.models:
        out += [f"media model '{model.name}': no such file or folder: {path} (the \"{flag}\" key)"
                for flag, path in model.files if not os.path.exists(path)]
        folder = dict(model.files).get("lora-model-dir")
        if model.lora and os.path.isdir(folder):
            there = [p for p in Path(folder).rglob("*") if p.is_file()]
            out += [f"media model '{model.name}': no LoRA {x['path']} in {folder} (the \"lora\" key)" for x in model.lora
                    if not any(x["path"].replace("\\", "/") in (p.relative_to(folder).as_posix(), p.name, p.stem) for p in there)]
    return out
