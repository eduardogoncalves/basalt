"""An image or video request (OpenAI's fields, the usual sampling fields, `extra_body`) as sd-server's native JSON."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

IMAGE_SIDE_MAX = 4096                   # sd-server's
SECONDS_MAX = 600
SIZE = re.compile(r"(\d{1,5})[xX](\d{1,5})")
LIMITS = {"sample_steps": (1, math.inf), "txt_cfg": (0, math.inf), "strength": (0, 1)}     # sd-server's own
LORA_TAG = re.compile(r"<lora:[^>]*>")

# sd-server drops a sampler or scheduler name it does not know and runs the model's default, so the names are checked here
SAMPLERS = frozenset((
    "euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm", "ddim_trailing",
    "tcd", "res_multistep", "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp", "euler_ge", "dpm++2m_sde",
    "dpm++2m_sde_bt", "lms"))
SCHEDULERS = frozenset((
    "discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep", "kl_optimal", "lcm",
    "bong_tangent", "ltx2", "logit_normal", "flux2", "flux", "beta", "llada_image"))
SAMPLER_ALIASES = {"dpm_2": "dpm2", "ddim": "ddim_trailing"}
SCHEDULER_ALIASES = {"normal": "discrete"}
# the presets of `sd-cli --sigmas NAME`: the native JSON takes numbers alone
SIGMAS = {
    "qwen-image-2.1-turbo": (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0),
    "p-h3-image": (1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0),
    "minimax-h3-image": (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0),
    "hyperflow-h3-flash-4": (1.0, 0.962575853, 0.755781889, 0.312497854, 0.0),
    "hyperflow-h3-flash-6": (1.0, 0.982655942, 0.914642572, 0.674755692, 0.385223746, 0.159055337, 0.0),
    "hyperflow-h3-flash-8": (1.0, 0.993909776, 0.9842875, 0.966063678, 0.923076928, 0.834942341, 0.696852028,
                             0.468753338, 0.0),
}


@dataclass
class Generation:
    """What one request asks of sd-server. `lora` and `seconds` wait for the loaded model's own facts: the files in its
    LoRA folder and its frame rate."""
    kind: str                                       # "image" or "video"
    prompt: str
    native: dict
    lora: list[dict] | None = None                  # None: the request does not say
    seconds: float | None = None
    size: str | None = None


def first(req: dict, *keys: str):
    """(key, value) of the first of `keys` that is given, or (None, None)."""
    return next(((k, req[k]) for k in keys if req.get(k) is not None), (None, None))


def number(key: str, value, *, whole: bool = False):
    """A number; a form's fields are strings, so one written as text counts."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            value = None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key}: a number")
    if whole:
        if value != int(value):
            raise ValueError(f"{key}: a whole number")
        return int(value)
    return value


def text(key: str, value) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{key}: a string")
    return value


def truth(key: str, value) -> bool:
    """A switch, also as a form writes it."""
    if value in (None, "", False, 0) or isinstance(value, str) and value.lower() in ("false", "0"):
        return False
    if value in (True, 1) or isinstance(value, str) and value.lower() in ("true", "1"):
        return True
    raise ValueError(f"{key}: true or false")


def parsed(key: str, value, kind: type):
    """A list or an object, also as the JSON text a form carries."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            value = None
    if not isinstance(value, kind):
        raise ValueError(f"{key}: a JSON {'array' if kind is list else 'object'}")
    return value


def known(key: str, name: str, names: frozenset) -> str:
    if name not in names:
        raise ValueError(f"{key}: unknown value {name!r}, expected one of: {', '.join(sorted(names))}")
    return name


def sampler(key: str, value) -> str:
    """sd.cpp's name of a sampler, from its own, A1111's ("DPM++ 2M", "Euler a") or ComfyUI's ("dpmpp_2m") spelling."""
    name = text(key, value).lower().strip()
    if name.endswith(" a"):
        name = name[:-2] + "_a"
    name = name.replace(" ", "").replace("dpmpp_", "dpm++").replace("dpmpp", "dpm++").replace("_ancestral", "_a")
    return known(key, SAMPLER_ALIASES.get(name, name), SAMPLERS)


def scheduler(key: str, value) -> str:
    name = text(key, value).lower().strip().replace(" ", "_")
    return known(key, SCHEDULER_ALIASES.get(name, name), SCHEDULERS)


def sigmas(key: str, value) -> list[float]:
    """An array of numbers, a comma-separated list, or a preset's name."""
    if isinstance(value, str):
        if value in SIGMAS:
            return list(SIGMAS[value])
        value = value.strip().removeprefix("[").removesuffix("]").split(",")
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"{key}: at least two numbers, or one of: {', '.join(SIGMAS)}")
    return [number(key, x) for x in value]


def sampling(req: dict) -> dict:
    """The sampling fields of a request as sd-server nests them."""
    out: dict = {}
    sample: dict = {}
    guidance: dict = {}
    for target, native, keys, whole in (
            (sample, "sample_steps", ("steps", "sample_steps"), True),
            (guidance, "txt_cfg", ("cfg_scale", "txt_cfg"), False),
            (guidance, "img_cfg", ("img_cfg_scale", "img_cfg"), False),
            (guidance, "distilled_guidance", ("guidance", "distilled_guidance"), False),
            (sample, "flow_shift", ("flow_shift",), False),
            (sample, "eta", ("eta",), False),
            (out, "seed", ("seed",), True),
            (out, "clip_skip", ("clip_skip",), True),
            (out, "strength", ("strength",), False)):
        key, value = first(req, *keys)
        if key is not None:
            target[native] = number(key, value, whole=whole)
            low, high = LIMITS.get(native, (-math.inf, math.inf))
            if not low <= target[native] <= high:
                raise ValueError(f"{key}: " + (f"{low} or more" if high == math.inf else f"from {low} to {high}"))
    for native, keys, read in (("sample_method", ("sampler_name", "sample_method", "sampling_method"), sampler),
                               ("scheduler", ("scheduler",), scheduler),
                               ("custom_sigmas", ("sigmas", "custom_sigmas"), sigmas)):
        key, value = first(req, *keys)
        if key is not None:
            sample[native] = read(key, value)
    if req.get("negative_prompt") is not None:
        out["negative_prompt"] = text("negative_prompt", req["negative_prompt"])
    if guidance:
        sample["guidance"] = guidance
    if sample:
        out["sample_params"] = sample
    return out


def dimensions(req: dict) -> tuple[int, int] | None:
    """The width and height asked for (`size`, or `width` with `height`), or None for the model's own."""
    size = req.get("size")
    if size in (None, "", "auto"):
        if req.get("width") is None and req.get("height") is None:
            return None
        if req.get("width") is None or req.get("height") is None:
            raise ValueError("width and height go together")
        w, h = number("width", req["width"], whole=True), number("height", req["height"], whole=True)
    else:
        match = SIZE.fullmatch(text("size", size))
        if not match:
            raise ValueError('size: WIDTHxHEIGHT, like "1024x1024"')
        w, h = int(match[1]), int(match[2])
    if w <= 0 or h <= 0:
        raise ValueError("size: a width and a height above 0")
    return w, h


def image(key: str, value) -> str:
    """A picture's base64, from base64, a data URL, or OpenAI's {"image_url": URL | {"url": URL}}."""
    if isinstance(value, dict):
        value = value.get("image_url", value.get("url"))
        if isinstance(value, dict):
            value = value.get("url")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key}: a base64 or data URL image")
    if re.match(r"(?!data:)[a-zA-Z][a-zA-Z0-9+.-]*:", value):
        raise ValueError(f"{key}: a base64 or data URL image; this server does not fetch addresses")
    return value.partition(",")[2] if value.startswith("data:") else value


def loras(value) -> list[dict]:
    """[{"path": FILE, "multiplier": 1.0, "is_high_noise": false}], an entry that is only a name counting as its file."""
    out = []
    for i, entry in enumerate(parsed("lora", value, list)):
        where = f"lora[{i}]"
        if isinstance(entry, str):
            entry = {"path": entry}
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: a file name or an object")
        unknown = set(entry) - {"path", "multiplier", "is_high_noise"}
        if unknown:
            raise ValueError(f"{where}.{sorted(unknown)[0]}: not a field of a LoRA (path, multiplier, is_high_noise)")
        path = entry.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError(f"{where}.path: the LoRA's file name")
        out.append({"path": path, "multiplier": number(f"{where}.multiplier", entry.get("multiplier", 1.0)),
                    "is_high_noise": truth(f"{where}.is_high_noise", entry.get("is_high_noise"))})
    return out


def merged(base: dict, over: dict) -> dict:
    """`over` laid on `base`, object by object."""
    out = dict(base)
    for key, value in over.items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def generation(kind: str, req: dict, *, edit: bool = False) -> Generation:
    """Read a request; ValueError names the field that is wrong."""
    extra = parsed("extra_body", req["extra_body"], dict) if req.get("extra_body") is not None else {}
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt: a text is required")
    if LORA_TAG.search(prompt):
        raise ValueError('prompt: <lora:...> tags are not read; send "lora": [{"path": "file.safetensors", "multiplier": 1.0}]')
    native = {"prompt": prompt, **sampling(req)}
    size = dimensions(req)
    if size:
        native["width"], native["height"] = size
    out = Generation(kind, prompt, native, size=f"{size[0]}x{size[1]}" if size else None)
    if req.get("output_format") is not None:
        native["output_format"] = text("output_format", req["output_format"]).lower().replace("jpg", "jpeg")
    if req.get("output_compression") is not None:
        native["output_compression"] = number("output_compression", req["output_compression"], whole=True)
    if kind == "image":
        if size and max(size) > IMAGE_SIDE_MAX:
            raise ValueError(f"size: at most {IMAGE_SIDE_MAX} a side")
        if req.get("n") is not None:
            native["batch_count"] = number("n", req["n"], whole=True)
            if native["batch_count"] < 1:
                raise ValueError("n: 1 or more")
        if edit:
            _, given = first(req, "images", "image")
            pictures = given if isinstance(given, list) else [given]
            if not pictures or pictures == [None]:
                raise ValueError("image: at least one picture is required")
            native["ref_images"] = [image("image", x) for x in pictures]
            if req.get("mask") is not None:
                native["mask_image"] = image("mask", req["mask"])
    else:
        if req.get("input_reference") is not None:
            native["init_image"] = image("input_reference", req["input_reference"])
        if req.get("fps") is not None:
            native["fps"] = number("fps", req["fps"], whole=True)
            if native["fps"] < 1:
                raise ValueError("fps: 1 or more")
        key, frames = first(req, "frames", "video_frames")
        if key is not None:
            native["video_frames"] = number(key, frames, whole=True)
            if native["video_frames"] < 1:
                raise ValueError(f"{key}: 1 or more")
        elif req.get("seconds") is not None:
            out.seconds = number("seconds", req["seconds"])
            if not 0 < out.seconds <= SECONDS_MAX:
                raise ValueError(f"seconds: more than 0 and at most {SECONDS_MAX}")
    if req.get("lora") is not None:
        out.lora = loras(req["lora"])
    out.native = merged(native, extra)
    return out
