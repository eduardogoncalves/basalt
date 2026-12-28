"""The image and video routes (serve/media/routes.py) in the OpenAPI document."""
from __future__ import annotations


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def _err(text: str) -> dict:
    return {"description": text, "content": {"application/json": {"schema": _ref("Error")}}}


def _object(properties: dict, required: tuple = (), text: str = "") -> dict:
    return {"type": "object", "description": text, "properties": properties, "required": list(required),
            "additionalProperties": True}


NUMBER, WHOLE, TEXT = {"type": "number"}, {"type": "integer"}, {"type": "string"}


def media_schemas() -> dict:
    lora = {"oneOf": [TEXT, _object({"path": {**TEXT, "description": "the file's path or name in the LoRA folder"},
                                     "multiplier": {**NUMBER, "default": 1.0}, "is_high_noise": {"type": "boolean"}}, ("path",))]}
    common = {
        "model": {**TEXT, "description": "an image or video model; not needed when there is only one"},
        "prompt": TEXT, "negative_prompt": TEXT,
        "size": {**TEXT, "description": 'WIDTHxHEIGHT, or "auto"'},
        "steps": WHOLE, "cfg_scale": NUMBER, "guidance": NUMBER, "flow_shift": NUMBER, "eta": NUMBER, "seed": WHOLE,
        "sampler_name": TEXT, "scheduler": TEXT, "strength": NUMBER,
        "sigmas": {"oneOf": [{"type": "array", "items": NUMBER, "minItems": 2}, TEXT],
                   "description": "numbers, or a preset's name"},
        "lora": {"type": "array", "items": lora},
        "output_format": {**TEXT, "description": "images: png, jpeg, webp; videos: mp4 (with FFmpeg), webm, webp, avi"},
        "extra_body": {"type": "object", "description": "fields of sd-server's native API, laid over the request"}}
    picture = {"description": "base64, a data URL, or an object with `image_url`; a file in a form",
               "oneOf": [TEXT, {"type": "object"}]}
    image = {**common, "n": {**WHOLE, "minimum": 1}, "output_compression": WHOLE,
             "response_format": {"type": "string", "enum": ["b64_json", "url"],
                                 "description": "left out: the config's `response-format`, else b64_json"},
             "async": {"type": "boolean", "description": "answer 202 with a job to poll at /v1/images/{id}; left out: the config's `async`, else false"}}
    state = {"id": TEXT, "model": TEXT, "status": {"type": "string", "enum": ["queued", "in_progress", "completed", "failed"]},
             "progress": WHOLE, "created_at": WHOLE, "completed_at": {"type": ["integer", "null"]},
             "error": {"type": ["object", "null"]},
             "stage": {**TEXT, "description": "while it runs: preparing, conditioning, sampling, vae_decode, converting, ..."},
             "step": {**WHOLE, "description": "while sampling: the steps done"}, "steps": WHOLE,
             "eta_s": {**WHOLE, "description": "about how many seconds are left, once that is known"},
             "preview": _object({"n": {**WHOLE, "description": "counts the pictures: a new one has another number"},
                                 "frames": {**WHOLE, "description": "a video's frames in the picture, side by side"}},
                                text="there while the generation has a picture at its /preview")}
    data = {"type": "array", "items": _object({"b64_json": TEXT, "url": TEXT})}
    return {
        "ImageRequest": _object(image, ("prompt",), "Sampling fields left out are the model's own defaults."),
        "ImageEditRequest": _object({**image, "image": {"oneOf": [*picture["oneOf"], {"type": "array", "items": picture}]},
                                     "mask": picture}, ("prompt", "image")),
        "ImageResponse": _object({"created": WHOLE, "output_format": TEXT, "data": data}, ("created", "data")),
        "ImageJob": _object({**state, "data": data}, ("id", "status")),
        "VideoRequest": _object({**common, "seconds": {"oneOf": [NUMBER, TEXT], "description": "above 0, at most 600"},
                                 "fps": WHOLE, "frames": {**WHOLE, "description": "instead of seconds"},
                                 "input_reference": {**picture, "description": "the first frame"}}, ("prompt",)),
        "Video": _object({**state, "size": {"type": ["string", "null"]}, "seconds": {"type": ["string", "null"]},
                          "prompt": TEXT, "file": {**TEXT, "description": "the finished file's name under /v1/media/"}},
                         ("id", "status")),
    }


def media_paths() -> dict:
    """The routes of a server whose config has a `media` block."""
    def op(name: str, text: str, answer: str | None = None, request: str | None = None, form: bool = False,
           params: tuple = (), other: dict | None = None) -> dict:
        out = {"tags": ["Images and videos"], "operationId": name, "summary": text,
               "responses": {"200": {"description": "the answer"}, "401": _err("no or a wrong API key"), **(other or {})}}
        if answer:
            out["responses"]["200"]["content"] = {"application/json": {"schema": _ref(answer)}}
        if request:
            kinds = ("application/json", "multipart/form-data") if form else ("application/json",)
            out["requestBody"] = {"required": True, "content": {k: {"schema": _ref(request)} for k in kinds}}
            out["responses"].update({"400": _err("a field sd-server cannot use"), "404": _err("no such model"),
                                     "503": _err("the server is paused, stopping or out of memory")})
        if params:
            out["parameters"] = list(params)
        return out

    def named(name: str) -> dict:
        return {"name": name, "in": "path", "required": True, "schema": TEXT}

    one = {"name": "model", "in": "query", "required": False, "schema": TEXT}
    missing = {"404": _err("no such id, or one whose time is over")}
    file = {"200": {"description": "the file; one `Range` is answered with 206",
                    "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}}
    picture = {"200": {"description": "a small PNG of the last step; a video's frames are side by side in it",
                       "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}}}, **missing}
    job = {"202": {"description": "the job, under `async`", "content": {"application/json": {"schema": _ref("ImageJob")}}}}
    return {
        "/v1/images/generations": {"post": op("createImage", "images from a text", "ImageResponse", "ImageRequest", other=job)},
        "/v1/images/edits": {"post": op("editImage", "images from a text and pictures", "ImageResponse",
                                        "ImageEditRequest", form=True, other=job)},
        "/v1/images": {"get": op("listImages", "the image jobs still remembered, newest first", params=(one,))},
        "/v1/images/{id}": {"get": op("getImage", "one image job", "ImageJob", params=(named("id"),), other=missing),
                            "delete": op("deleteImage", "forget a job, or cancel it", params=(named("id"),), other=missing)},
        "/v1/images/{id}/preview": {"get": op("getImagePreview", "how a running image looks by now", params=(named("id"),),
                                              other=picture)},
        "/v1/videos": {"get": op("listVideos", "the videos, running and stored, newest first", params=(one,)),
                       "post": op("createVideo", "start a video from a text, or a text and a first frame", "Video",
                                  "VideoRequest", form=True)},
        "/v1/videos/{id}": {"get": op("getVideo", "a video's state", "Video", params=(named("id"),), other=missing),
                            "delete": op("deleteVideo", "delete a video, or cancel it", params=(named("id"),), other=missing)},
        "/v1/videos/{id}/preview": {"get": op("getVideoPreview", "how a running video looks by now", params=(named("id"),),
                                              other=picture)},
        "/v1/videos/{id}/content": {"get": op("getVideoContent", "the finished file", params=(named("id"),), other={
            **file, **missing, "409": _err("not finished, or failed")})},
        "/v1/media/{name}": {"get": op("getMedia", "a stored image or video by its file name", params=(named("name"),),
                                       other={**file, **missing})},
    }
