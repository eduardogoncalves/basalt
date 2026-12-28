# Images and videos

A `media` block adds image and video models to the server. They run in `sd-server`, the server of
[stable-diffusion.cpp](https://github.com/unslothai/stable-diffusion.cpp): Basalt starts it when a request needs it, passes
requests on, and ends it when a chat model needs the card. `sd-server` is a separate program; Basalt's engine takes no
part in a generation, so its expert cache and memory settings do not apply to these models.

- [The block](#the-block) · [MiniMax H3 on 16 GB](#minimax-h3-on-a-16-gb-card) · [LoRAs](#loras)
- [Requests](#requests) · [Images](#images) · [Videos](#videos) · [Sharing the card](#sharing-the-card)

## The block

```json
{
  "version": 2,
  "models": [{ "alias": "chat", "model": "model.basalt" }],
  "media": {
    "models": [{ "alias": "sd-turbo", "model": "sd_turbo.gguf", "steps": 1, "cfg-scale": 1 }]
  }
}
```

| `media` | |
| --- | --- |
| `models` | One entry per image or video model |
| `sd-server` | The program. Left out: `sd-server` (`sd-server.exe`) beside the `basalt` program |
| `ffmpeg` | The FFmpeg program that writes [MP4 files](#mp4). Left out: `ffmpeg` (`ffmpeg.exe`) beside the `basalt` program, else the one on the `PATH` |
| `dir` | The folder of videos, and of images asked for as links; left out: `media` |
| `base-url` | The start of the links, like `https://files.example.com`; left out: the address the request came to |
| `ttl` | Seconds a file is kept; left out or `0`: until it is deleted |
| `response-format` | `b64_json` or `url`: how an image request that does not say gets its images; left out: `b64_json` |
| `async` | `true`: an image request that does not say gets a job at once; left out: `false`, it waits for its images |
| `batch` | Seconds one model's queued jobs [go on](#sharing-the-card) while another image or video model waits; left out: `1800`; `0`: they take turns job by job |

| Model entry | |
| --- | --- |
| `alias` | The name requests use; left out: the file's name. No chat model may have the same |
| `model` | The checkpoint. With a `vae`, a text encoder or another part set, the diffusion model alone |
| `makes` | `image` or `video`: what `/v1/models` lists and which requests it takes before its first start; left out: both until then |
| `gpu` | The card, one number (`0`) |
| `idle-unload` | Seconds without a generation before `sd-server` ends; left out or `0`: when the card is needed |
| `lora` | The [LoRAs](#loras) of a request that names none, as a request writes them; needs `lora-model-dir` |
| `sd-args` | More `sd-server` flags, written as on a command line |
| any other key | The `sd-server` flag of that name: `"vae": "vae.safetensors"` is `--vae vae.safetensors`, `true` a switch, `false` leaves it out |

Paths are relative to the config file. A missing program or model file stops the start with its name; `sd-server` checks
its own flags at its start, and its last lines are in the error. A generation setting in the entry (`steps`,
`cfg-scale`, `sampling-method`) is the default of requests that do not give it.

## MiniMax H3 on a 16 GB card

H3's parts are larger than 16 GB of VRAM together, so they stay in RAM or on disk and go to the card in turn. For a 16 GB
card and 40 GB of RAM, with the pruned Q4 video model (11.4 GB) in RAM and its text encoder (18.2 GB) read from disk:

```json
{
  "version": 2,
  "models": [{ "alias": "chat", "model": "model.basalt" }],
  "media": {
    "models": [
      {
        "alias": "h3-video", "makes": "video",
        "model": "h3/minimax_h3_fl2va_pruned-Q4_K_M.gguf",
        "llm": "h3/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "vae": "h3/minimax_h3_video_vae_fp16.safetensors",
        "audio-vae": "h3/minimax_h3_audio_vae_fp32.safetensors",
        "lora-model-dir": "h3/loras",
        "diffusion-fa": true, "offload-to-cpu": true, "params-backend": "te=disk",
        "cfg-scale": 1, "width": 864, "height": 480, "fps": 24, "video-frames": 56
      },
      {
        "alias": "h3-image", "makes": "image",
        "model": "h3/minimax_h3_image_pruned_int8_convrot.safetensors",
        "llm": "h3/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "vae": "h3/minimax_h3_image_vae_fp16.safetensors",
        "diffusion-fa": true, "offload-to-cpu": true, "params-backend": "te=disk", "vae-tiling": true,
        "cfg-scale": 1, "steps": 6, "sampling-method": "euler", "sigmas": "minimax-h3-image", "width": 1024, "height": 1024
      }
    ]
  }
}
```

These settings follow from the files' sizes and `sd-server`'s documentation; they have not been measured on such a machine.
With RAM to spare, leave `params-backend` out: the text encoder then stays in RAM and each prompt starts sooner.

| File | From (huggingface.co) |
| --- | --- |
| `minimax_h3_fl2va_pruned-Q4_K_M.gguf`, `qwen3vl_32b_minimax_h3-Q4_K_M.gguf` | leejet/MiniMax-H3-GGUF |
| `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`, the turbo LoRAs | Comfy-Org/MiniMax-H3 |
| `minimax_h3_image_pruned_int8_convrot.safetensors`, `minimax_h3_image_vae_fp16.safetensors` | Comfy-Org/MiniMax-H3-Image |

The `fl2va` model starts from a text or a first frame; `ref2va` is the model for reference pictures. A width and a
height are multiples of 32, and `sd-server` rounds the number of frames up to one the model takes (17 n + 5). The weights have
their own licence, which is not Basalt's: read it before any commercial use.

## LoRAs

`lora-model-dir` is the folder of a model's LoRAs. A request names the files it wants, each with its strength:

```json
{ "model": "h3-video", "prompt": "a red fox runs through fresh snow", "steps": 4,
  "lora": [{ "path": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", "multiplier": 1.0 }] }
```

An entry's own `lora` is for the requests that name none, so a turbo LoRA can be a model of its own, with the steps and the
shifts it was made for:

```json
{ "alias": "h3-video-turbo", "makes": "video", "lora-model-dir": "h3/loras",
  "lora": [{ "path": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", "multiplier": 1.0 }],
  "steps": 4, "sampling-method": "euler", "flow-shift": 6, "audio-flow-shift": 3 }
```

The other keys are those of `h3-video`. A request's `lora` replaces the entry's, and `[]` is none. Two entries are two models:
going from one to the other loads the weights again.

`path` is the file's path in the folder, its name, or its name without the extension; an entry can also be the name alone.
A name the folder does not have gets a 400 with the names it has. `<lora:name:1>` in a prompt is refused with a 400:
`sd-server` does not read it. Use a GGUF of the video model with a LoRA: over an INT8 ConvRot file the video can come out
[black](https://github.com/leejet/stable-diffusion.cpp/issues/2597).

## Requests

`model` names an entry; it can be left out when there is only one. Fields are OpenAI's, with the usual sampling ones:

| Field | |
| --- | --- |
| `size` | `"1024x1024"`, or `width` with `height` |
| `steps`, `cfg_scale`, `guidance`, `flow_shift`, `eta`, `seed`, `clip_skip`, `strength`, `negative_prompt` | As in `sd-server` |
| `sampler_name`, `scheduler` | `sd-server`'s names, or those of A1111 and ComfyUI (`DPM++ 2M`, `dpmpp_2m`, `euler_ancestral`) |
| `sigmas` | An array of numbers, or a preset: `minimax-h3-image`, `p-h3-image`, `qwen-image-2.1-turbo`, `hyperflow-h3-flash-4`, `-6`, `-8` |
| `lora` | [LoRAs](#loras) |
| `output_format` | Images: `png`, `jpeg`, `webp`. Videos: [`mp4`](#mp4), `webm`, `webp`, `avi`, `avi_raw` |
| `extra_body` | Any other field of `sd-server`'s [native API](https://github.com/unslothai/stable-diffusion.cpp/blob/master/examples/server/api.md), laid over the request |

A field Basalt does not know is ignored. Pictures are base64, data URLs or uploaded files; the server fetches no address.
A large one may need a higher `max-payload-mib`.

### Images

```sh
curl http://127.0.0.1:8080/v1/images/generations -H "Content-Type: application/json" \
  -d '{"model": "h3-image", "prompt": "a lighthouse at dawn", "size": "1024x1024", "response_format": "url"}'
```

- `POST /v1/images/generations` answers when the images are done. `n` is how many; `response_format` is `b64_json`
  or `url`, and left out the block's `response-format`.
- `POST /v1/images/edits` also takes `image` (one or more) and `mask`, as a form or as JSON.
- A client that leaves cancels its generation. With `"async": true`, in the request or in the block, the answer is a 202 with
  a job instead: `GET /v1/images/{id}` follows it, `GET /v1/images` lists the jobs, `DELETE /v1/images/{id}` cancels or
  forgets it. A job is remembered for ten minutes after its end. Clients made for OpenAI's API wait for the images
  themselves: with `async` in the block they have to send `"async": false`.

The time left follows the pace of the steps, so it is there from the end of the first one, or from the start for a size the
model has made before. What comes after the steps is taken from the model's last generation; for its first one it counts as one
more step.

While a generation runs, the console shows it in place of the decode and prefill charts and the expert map, which have nothing
to say of it: the cells light up as it gets done, with its stage or its sampling step and the time left above them. The charts
are back when it ends, or while a text model answers.

Beside the cells is a preview: how the image or video looks after the last step, a video's frames playing in a loop. All of a
video is made at once and gets clearer with every step, so a wrong scene shows early, in time to cancel it. The preview is
small and rough, has no sound and costs almost no time. `GET /v1/videos/{id}/preview`, or `/v1/images/{id}/preview`, is its
PNG, a video's frames side by side; the job's `preview` says how many `frames` that is, and its `n` changes with every new
picture. `"extra_body": {"preview": "none"}` in a request leaves it out. An `sd-server` that does not send all the frames shows
the first one.

**Cancel**, under the cells, ends the generation, as `DELETE` on its id does. `sd-server` stops between two steps; when the
current one is not over in 3 seconds its process is ended, and the next generation starts it again. Nothing of the cancelled one
is kept.

### Videos

```sh
curl http://127.0.0.1:8080/v1/videos -H "Content-Type: application/json" \
  -d '{"model": "h3-video", "prompt": "a lighthouse at dawn, waves", "seconds": 4}'
curl http://127.0.0.1:8080/v1/videos/video_ID/content -o video.mp4
```

- `POST /v1/videos` answers at once with a job. `seconds` (at most 600), or `frames`, is the length; `fps` the rate;
  `input_reference` the first frame.
- `GET /v1/videos/{id}` has its `status` (`queued`, `in_progress`, `completed`, `failed`), `progress` and `error`, and while it runs
  its `stage`, with `step` of `steps` while that is `sampling`, and `eta_s`, about how many seconds are left; an image's job has
  the same.
  `GET /v1/videos/{id}/content` is the file, and a 409 until it is done. `GET /v1/videos` lists the videos.
- `DELETE /v1/videos/{id}` cancels a video, or deletes it with its file.
- The file is in `dir` and survives a restart, until `ttl`. `/v1/media/{file}` serves it, and the images asked for as links,
  with the API key when the server has one.

### MP4

`sd-server` writes no MP4, so FFmpeg makes it from the uncompressed video: H.264 with AAC sound, which browsers, phones and
editors play. With FFmpeg on the machine a video is an MP4 unless the request's `output_format` says otherwise; without it a
video is a WebM, and a request for an MP4 gets a 400 with the reason. The server's start prints `mp4 on` or `mp4 off`.

- The release archives do not include FFmpeg. Any build with `libx264` does: put `ffmpeg.exe` beside `basalt.exe`, or have it on the
  `PATH`. A shared build's DLLs beside it also turn on [video input](../platforms.md#ffmpeg-for-video) for the chat models.
- A video over 1 GiB uncompressed is made from `sd-server`'s WebM instead, to spare the RAM.
- When FFmpeg fails on a finished video, the video is kept in the format it came in; its `file` says which, and the log why.

## Sharing the card

An image or video model takes [turns](models.md) with the chat models. A chat request that arrives during a
generation waits for that one, and goes before all the generations still queued.

The queued jobs of one model run together: with images and videos queued, all the videos and then all the images, so the
weights are not read again for every job. Another image or video model that has waited `batch` seconds gets the card after the
generation that runs.

- The chat model is ended, not put to sleep, unless [`model-cache-mib`](models.md#parking-models-in-ram) is set. Leave that at `0` when the
  RAM must hold the image or video model.
- With [`max-loaded-models`](models.md#several-models-loaded-at-once), models on different cards (`gpu`) stay loaded together.
- `/v1/load` and `/v1/unload` take these models' names; `/sleep` and `/pause` hold them too. `/v1/models` lists them,
  with `image` or `video` under `architecture.output_modalities`.
- The [console](../console.md) has them in its model menu, and their jobs in its queue and its requests. The Requests page
  shows each request, its progress and where its files are, with a picture given as its size. The speeds, the slots and the
  experts are the chat model's.
