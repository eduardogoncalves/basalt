"""A stand-in for stable-diffusion.cpp's sd-server: its native API over canned results, driven by the prompt.

`hold` in a prompt keeps the job generating until it is cancelled or the file `release` appears beside this script, and
`hold on` until `release` only, like a step that takes long; `fail` fails it;
`crash` ends the process. Every request body and the command line go to `seen.jsonl` beside it."""
import argparse
import base64
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(sys.argv[0]).resolve().parent
PNG = b"\x89PNG not really"
VIDEO = bytes(range(256)) * 8
jobs, lock = {}, threading.Lock()


def note(kind, value):
    with lock, open(HERE / "seen.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({kind: value}) + "\n")


def run(job):
    prompt = job["body"]["prompt"]
    job["status"] = "generating"
    steps = 4
    for step in range(steps):
        job["progress"] = {"stage": "sampling", "completed": step, "total": steps}
        if job["body"].get("preview") == "proj":
            job["preview"] = {"pass": 1, "step": step + 1, "total_steps": steps, "frames": 3,
                              "b64_json": base64.b64encode(PNG + bytes([step])).decode()}
        time.sleep(0.02)
    job["progress"] = {"stage": "vae_decode"}
    while "hold" in prompt and not (HERE / "release").exists():
        if job["cancel"] and "hold on" not in prompt:
            job.update(status="cancelled", error={"code": "cancelled", "message": "stopped"})
            return
        time.sleep(0.02)
    if "crash" in prompt:
        print("CUDA error: out of memory", flush=True)
        os._exit(3)
    if "fail" in prompt:
        job.update(status="failed", error={"code": "generation_failed", "message": "no room for the latent"})
        return
    if job["kind"] == "img_gen":
        n = job["body"].get("batch_count", 1)
        result = {"output_format": job["body"].get("output_format", "png"),
                  "images": [{"index": i, "b64_json": base64.b64encode(PNG).decode()} for i in range(n)]}
    else:
        result = {"output_format": job["body"].get("output_format", "webm"), "fps": job["body"].get("fps", 24),
                  "frame_count": job["body"].get("video_frames", 56), "b64_json": base64.b64encode(VIDEO).decode()}
        if "inline" not in prompt:
            result["media_url"] = "yes"
    job.update(status="completed", result=result)


def main():
    note("argv", sys.argv[1:])
    note("cuda", os.environ.get("CUDA_VISIBLE_DEVICES"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen-ip")
    ap.add_argument("--listen-port", type=int)
    ap.add_argument("--diffusion-model")
    ap.add_argument("--only", default="img_gen,vid_gen")
    a, _ = ap.parse_known_args()
    if a.diffusion_model and "broken" in a.diffusion_model:
        print("loading\r 10%\r 20%\n[ERROR] unknown tensor type", flush=True)
        sys.exit(1)
    modes = a.only.split(",")
    facts = {"supported_modes": modes,
             "defaults_by_mode": {m: {"width": 864, "height": 480, "fps": 24, "video_frames": 56} for m in modes},
             "output_formats_by_mode": {"img_gen": ["png", "jpeg"], "vid_gen": ["webm", "webp", "avi", "avi_raw"]},
             "loras": [{"name": "style", "path": "h3/style.safetensors"}, {"name": "x", "path": "a/x.gguf"},
                       {"name": "x", "path": "b/x.gguf"}]}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if parts[-1] == "capabilities":
                return self.send(200, facts)
            job = jobs.get(parts[3])
            if job is None:
                return self.send(404, {"error": "job not found"})
            if parts[-1] == "media":
                return self.send(200, VIDEO, "video/webm")
            self.send(200, {"id": parts[3], "status": job["status"], "progress": job.get("progress"),
                            **({"preview": job["preview"]} if "preview" in job and job["status"] == "generating" else {}),
                            "result": job.get("result"), "error": job.get("error")})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            parts = self.path.strip("/").split("/")
            if parts[-1] == "cancel":
                note("cancel", parts[3])
                jobs[parts[3]]["cancel"] = True
                return self.send(200, {})
            note(parts[-1], body)
            if body.get("width") == 13:
                return self.send(400, {"error": "invalid generation parameters"})
            name = f"job{len(jobs)}"
            jobs[name] = {"kind": parts[-1], "body": body, "status": "queued", "cancel": False}
            threading.Thread(target=run, args=(jobs[name],), daemon=True).start()
            self.send(202, {"id": name})

    print("listening", flush=True)
    ThreadingHTTPServer((a.listen_ip, a.listen_port), Handler).serve_forever()


if __name__ == "__main__":
    main()
