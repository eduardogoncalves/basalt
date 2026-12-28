"""Image and video models over a stand-in sd-server: turns on the card beside a chat model, jobs, files and refusals."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.media import jobs as media_jobs
from serve.media.config import MediaModel, media_config, missing_files, split_args
from serve.media.eta import Eta, Pace, clock_time
from serve.media.fields import generation, sampler, scheduler, sigmas
from serve.media.jobs import MediaService
from serve.media.mp4 import ConvertError, Mp4, source_format
from serve.media.multipart import parse_form
from serve.media.router import MediaRouter
from serve.media.store import MediaStore
from serve.tests import fake_sd_server
from serve.tests.test_router import MSGS, Base

PNG = base64.b64encode(b"a picture").decode()


def form(fields, files=()):
    """(content type, body) of a multipart form."""
    out = b""
    for name, value in fields:
        out += f'--XX\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    for name, data in files:
        out += (f'--XX\r\nContent-Disposition: form-data; name="{name}"; filename="a.png"\r\n'
                "Content-Type: image/png\r\n\r\n").encode() + data + b"\r\n"
    return 'multipart/form-data; boundary="XX"', out + b"--XX--\r\n"


@unittest.skipIf(os.name == "nt", "the stand-in starts by its #! line")
class MediaBase(Base):
    NAMES = ("A",)
    ONLY = {"pics": "img_gen", "clips": "vid_gen"}
    IDLE = 0

    def make_router(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        exe = self.folder / "sd-server"
        exe.write_text(f"#!{sys.executable} -I\n" + Path(fake_sd_server.__file__).read_text())
        exe.chmod(0o755)
        self.store = MediaStore(str(self.folder / "media"))
        self.media = {n: MediaService(MediaModel(n, ["--only", modes], gpu=0, idle_unload=self.IDLE), str(exe), self.store, Mp4(str(self.folder / "ffmpeg")))
                      for n, modes in self.ONLY.items()}
        for name, patch in (("POLL_S", 0.02),):
            p = mock.patch.object(media_jobs, name, patch)
            p.start()
            self.addCleanup(p.stop)
        return MediaRouter(list(self.svcs.values()), media=list(self.media.values()), store=self.store)

    def seen(self, kind):
        try:
            lines = (self.folder / "seen.jsonl").read_text().splitlines()
        except OSError:
            return []
        return [json.loads(x)[kind] for x in lines if kind in json.loads(x)]

    def ask(self, method, path, body=None, headers=None):
        c = self.conn()
        try:
            if isinstance(body, dict):
                body, headers = json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})}
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            data = r.read()
            if "json" in (r.getheader("Content-Type") or ""):
                data = json.loads(data)
            return r.status, data, dict(r.getheaders())
        finally:
            c.close()

    def video(self, **fields):
        status, video, _ = self.ask("POST", "/v1/videos", {"model": "clips", "prompt": "a cat", **fields})
        self.assertEqual(status, 200, video)
        return video

    def finished(self, video):
        path = f"/v1/videos/{video['id']}"
        self.wait_until(lambda: self.ask("GET", path)[1]["status"] in ("completed", "failed"))
        return self.ask("GET", path)[1]


class Images(MediaBase):
    def test_an_image_comes_back_as_base64_with_the_native_request_behind_it(self):
        status, reply, _ = self.ask("POST", "/v1/images/generations", {
            "model": "pics", "prompt": "a cat", "n": 2, "size": "1024x768", "steps": 6, "cfg_scale": 1, "seed": 7,
            "sampler_name": "Euler a", "sigmas": "minimax-h3-image", "quality": "high",
            "lora": ["style", {"path": "a/x.gguf", "multiplier": 0.5}],
            "extra_body": {"sample_params": {"eta": 0.5}, "vae_tiling": True}})
        self.assertEqual(status, 200, reply)
        self.assertEqual([base64.b64decode(x["b64_json"]) for x in reply["data"]], [fake_sd_server.PNG] * 2)
        self.assertEqual(reply["output_format"], "png")
        native = self.seen("img_gen")[0]
        self.assertEqual(native["sample_params"], {
            "sample_steps": 6, "sample_method": "euler_a", "eta": 0.5, "guidance": {"txt_cfg": 1},
            "custom_sigmas": sigmas("sigmas", "minimax-h3-image")})
        self.assertEqual({k: native[k] for k in ("width", "height", "batch_count", "seed", "vae_tiling")},
                         {"width": 1024, "height": 768, "batch_count": 2, "seed": 7, "vae_tiling": True})
        self.assertEqual(native["lora"], [{"path": "h3/style.safetensors", "multiplier": 1.0, "is_high_noise": False},
                                          {"path": "a/x.gguf", "multiplier": 0.5, "is_high_noise": False}])
        self.assertEqual(self.seen("cuda"), ["0"])

    def test_a_models_own_loras_are_for_the_requests_that_name_none(self):
        self.media["pics"].lora = [{"path": "style", "multiplier": 0.8, "is_high_noise": False}]
        for said in ({}, {"lora": ["a/x.gguf"]}, {"lora": []}, {"lora": None}, {"extra_body": {"lora": []}}):
            body = {"model": "pics", "prompt": "a cat", **said}
            self.assertEqual(self.ask("POST", "/v1/images/generations", body)[0], 200)
        own = [("h3/style.safetensors", 0.8)]
        self.assertEqual([[(x["path"], x["multiplier"]) for x in n.get("lora", [])] for n in self.seen("img_gen")],
                         [own, [("a/x.gguf", 1.0)], [], own, []])

    def test_links_name_the_address_the_client_used(self):
        body = {"model": "pics", "prompt": "a cat", "response_format": "url"}
        url = self.ask("POST", "/v1/images/generations", body)[1]["data"][0]["url"]
        self.assertTrue(url.startswith(f"http://127.0.0.1:{self.port}/v1/media/"), url)
        status, data, headers = self.ask("GET", url.split(str(self.port), 1)[1])
        self.assertEqual((status, data, headers["Content-Type"]), (200, fake_sd_server.PNG, "image/png"))
        behind = {"X-Forwarded-Host": "llm.example.com, inner", "X-Forwarded-Proto": "https"}
        url = self.ask("POST", "/v1/images/generations", body, behind)[1]["data"][0]["url"]
        self.assertTrue(url.startswith("https://llm.example.com/v1/media/"), url)
        self.store.base_url = "https://files.example.com"
        url = self.ask("POST", "/v1/images/generations", body)[1]["data"][0]["url"]
        self.assertTrue(url.startswith("https://files.example.com/v1/media/"), url)

    def test_an_edit_takes_a_form_or_json(self):
        kind, body = form([("model", "pics"), ("prompt", "snow"), ("steps", "4")],
                          [("image[]", b"one\r\n--X"), ("image[]", b"two"), ("mask", b"m")])
        status, reply, _ = self.ask("POST", "/v1/images/edits", body, {"Content-Type": kind})
        self.assertEqual(status, 200, reply)
        data = {"model": "pics", "prompt": "snow", "images": [{"image_url": f"data:image/png;base64,{PNG}"}]}
        self.assertEqual(self.ask("POST", "/v1/images/edits", data)[0], 200)
        by_form, by_json = self.seen("img_gen")
        self.assertEqual([base64.b64decode(x) for x in by_form["ref_images"]], [b"one\r\n--X", b"two"])
        self.assertEqual(base64.b64decode(by_form["mask_image"]), b"m")
        self.assertEqual(by_form["sample_params"], {"sample_steps": 4})
        self.assertEqual(by_json["ref_images"], [PNG])

    def test_an_async_image_is_a_job(self):
        status, job, _ = self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "hold", "async": True})
        self.assertEqual((status, job["object"], job["error"]), (202, "image.generation", None))
        path = f"/v1/images/{job['id']}"
        self.wait_until(lambda: self.ask("GET", path)[1]["status"] == "in_progress")
        (self.folder / "release").touch()
        self.wait_until(lambda: self.ask("GET", path)[1]["status"] == "completed")
        self.assertEqual(self.ask("GET", path)[1]["data"], [{"b64_json": base64.b64encode(fake_sd_server.PNG).decode()}])
        listed = self.ask("GET", "/v1/images?model=pics")[1]["data"]
        self.assertEqual([(x["id"], "data" in x) for x in listed], [(job["id"], False)])
        self.assertTrue(self.ask("DELETE", path)[1]["deleted"])
        self.assertEqual(self.ask("GET", path)[0], 404)

    def test_wrong_requests_are_refused(self):
        for fields, said in (({"prompt": ""}, "prompt"), ({"size": "big"}, "size"), ({"steps": "x"}, "steps"),
                             ({"sampler_name": "nope"}, "sampler_name"), ({"response_format": "file"}, "response_format"),
                             ({"prompt": "a <lora:x:1>"}, "lora"), ({"n": 0}, "n:"), ({"width": 5}, "width"),
                             ({"lora": ["gone"]}, "h3/style.safetensors"), ({"lora": ["x"]}, "more than one"),
                             ({"width": 13, "height": 64}, "invalid generation parameters"),
                             ({"model": "clips"}, "does not make images"), ({"model": "A"}, "chat model")):
            with self.subTest(fields=fields):
                status, reply, _ = self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a cat", **fields})
                self.assertEqual(status, 400, reply)
                self.assertIn(said, reply["error"]["message"])
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"model": "zzz", "prompt": "a"})[0], 404)
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"prompt": "a"})[0], 404)     # two to choose from
        self.assertEqual(self.ask("POST", "/v1/images/variations", {"prompt": "a"})[1]["error"]["code"], "unknown_url")
        self.assertEqual(self.ask("GET", "/v1/images/generations")[0], 405)
        status, reply, _ = self.ask("POST", "/v1/images/edits", {"model": "pics", "prompt": "a", "image": "http://x/y.png"})
        self.assertEqual((status, "fetch" in reply["error"]["message"]), (400, True))
        status, reply, _ = self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "fail"})
        self.assertEqual((status, reply["error"]["message"]), (500, "no room for the latent"))

    def test_a_client_that_leaves_ends_its_generation(self):
        c = self.conn()
        c.request("POST", "/v1/images/generations", json.dumps({"model": "pics", "prompt": "hold"}),
                  {"Content-Type": "application/json"})
        self.wait_until(lambda: self.seen("img_gen"))
        c.close()
        self.wait_until(lambda: self.seen("cancel"))
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "next"})[0], 200)

    def test_another_sites_page_is_refused(self):
        foreign = {"Origin": "https://evil.example"}
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a"}, foreign)[0], 403)
        self.assertEqual(self.ask("DELETE", "/v1/videos/video_1", headers=foreign)[0], 403)
        self.router.shared.api_key = "secret"
        for method, path in (("GET", "/v1/media/x"), ("DELETE", "/v1/videos/x"), ("GET", "/v1/videos")):
            self.assertEqual(self.ask(method, path)[0], 401)


class Videos(MediaBase):
    def test_a_video_is_made_stored_served_and_deleted(self):
        video = self.finished(self.video(seconds="4", input_reference={"image_url": f"data:image/png;base64,{PNG}"}))
        self.assertEqual((video["status"], video["progress"], video["size"], video["seconds"]),
                         ("completed", 100, "864x480", "4"))
        native = self.seen("vid_gen")[0]
        self.assertEqual((native["video_frames"], native["output_format"], native["init_image"]), (96, "webm", PNG))
        content = f"/v1/videos/{video['id']}/content"
        status, data, headers = self.ask("GET", content)
        self.assertEqual((status, data, headers["Content-Type"]), (200, fake_sd_server.VIDEO, "video/webm"))
        for asked, part in (("bytes=10-19", slice(10, 20)), ("bytes=2000-", slice(2000, None)), ("bytes=-5", slice(-5, None))):
            status, data, headers = self.ask("GET", content, headers={"Range": asked})
            self.assertEqual((status, data), (206, fake_sd_server.VIDEO[part]), asked)
        self.assertEqual(self.ask("GET", content, headers={"Range": "bytes=9999-"})[0], 416)
        self.assertEqual(self.ask("GET", f"/v1/media/{video['file']}")[1], fake_sd_server.VIDEO)

        for svc in self.media.values():                 # as after a restart: only the files are left
            svc.jobs.clear()
        self.assertEqual(self.ask("GET", f"/v1/videos/{video['id']}")[1]["status"], "completed")
        self.assertEqual([v["id"] for v in self.ask("GET", "/v1/videos")[1]["data"]], [video["id"]])
        self.assertEqual(self.ask("GET", content)[0], 200)
        self.assertTrue(self.ask("DELETE", f"/v1/videos/{video['id']}")[1]["deleted"])
        self.assertEqual(self.ask("GET", content)[0], 404)
        self.assertEqual(list(self.store.folder.iterdir()), [])

    def ffmpeg(self, encoders="libx264", code=0):
        """A stand-in FFmpeg: it lists `encoders`, and writes its input's last bytes as the MP4."""
        exe = self.folder / "ffmpeg"
        exe.write_text(f"#!{sys.executable} -I\nimport sys\nif sys.argv[-1] == '-encoders':\n    print({encoders!r})\n    sys.exit()\n"
                       f"open(sys.argv[-1], 'wb').write(b'mp4 ' + open(sys.argv[sys.argv.index('-i') + 1], 'rb').read()[-4:])\n"
                       f"print('no space')\nsys.exit({code})\n")
        exe.chmod(0o755)

    def test_an_mp4_is_made_of_the_uncompressed_video(self):
        self.ffmpeg()
        for fields in ({}, {"output_format": "mp4"}):
            video = self.finished(self.video(**fields))
            self.assertEqual((video["status"], "stage" in video, video["file"][-4:]), ("completed", False, ".mp4"))
            status, data, headers = self.ask("GET", f"/v1/videos/{video['id']}/content")
            self.assertEqual((status, data, headers["Content-Type"]), (200, b"mp4 \xfc\xfd\xfe\xff", "video/mp4"))
        self.finished(self.video(output_format="webm"))
        self.finished(self.video(size="1920x1088", frames=362))
        self.assertEqual([n["output_format"] for n in self.seen("vid_gen")], ["avi_raw", "avi_raw", "webm", "webm"])
        self.assertEqual({p.suffix for p in self.store.folder.iterdir()}, {".mp4", ".webm", ".meta"})

    def test_a_video_is_kept_when_ffmpeg_fails(self):
        self.ffmpeg(code=1)
        video = self.finished(self.video(output_format="mp4"))
        self.assertEqual((video["status"], video["file"][-4:]), ("completed", ".avi"))
        self.ffmpeg(encoders="mpeg4")
        self.media["clips"].mp4.checked = None
        status, reply, _ = self.ask("POST", "/v1/videos", {"model": "clips", "prompt": "a", "output_format": "mp4"})
        self.assertEqual((status, "no libx264" in reply["error"]["message"]), (400, True))
        self.assertEqual(self.finished(self.video())["file"][-5:], ".webm")

    def test_a_video_whose_result_is_inline(self):
        video = self.finished(self.video(prompt="inline", frames=48, fps=16, size="320x320"))
        self.assertEqual((video["status"], video["seconds"], video["size"]), ("completed", "3", "320x320"))

    def test_the_content_of_an_unfinished_video(self):
        video = self.video(prompt="hold")
        self.assertEqual(self.ask("GET", f"/v1/videos/{video['id']}/content")[0], 409)
        self.wait_until(lambda: self.seen("vid_gen"))
        self.ask("DELETE", f"/v1/videos/{video['id']}")
        self.wait_until(lambda: self.seen("cancel"))
        self.assertEqual(self.ask("GET", f"/v1/videos/{video['id']}")[0], 404)

    def test_a_crash_fails_its_job_and_the_next_one_starts_again(self):
        video = self.finished(self.video(prompt="crash"))
        self.assertEqual(video["status"], "failed")
        self.assertIn("out of memory", video["error"]["message"])
        self.assertEqual(self.finished(self.video())["status"], "completed")
        self.assertEqual(len(self.seen("argv")), 2)

    def test_a_step_that_outlasts_its_cancel_ends_with_the_process(self):
        with mock.patch.object(media_jobs, "CANCEL_WAIT_S", 0.1):
            first, second = self.video(prompt="hold on"), self.video()
            self.wait_until(lambda: self.seen("vid_gen"))
            self.ask("DELETE", f"/v1/videos/{first['id']}")
            self.assertEqual(self.finished(second)["status"], "completed")
        self.assertEqual((len(self.seen("cancel")), len(self.seen("argv"))), (1, 2))
        self.assertEqual([r["finish"] for r in self.media["clips"].history], ["cancelled", "stop"])

    def test_a_cancel_that_is_heard_keeps_the_model(self):
        video = self.video(prompt="hold")
        self.wait_until(lambda: self.seen("vid_gen"))
        self.ask("DELETE", f"/v1/videos/{video['id']}")
        self.assertEqual(self.finished(self.video())["status"], "completed")
        self.assertEqual(len(self.seen("argv")), 1)

    def test_a_model_that_does_not_load(self):
        self.media["clips"].engine.args = ["--diffusion-model", "broken.gguf"]
        video = self.finished(self.video())
        self.assertIn("unknown tensor type", video["error"]["message"])
        rows = {m["id"]: m for m in self.ask("GET", "/v1/models")[1]["data"]}
        self.assertEqual(rows["clips"]["status"]["value"], "failed")


class Turns(MediaBase):
    def test_the_chat_model_ends_before_the_image_model_starts_and_back(self):
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a"})[0], 200)
        self.assertEqual([e[0] for e in self.events], ["start", "gen", "done", "end"])
        self.assertTrue(self.media["pics"].loaded())
        self.assertEqual(self.chat("A")[0], 200)
        self.assertFalse(self.media["pics"].loaded())
        self.assertEqual(self.finished(self.video())["status"], "completed")
        self.assertFalse(self.engines["A"].alive())

    def test_a_chat_waits_for_one_generation_not_for_all_of_them(self):
        first, second = self.video(prompt="hold"), self.video(prompt="hold too")
        self.wait_until(lambda: self.seen("vid_gen"))
        out = {}
        chat = self.chat_later("A", out)
        self.wait_until(lambda: self.queued() == ["A"])
        self.engines["A"].release.clear()
        self.ask("DELETE", f"/v1/videos/{first['id']}")
        self.wait_until(lambda: self.engines["A"].generating)
        self.assertEqual(self.ask("GET", f"/v1/videos/{second['id']}")[1]["status"], "queued")
        self.engines["A"].release.set()
        chat.join(10)
        self.assertEqual(out["A"][0], 200)
        (self.folder / "release").touch()
        self.assertEqual(self.finished(second)["status"], "completed")

    def ran(self, *jobs):
        """Queue the jobs behind a running video, let it go, and return which model ran each, in order."""
        first = self.video(prompt="hold")
        self.wait_until(lambda: self.seen("vid_gen"))
        for kind in jobs:
            if kind == "chat":
                self.chat_later("A")
                self.wait_until(lambda: "A" in self.queued())
            elif kind == "video":
                self.video()
            else:
                self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a", "async": True})
                self.wait_until(lambda: "pics" in self.queued())
        (self.folder / "release").touch()
        self.wait_until(lambda: self.ask("GET", f"/v1/videos/{first['id']}")[1]["status"] == "completed")
        self.wait_until(lambda: not any(m.live_reqs for m in self.media.values()) and not self.queued())
        lines = [json.loads(x) for x in (self.folder / "seen.jsonl").read_text().splitlines()]
        return [k[:3] for x in lines for k in x if k in ("vid_gen", "img_gen")], len(self.seen("argv"))

    def test_the_queued_jobs_of_one_model_run_together(self):
        self.assertEqual(self.ran("image", "video", "image", "video"), (["vid"] * 3 + ["img"] * 2, 2))

    def test_another_model_waits_no_longer_than_the_batch(self):
        self.router.batch = 0
        self.assertEqual(self.ran("image", "video", "image", "video"), (["vid", "img", "vid", "img", "vid"], 5))

    def test_a_chat_goes_before_a_model_that_waited_longer(self):
        loads, swap = [], self.router._swap
        self.router._swap = lambda old, new, *rest: loads.append(new.model) or swap(old, new, *rest)
        self.assertEqual(self.ran("image", "video", "chat"), (["vid", "img", "vid"], 3))
        self.assertEqual(loads, ["clips", "A", "pics", "clips"])

    def test_a_turn_kept_for_a_cancelled_job_is_given_back(self):
        first, second = self.video(prompt="hold"), self.video()
        clips = self.media["clips"]
        end, gone = clips._end, clips.job(second["id"])

        def cancels(job, error):                        # between the first generation's end and the next one's start
            end(job, error)
            if job.id == first["id"]:
                self.assertIsNotNone(clips.turn)
                clips.forget(gone)
        clips._end = cancels
        (self.folder / "release").touch()
        self.finished(first)
        self.assertEqual(self.chat("A")[0], 200)
        self.assertIsNone(clips.turn)

    def test_a_chat_need_not_name_the_only_chat_model(self):
        for name in ({}, {"model": "anything"}):
            self.assertEqual(self.post("/v1/chat/completions", {"messages": MSGS, "max_tokens": 8, **name})[0], 200)
        status, raw = self.chat("pics")
        self.assertEqual(status, 400)
        self.assertIn("/v1/images/generations", raw)

    def test_what_a_model_makes_is_known_before_its_first_load(self):
        def kinds(name):
            return self.ask("GET", f"/v1/models/{name}")[1]["architecture"]["output_modalities"]
        self.assertEqual(kinds("pics"), ["image", "video"])
        self.media["pics"].makes = "image"
        self.assertEqual(kinds("pics"), ["image"])
        status, reply, _ = self.ask("POST", "/v1/videos", {"model": "pics", "prompt": "a cat"})
        self.assertEqual((status, "pics does not make videos" in reply["error"]["message"]), (400, True))
        self.assertFalse(self.media["pics"].loaded())                   # refused without a start of sd-server

    def test_load_and_unload_by_name(self):
        self.assertEqual(self.ask("POST", "/v1/load", {"model": "pics"})[1], {"status": "loaded", "model": "pics"})
        self.assertTrue(self.media["pics"].loaded())
        rows = {m["id"]: m for m in self.ask("GET", "/v1/models")[1]["data"]}
        self.assertEqual((rows["pics"]["status"]["value"], rows["pics"]["architecture"]["output_modalities"]),
                         ("loaded", ["image"]))
        self.assertEqual(self.ask("GET", "/v1/models/pics")[1]["id"], "pics")
        self.assertEqual(self.ask("POST", "/v1/unload", {"model": "pics"})[1]["status"], "unloaded")
        self.assertFalse(self.media["pics"].loaded())
        self.video(prompt="hold")
        self.wait_until(lambda: self.seen("vid_gen"))
        self.assertEqual(self.ask("POST", "/v1/unload", {"model": "clips"})[0], 409)

    def test_the_status_routes_stay_the_chat_models(self):
        self.ask("POST", "/v1/load", {"model": "pics"})
        self.assertEqual(self.ask("GET", "/health")[1]["model"], "A")
        for path in ("/v1/status", "/props?model=A", "/slots", "/status"):
            self.assertIn(self.ask("GET", path)[0], (200, 503), path)
        self.assertEqual(self.ask("GET", "/metrics?format=prometheus")[0], 200)

    def state(self):
        """What the console is sent."""
        return self.router.metrics(self.router.shown(), include_slots=True, combined=True)

    def requests(self):
        return self.ask("GET", "/api/monitor")[1]["requests"]

    def test_the_console_shows_a_generation_and_the_jobs_behind_it(self):
        self.assertEqual((self.state()["live"]["queue"], self.state()["live"]["media"]), ([], None))
        running, behind = self.video(prompt="hold"), self.video(prompt="hold")
        self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "hold", "async": True})
        self.wait_until(lambda: self.seen("vid_gen"))
        state = self.state()
        rows = {m["id"]: m for m in state["models"]}
        self.assertEqual([(rows[n].get("running"), rows[n].get("queued")) for n in ("clips", "pics")], [(1, 1), (0, 1)])
        self.assertEqual(sorted((q["api"], q["model"]) for q in state["live"]["queue"]), [("Images", "pics"), ("Videos", "clips")])
        self.assertEqual(state["live"]["queued"], 2)
        run = {m["model"]: m for m in state["live"]["models"]}["clips"]
        self.assertEqual((run["state"], run["elapsed_s"] >= 0), ("generating", True))
        self.wait_until(lambda: self.state()["live"]["media"].get("stage"))      # the page's map is the generation's
        self.assertEqual({k: self.state()["live"]["media"][k] for k in ("model", "kind")}, {"model": "clips", "kind": "video"})
        self.assertEqual(sorted(r["state"] for r in self.requests()), ["generating", "queued", "queued"])
        for video in (behind, running):
            self.ask("DELETE", f"/v1/videos/{video['id']}")
        self.wait_until(lambda: self.state()["live"]["queued"] == 0)
        self.assertEqual({r["finish"] for r in self.state()["loaded_requests"] if r["model"] == "clips"}, {"cancelled"})

    def test_the_stage_of_a_running_video(self):
        video = self.video(prompt="hold")
        path = f"/v1/videos/{video['id']}"
        self.wait_until(lambda: self.ask("GET", path)[1].get("stage") == "vae_decode")
        got = self.ask("GET", path)[1]
        self.assertEqual((got["progress"], "step" in got), (90, False))
        self.media["clips"].running.eta.pace.after = 1.0        # as an earlier video would have left it
        self.assertGreater(self.ask("GET", path)[1]["eta_s"], 1000)
        self.wait_until(lambda: " vae_decode, about " in self.ask("GET", f"/api/monitor?id={self.requests()[0]['id']}")[1]["output"])
        self.media["clips"].pace.after = 0.0
        self.assertEqual(self.state()["live"]["media"]["stage"], "vae_decode")
        self.wait_until(lambda: self.ask("GET", f"/api/monitor?id={self.requests()[0]['id']}")[1]["output"].endswith("% vae_decode"))
        (self.folder / "release").touch()
        self.assertNotIn("stage", self.finished(video))

    def test_the_preview_of_a_running_generation(self):
        video, plain = self.video(prompt="hold"), self.video(prompt="hold", extra_body={"preview": "none"})
        path = f"/v1/videos/{video['id']}"
        last = fake_sd_server.PNG + bytes([3])
        self.wait_until(lambda: self.ask("GET", f"{path}/preview")[1] == last)
        status, _, headers = self.ask("GET", f"{path}/preview")
        self.assertEqual((status, headers["Content-Type"], headers["Cache-Control"]), (200, "image/png", "no-store"))
        seen = self.ask("GET", path)[1]["preview"]
        self.assertEqual((seen["n"] in range(1, 5), seen["frames"]), (True, 3))
        shown = self.state()["live"]["media"]
        self.assertEqual((shown["id"], shown["preview"], shown["cancelling"]), (video["id"], seen, False))
        self.assertEqual(self.ask("GET", f"/v1/images/{video['id']}/preview")[0], 404)       # not an image's id
        self.assertEqual(self.ask("GET", f"/v1/videos/{plain['id']}/preview")[0], 404)       # not begun
        self.ask("DELETE", path)
        self.wait_until(lambda: self.ask("GET", f"/v1/videos/{plain['id']}")[1].get("stage") == "vae_decode")
        self.assertNotIn("preview", self.ask("GET", f"/v1/videos/{plain['id']}")[1])
        (self.folder / "release").touch()
        self.assertNotIn("preview", self.finished(plain))
        self.assertEqual(self.ask("GET", f"/v1/videos/{plain['id']}/preview")[0], 404)

    def test_the_console_is_told_that_the_running_generation_is_being_cancelled(self):
        video, engine = self.video(prompt="hold"), self.media["clips"].engine
        ask = engine.request                            # sd-server ends at the next step, which here is `release`
        engine.request = lambda method, path, *more: (200, b"{}") if path.endswith("/cancel") else ask(method, path, *more)
        self.wait_until(lambda: (self.state()["live"]["media"] or {}).get("stage"))
        self.assertTrue(self.ask("DELETE", f"/v1/videos/{video['id']}")[1]["deleted"])
        shown = self.state()["live"]["media"]
        self.assertEqual((shown["id"], shown["cancelling"]), (video["id"], True))
        (self.folder / "release").touch()
        self.wait_until(lambda: self.state()["live"]["media"] is None)
        self.assertEqual(self.ask("GET", "/v1/videos")[1]["data"], [])

    def test_the_block_decides_for_a_request_that_does_not_say(self):
        self.router.response_format, self.router.later = "url", True
        ask = {"model": "pics", "prompt": "a cat"}
        status, job, _ = self.ask("POST", "/v1/images/generations", ask)
        self.assertEqual((status, job["status"] in ("queued", "in_progress", "completed")), (202, True))
        self.wait_until(lambda: self.ask("GET", f"/v1/images/{job['id']}")[1]["status"] == "completed")
        self.assertIn("/v1/media/", self.ask("GET", f"/v1/images/{job['id']}")[1]["data"][0]["url"])
        status, reply, _ = self.ask("POST", "/v1/images/generations", {**ask, "async": False, "response_format": "b64_json"})
        self.assertEqual((status, list(reply["data"][0])), (200, ["b64_json"]))

    def test_what_cannot_run_is_refused_before_it_is_queued(self):
        wrong = (({"output_format": "mp4"}, "ffmpeg did not start"), ({"extra_body": {"output_format": "gif"}}, "'gif'"),
                 ({"steps": 0}, "steps: 1 or more"), ({"strength": 2}, "strength: from 0 to 1"), ({"cfg_scale": -1}, "cfg_scale"))
        for load in (False, True):
            if load:
                self.ask("POST", "/v1/load", {"model": "clips"})
                wrong += (({"lora": ["gone"]}, "h3/style.safetensors"),)
            for fields, said in wrong:
                with self.subTest(fields=fields, load=load):
                    status, reply, _ = self.ask("POST", "/v1/videos", {"model": "clips", "prompt": "a fox", **fields})
                    self.assertEqual((status, said in reply["error"]["message"]), (400, True), reply)
            self.assertEqual(self.media["clips"].loaded(), load)        # sd-server was not started to say so
        self.assertEqual(self.ask("GET", "/v1/videos")[1]["data"], [])
        self.assertEqual({r["http_status"] for r in self.requests()}, {400})
        status, reply, _ = self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a", "size": "4128x64"})
        self.assertEqual((status, "4096" in reply["error"]["message"]), (400, True))
        self.assertEqual(self.video(output_format="WEBM")["status"], "queued")

    def test_a_request_is_recorded_with_its_result(self):
        big = base64.b64encode(b"\x89PNG" + bytes(9000)).decode()
        self.ask("POST", "/v1/images/edits", {"model": "pics", "prompt": "a hat", "image": big, "response_format": "url"})
        self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a cat"})
        self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a cat", "size": "big"})
        self.wait_until(lambda: all(r["finished_at"] for r in self.requests()))
        wrong, plain, edit = [self.ask("GET", f"/api/monitor?id={r['id']}")[1] for r in self.requests()]
        self.assertEqual((wrong["state"], wrong["http_status"], "size" in wrong["error"]["message"]), ("error", 400, True))
        self.assertEqual((plain["state"], plain["path"], plain["output"]), ("completed", "/v1/images/generations", "png (b64_json)"))
        self.assertIn("KB]", json.loads(edit["input"])["image"])
        self.assertIn("/v1/media/", edit["output"])
        self.assertEqual(json.loads(edit["response"])["data"][0]["url"], edit["output"])
        self.assertEqual([r["finish"] for r in self.state()["loaded_requests"]], ["stop", "stop"])
        self.assertEqual(self.ask("POST", "/api/monitor/clear", {})[1], {"remaining": 0})
        self.assertEqual(self.requests(), [])

    def test_a_held_card_and_a_pause_refuse_generations(self):
        self.ask("POST", "/v1/load", {"model": "pics"})
        self.assertEqual(self.ask("POST", "/sleep", {})[1]["status"], "asleep")
        self.assertFalse(self.media["pics"].loaded())
        ask = {"model": "pics", "prompt": "a"}
        self.assertEqual(self.ask("POST", "/v1/images/generations", ask)[0], 503)
        self.assertEqual(self.ask("POST", "/wake", {})[1]["status"], "awake")
        self.assertEqual(self.ask("POST", "/v1/images/generations", ask)[0], 200)
        self.assertEqual(self.ask("POST", "/pause", {"unload": True})[1]["unload"], "unloaded")
        self.assertFalse(self.media["pics"].loaded())
        self.assertEqual(self.ask("POST", "/v1/images/generations", ask)[0], 503)

    def test_the_stop_ends_a_generation(self):
        self.video(prompt="hold")
        self.wait_until(lambda: self.seen("vid_gen"))
        t = time.monotonic()
        self.router.stop()
        self.assertFalse(self.media["clips"].loaded())
        self.assertLess(time.monotonic() - t, 5)


class SeparateCards(MediaBase):
    def make_router(self):
        router = super().make_router()
        router.max_loaded = 2
        self.media["pics"].gpu_indices = [1]
        return router

    def test_the_reports_of_several_loaded_models(self):
        self.chat("A")
        self.ask("POST", "/v1/load", {"model": "pics"})
        self.assertTrue(self.engines["A"].alive() and self.media["pics"].loaded())
        live = self.ask("GET", "/metrics")[1]["live"]
        self.assertEqual([m["model"] for m in live["models"]], ["A", "pics"])
        self.assertEqual(self.router.telemetry_extra()["tok_s"] or 0, 0)


class IdleUnload(MediaBase):
    IDLE = 0.2

    def test_an_idle_model_leaves_the_card(self):
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a"})[0], 200)
        self.wait_until(lambda: not self.media["pics"].loaded())
        self.assertEqual(self.ask("POST", "/v1/images/generations", {"model": "pics", "prompt": "a"})[0], 200)


class TimeLeft(unittest.TestCase):
    def setUp(self):
        self.now, self.pace = 100.0, Pace()

    def eta(self, shape=(1344, 768, 124), passes=1):
        return Eta(self.pace, shape, passes, clock=lambda: self.now)

    def run_steps(self, eta, first, others, steps=8, at_pass=1):
        eta.sampling(0, steps, at_pass)
        for n in range(1, steps + 1):
            self.now += first if n == 1 else others
            eta.sampling(n, steps, at_pass)
            yield n

    def test_the_steps_say_it_and_then_the_last_generation(self):
        eta = self.eta()
        self.assertIsNone(eta.left())
        steps = self.run_steps(eta, 90, 80)
        next(steps)
        self.assertEqual(eta.left(), 8 * 90)            # seven steps, and one for what follows them
        self.now += 30
        self.assertEqual(eta.left(), 8 * 90 - 30)
        self.now -= 30
        next(steps)
        self.assertEqual(eta.left(), 7 * 80)            # the first step, which loads the weights, no longer counts
        list(steps)
        eta.after()
        self.now += 20
        self.assertEqual(eta.left(), 60)
        self.now += 100
        self.assertIsNone(eta.left())                   # longer than known: nothing instead of a wrong number
        eta.ended()

        again = self.eta()
        again.sampling(0, 8)
        self.assertEqual(again.left(), 8 * 80 + 120)
        half = self.eta((1344, 768, 62))
        half.sampling(0, 8)
        self.assertIsNone(half.left())                  # a step of another size is not known, what follows goes by the pixels
        next(self.run_steps(half, 40, 40))
        self.assertEqual(half.left(), 7 * 40 + 60)

    def test_a_late_step_waits_for_its_end(self):
        eta = self.eta()
        steps = self.run_steps(eta, 10, 10, steps=2)
        next(steps)
        self.now += 500
        self.assertEqual(eta.left(), 10)

    def test_every_image_samples(self):
        eta = self.eta((1024, 1024, 1), passes=2)
        first = self.run_steps(eta, 5, 5, steps=6)
        next(first)
        self.assertEqual(eta.left(), 5 * 5 + 6 * 5 + 5)
        list(first)
        next(self.run_steps(eta, 5, 5, steps=6, at_pass=2))
        self.assertEqual(eta.left(), 5 * 5 + 5)

    def test_as_a_clock(self):
        self.assertEqual([clock_time(s) for s in (5, 90, 600, 3725)], ["0:05", "1:30", "10:00", "1:02:05"])


class Config(unittest.TestCase):
    HERE = Path("/etc/basalt")

    def read(self, *models, **section):
        return media_config({"models": list(models), **section}, self.HERE)

    def test_a_model_entry_becomes_a_command_line(self):
        out = self.read({"alias": "h3", "model": "h3.gguf", "vae": "vae.safetensors", "llm": "/w/qwen.gguf", "clip-l": "l.gguf",
                         "offload-to-cpu": True, "vae-tiling": False, "steps": 8, "flash-attn": "on", "gpu": 1,
                         "makes": "image",
                         "sd-args": '--max-vram 14 --model-args "a b" C:\\x'}, ttl=60, dir="out")
        model = out.models[0]
        self.assertEqual(model.args, ["--diffusion-model", "/etc/basalt/h3.gguf", "--vae", "/etc/basalt/vae.safetensors",
                                      "--llm", "/w/qwen.gguf", "--clip_l", "/etc/basalt/l.gguf", "--offload-to-cpu",
                                      "--steps", "8", "--flash-attn", "on", "--max-vram", "14", "--model-args", "a b", "C:\\x"])
        self.assertEqual((model.name, model.gpu, model.makes, out.ttl, out.folder), ("h3", 1, "image", 60, "/etc/basalt/out"))
        whole = self.read({"model": "sdxl.safetensors"}).models[0]
        self.assertEqual((whole.name, whole.args), ("sdxl.safetensors", ["--model", "/etc/basalt/sdxl.safetensors"]))
        self.assertEqual((out.response_format, out.later), ("b64_json", False))
        out2 = self.read({"model": "m"}, **{"response-format": "url", "async": True})
        self.assertEqual((out2.response_format, out2.later), ("url", True))
        self.assertEqual(len(missing_files(out)), 5)            # sd-server and the four files
        self.assertIsNone(media_config(None, self.HERE))

    def test_a_models_own_loras_are_looked_for_when_the_server_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "sub").mkdir()
            (Path(folder) / "sub" / "turbo.safetensors").touch()
            out = self.read({"model": "m", "lora-model-dir": folder, "steps": 4,
                             "lora": ["turbo", "turbo.safetensors", {"path": "sub\\turbo.safetensors", "multiplier": 0.5}, "gone"]})
            self.assertEqual(out.models[0].args[-2:], ["--steps", "4"])
            self.assertNotIn("--lora", out.models[0].args)
            self.assertEqual([x["multiplier"] for x in out.models[0].lora], [1.0, 1.0, 0.5, 1.0])
            self.assertEqual([x for x in missing_files(out) if "LoRA" in x],
                             [f"media model 'm': no LoRA gone in {folder} (the \"lora\" key)"])

    def test_wrong_settings_are_named(self):
        ok = {"model": "m"}
        for models, section, said in (
                ([], {}, "media.models"), ([{}], {}, 'media.models[0]: "model"'), ([ok, ok], {}, "names two models"),
                ([{**ok, "gpu": "0,1"}], {}, "media.models[0].gpu"), ([{**ok, "vae": 3}], {}, "media.models[0].vae"),
                ([{**ok, "makes": "gif"}], {}, "media.models[0].makes"),
                ([{**ok, "lora": ["a"]}], {}, 'media.models[0].lora: "lora-model-dir"'), ([{**ok, "lora": [{"file": "a"}]}], {}, "media.models[0].lora[0].file"), ([{**ok, "steps": [1]}], {}, "media.models[0].steps"), ([{**ok, "listen-port": 1}], {}, "address"),
                ([{**ok, "sd-args": "--listen-ip=0.0.0.0"}], {}, "address"), ([{**ok, "sd-args": '"a'}], {}, "quote"),
                ([ok], {"ttl": -1}, "media.ttl"), ([ok], {"steps": 3}, "media.steps"), ([ok], {"async": 1}, "media.async"),
                ([ok], {"response-format": "file"}, "media.response-format"), ([ok], {"batch": -1}, "media.batch"), ([ok], {"base-url": "x"}, "base-url")):
            with self.subTest(said=said), self.assertRaises(ValueError) as e:
                self.read(*models, **section)
            self.assertIn(said, str(e.exception))
        self.assertEqual(split_args("a 'b c'"), ["a", "b c"])


class RealFfmpeg(unittest.TestCase):
    @unittest.skipIf(Mp4().problem(), "no FFmpeg with libx264")
    def test_a_file_players_take(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "a.avi")
            subprocess.run([Mp4().exe(), "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=65x49:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1",
                            "-c:v", "rawvideo", "-pix_fmt", "bgr24", "-c:a", "pcm_f32le", str(source)], check=True, stdin=subprocess.DEVNULL)
            data = Mp4().convert(source.read_bytes(), "avi", Path(folder, "media"))
            self.assertEqual((data[4:8], data.find(b"moov") < data.find(b"mdat"), b"avc1" in data, b"mp4a" in data), (b"ftyp", True, True, True))
            with self.assertRaises(ConvertError):
                Mp4().convert(b"not a video", "avi", Path(folder, "media"))
            self.assertEqual(list(Path(folder, "media").iterdir()), [])

    def test_what_an_mp4_is_made_of(self):
        every = ["webm", "webp", "avi", "avi_raw"]
        self.assertEqual([source_format(every, 864, 480, 124), source_format(every, 1920, 1088, 362), source_format(every, 0, 0, 56),
                          source_format(["avi", "avi_raw"], 0, 0, 0), source_format(["webp"], 1, 1, 1)],
                         ["avi_raw", "webm", "webm", "avi", None])


class Fields(unittest.TestCase):
    def test_other_programs_names(self):
        for given, name in (("DPM++ 2M", "dpm++2m"), ("dpmpp_2m_sde", "dpm++2m_sde"), ("euler_ancestral", "euler_a"),
                            ("Euler a", "euler_a"), ("DPM++ 2S a", "dpm++2s_a"), ("res_multistep", "res_multistep")):
            self.assertEqual(sampler("s", given), name)
        self.assertEqual((scheduler("s", "Normal"), scheduler("s", "SGM Uniform")), ("discrete", "sgm_uniform"))
        self.assertEqual(sigmas("s", "1.0, 0.5,0"), [1.0, 0.5, 0.0])

    def test_seconds_and_frames(self):
        self.assertEqual(generation("video", {"prompt": "a", "seconds": "2.5"}).seconds, 2.5)
        self.assertEqual(generation("video", {"prompt": "a", "frames": 56, "seconds": 9}).native["video_frames"], 56)
        for bad in ({"seconds": 0}, {"seconds": 601}, {"frames": 0}, {"fps": 0}, {"fps": True}):
            with self.assertRaises(ValueError):
                generation("video", {"prompt": "a", **bad})

    def test_broken_forms(self):
        for kind, body in (("multipart/form-data", b""), ('multipart/form-data; boundary="XX"', b"--XX\r\nno end"),
                           ('multipart/form-data; boundary="XX"', b"--XX\r\n\r\nx\r\n--XX--")):
            with self.assertRaises(ValueError):
                parse_form(kind, body)


class Store(unittest.TestCase):
    def test_names_and_ages(self):
        with tempfile.TemporaryDirectory() as folder:
            store = MediaStore(folder, ttl=60)
            name = store.save(b"x", "png")
            (Path(folder) / "notes.txt").write_text("mine")
            self.assertIsNotNone(store.path(name))
            for bad in ("../notes.txt", "notes.txt", name.upper(), name + ".part"):
                self.assertIsNone(store.path(bad))
            for p in Path(folder).iterdir():
                os.utime(p, (time.time() - 100,) * 2)
            self.assertIsNone(store.path(name))
            store.cleaned = 0.0
            store.clean()
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["notes.txt"])


if __name__ == "__main__":
    unittest.main()
