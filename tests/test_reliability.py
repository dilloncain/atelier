"""Things that used to get stuck: stopping queued images, missed events, files changed outside Atelier."""

from __future__ import annotations

import json
import random
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from atelier import prompts
from atelier.comfy.client import ComfyError
from atelier.comfy.ws import WebSocketClient
from atelier.util import Debouncer, read_json
from tests.helpers import Env
from tests.mock_comfy import make_png
from tests.test_integration import wait_for

SDXL = {"model": "wai-illustrious-SDXL.safetensors", "positive": "a cat", "steps": 20, "width": 512, "height": 512}
FINAL = ("done", "error", "interrupted", "lost")


class QueueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Env(step_delay=0.02)
        cls.env.wait_online()

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def generate(self, count=1, **kw):
        st, data = self.env.post("/api/generate", {"request": SDXL, "count": count, **kw})
        self.assertEqual(st, 200, data)
        return data

    def ids(self, count):
        return [j["id"] for j in self.generate(count)["jobs"]]

    def state(self, job_id):
        return self.env.app.jobs.get(job_id).state

    def wait_all(self, ids):
        wait_for(lambda: all(self.state(i) in FINAL for i in ids), 15)
        return [self.state(i) for i in ids]

    def test_stopping_a_batch_one_by_one_leaves_nothing_behind(self):
        for count, pause in ((4, 0.0), (8, 0.0), (8, 0.03)):
            with self.subTest(count=count, pause=pause):
                ids = self.ids(count)
                for i in ids:
                    st, _ = self.env.post(f"/api/jobs/{i}/cancel")
                    self.assertEqual(st, 200)
                    time.sleep(pause)
                self.assertEqual(set(self.wait_all(ids)), {"interrupted"})
                wait_for(lambda: not self.env.mock.queue and not self.env.mock.running)
        self.assertEqual(self.wait_all(self.ids(1)), ["done"])           # and it still generates

    def test_stop_that_arrives_as_the_job_starts(self):
        """ComfyUI ignores both requests when the job moves from waiting to running between them."""
        self.env.mock.step_delay = 0.4                  # long enough for Atelier's next look at the queue
        self.addCleanup(setattr, self.env.mock, "step_delay", 0.02)
        a, b = self.ids(2)
        client, real = self.env.app.comfy, self.env.app.comfy.interrupt
        missed = []

        def first_one_misses(prompt_id=None):
            if missed:
                return real(prompt_id)
            missed.append(prompt_id)

        with mock.patch.object(client, "interrupt", first_one_misses):
            wait_for(lambda: self.state(a) == "running")
            self.env.post(f"/api/jobs/{a}/cancel")
            self.assertTrue(missed)
            self.assertEqual(self.wait_all([a]), ["interrupted"])
        self.env.mock.step_delay = 0.02
        self.assertEqual(self.wait_all([b]), ["done"])

    def test_queue_cleared_somewhere_else(self):
        ids = self.ids(4)
        with self.env.mock.lock:
            gone, self.env.mock.queue = list(self.env.mock.queue), []
        states = dict(zip(ids, self.wait_all(ids), strict=True))
        self.assertTrue(gone)
        self.assertEqual({states[i] for i in gone}, {"lost"})

    def test_missed_messages_are_caught_up(self):
        with mock.patch.object(self.env.app.monitor, "_on_message", lambda msg: None):
            self.assertEqual(self.wait_all(self.ids(2)), ["done", "done"])

    def test_finished_job_never_comes_back(self):
        i = self.ids(1)[0]
        self.wait_all([i])
        self.env.app.jobs.on_execution_start(i)
        self.assertEqual(self.state(i), "done")

    def test_new_page_hears_about_every_waiting_job(self):
        ids = self.ids(40)
        st, data = self.env.get("/api/state")
        self.assertLessEqual(set(ids), {j["id"] for j in data["jobs"]})
        self.env.post("/api/jobs/cancel-all")
        self.wait_all(ids)

    def test_bad_variant_queues_nothing(self):
        before = len(self.env.mock.submitted)
        for bad in ({"steps": 5, "nonsense": 1}, {"sampler": "no_such_sampler"}):
            st, data = self.env.post("/api/generate", {"request": SDXL, "variants": [
                {"label": {"x": 1}, "overrides": {"steps": 4}}, {"label": {"x": 2}, "overrides": bad}]})
            self.assertEqual(st, 400, data)
        self.assertEqual(len(self.env.mock.submitted), before)

    def test_grid_stops_when_comfyui_does(self):
        real, calls = self.env.app.comfy.submit, []

        def second_fails(*a, **kw):
            calls.append(1)
            if len(calls) == 2:
                raise ComfyError("ComfyUI is busy")
            return real(*a, **kw)

        with mock.patch.object(self.env.app.comfy, "submit", second_fails):
            data = self.generate(variants=[{"label": {"x": s}, "overrides": {"steps": s}} for s in (2, 3, 4)])
        self.assertEqual((len(data["jobs"]), len(calls)), (1, 2))
        self.assertTrue(any("Stopped after 1" in n for n in data["notes"]), data["notes"])
        self.wait_all([data["jobs"][0]["id"]])

    def test_files_deleted_and_added_outside_atelier(self):
        gallery = self.env.app.gallery
        folder = self.env.comfy_root / "output" / "watch"
        make_png(folder / "a.png")
        make_png(folder / "b.png")
        gallery.check_folder()
        seen = []
        with mock.patch.object(gallery.bus, "publish", lambda kind, data=None, **kw: seen.append((kind, data))):
            (folder / "a.png").unlink()
            gallery.check_folder()
            make_png(folder / "c.png")
            gallery.check_folder()
            gallery.check_folder()
        self.assertEqual(seen, [("gallery_removed", {"ids": ["watch/a.png"]}), ("gallery_added", {"count": 1})])

    def test_description_taken_out_of_the_queue(self):
        from atelier.describe import DescribeError
        client = SimpleNamespace(submit=lambda *a, **k: {"prompt_id": "p"}, history=lambda pid: None,
                                 queue=lambda: {"queue_running": [], "queue_pending": []})
        with mock.patch.object(self.env.app, "comfy", client), mock.patch("atelier.describe.time.sleep"), \
                self.assertRaises(DescribeError) as ctx:
            self.env.app.describer.describe(None, model="m", instruction="x")
        self.assertEqual(ctx.exception.code, "cancelled")

    def test_texture_cancel_while_tiles_are_cut(self):
        from atelier.texture import TextureRun
        tex = self.env.app.texture
        run = TextureRun(id="r1", kind="pass", source="s", params={"seed": 1}, tile=512, overlap=0, tiles=[[1, 0, 0]])
        tex.run = run
        with mock.patch.object(tex, "worker", lambda *a, **k: tex.cancel()), \
                mock.patch.object(tex, "_submit") as submit:
            tex._queue_pass(run, {"work": "w"}, "sdxl")
        submit.assert_not_called()
        self.assertEqual(run.state, "cancelled")

    def test_rename_only_the_capitals(self):
        st, data = self.env.post("/api/models/rename", {"kind": "loras", "name": "sd15-style.safetensors",
                                                        "new_name": "SD15-Style.safetensors"})
        self.assertEqual(st, 200, data)
        self.assertIn("SD15-Style.safetensors", [p.name for p in (self.env.comfy_root / "models" / "loras").iterdir()])


class PromptTest(unittest.TestCase):
    def test_missing_wildcard_does_not_stop_the_others(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "animal.txt").write_text("fox\n")
            notes = []
            out = prompts.resolve_random("__nope__, __animal__, __animal__", random.Random(1), Path(d), {}, notes)
        self.assertEqual(out, "__nope__, fox, fox")
        self.assertEqual(notes, ["Wildcard __nope__ not found"])

    def test_asking_for_more_options_than_there_are(self):
        for text in ("{5$$a|b}", "{3-$$a|b}", "{4-9$$a|b}"):
            out = prompts.resolve_random(text, random.Random(1))
            self.assertEqual(sorted(out.split(", ")), ["a", "b"], text)
        self.assertIn(prompts.resolve_random("{0-1$$a|b}", random.Random(1)), ("", "a", "b"))


class FileTest(unittest.TestCase):
    def test_locked_file_is_read_again_not_set_aside(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "settings.json"
            p.write_text(json.dumps({"a": 1}))
            real, calls = open, []

            def locked_twice(*a, **kw):
                calls.append(1)
                if len(calls) < 3:
                    raise PermissionError("in use")
                return real(*a, **kw)

            with mock.patch("builtins.open", locked_twice):
                self.assertEqual(read_json(p), {"a": 1})
            self.assertTrue(p.exists())

    def test_an_older_save_never_finishes_last(self):
        value, written, active, overlap = [1], [], [], []

        def save():
            overlap.append(len(active))
            active.append(1)
            v = value[0]
            time.sleep(0.05)
            written.append(v)
            active.pop()

        d = Debouncer(save, delay=60)
        first = threading.Thread(target=d._run)
        first.start()
        time.sleep(0.01)
        value[0] = 2
        d.trigger()
        d.flush()
        first.join()
        self.assertEqual((written, max(overlap)), ([1, 2], 0))


class SlowSocketTest(unittest.TestCase):
    def test_message_that_arrives_in_two_halves(self):
        a, b = socket.socketpair()
        a.settimeout(0.1)
        ws = WebSocketClient("127.0.0.1", 1)
        ws.sock = a
        frame = b"\x81\x05hello"
        b.sendall(frame[:4])
        threading.Timer(0.25, b.sendall, (frame[4:],)).start()
        self.assertEqual(ws.recv()[1], b"hello")
        a.close()
        b.close()


if __name__ == "__main__":
    unittest.main()
