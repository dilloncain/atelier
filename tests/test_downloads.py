"""Download manager: resume, verification, duplicates, redirects and safety."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from atelier.events import EventBus
from atelier.models.downloads import DownloadManager
from atelier.models.hashing import HashIndex
from atelier.models.library import ModelLibrary
from tests.helpers import write_safetensors

PAYLOAD = (b"0123456789abcdef" * 65536) * 3  # 3 MiB
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FileServer:
    """Serves PAYLOAD with Range support; /redirect hops to the other loopback name."""

    def __init__(self):
        self.seen_auth: list[tuple[str, str | None]] = []
        self.drop_after: int | None = None
        self.fail_with: int | None = None       # answer every request with this HTTP status
        self.ranges: list[str | None] = []
        srv = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                srv.seen_auth.append((self.path, self.headers.get("Authorization")))
                srv.ranges.append(self.headers.get("Range"))
                rng = self.headers.get("Range")
                past_end = rng and int(rng.split("=")[1].split("-")[0]) >= len(PAYLOAD)
                if srv.fail_with or past_end:
                    self.send_response(srv.fail_with or 416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path.startswith("/redirect"):
                    self.send_response(307)
                    self.send_header("Location", f"http://localhost:{srv.port}/file/model.safetensors")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path.startswith("/cd"):
                    name_header = 'attachment; filename="named-by-server.safetensors"'
                else:
                    name_header = None
                data = PAYLOAD
                start = 0
                rng = self.headers.get("Range")
                if rng:
                    start = int(rng.split("=")[1].split("-")[0])
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                body = data[start:]
                self.send_header("Content-Length", str(len(body)))
                if name_header:
                    self.send_header("Content-Disposition", name_header)
                self.end_headers()
                if srv.drop_after is not None and not rng:
                    self.wfile.write(body[:srv.drop_after])
                    srv.drop_after = None
                    self.close_connection = True
                    self.connection.shutdown(2)
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Settings:
    allow_pickle_downloads = False
    download_previews = False
    max_parallel_downloads = 2


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.models = self.tmp / "models"
        self.models.mkdir()
        self.bus = EventBus()
        self.hashes = HashIndex(self.tmp / "hashes.json", self.bus)
        self.hashes.start()
        self.library = ModelLibrary(lambda: self.models, self.hashes, self.bus, self.tmp / "info.json")
        self.tokens = {"civitai": "SECRET-TOKEN"}
        self.mgr = DownloadManager(library=self.library, hashes=self.hashes, bus=self.bus,
                                   token_for=lambda s: self.tokens.get(s), history_file=self.tmp / "dl.json",
                                   settings=lambda: Settings)
        self.mgr.allow_insecure_localhost = True
        self.mgr.start()
        self.server = FileServer()

    def tearDown(self):
        self.mgr.stop()
        self.hashes.stop()
        self.server.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def wait(self, job, timeout=15):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if job.state in ("done", "duplicate", "error", "cancelled"):
                return job
            time.sleep(0.02)
        self.fail(f"download stuck in {job.state}: {job.message}")

    def test_download_and_verify(self):
        job = self.mgr.enqueue_url(self.server.url("/file/a.safetensors"), kind="loras",
                                   filename="a.safetensors", expected_sha256=PAYLOAD_SHA)
        self.wait(job)
        self.assertEqual(job.state, "done", job.error)
        final = Path(job.final_path)
        self.assertEqual(final.read_bytes(), PAYLOAD)
        self.assertEqual(self.hashes.get(final), PAYLOAD_SHA)
        self.assertFalse(final.with_name("a.safetensors.part").exists())

    def test_checksum_mismatch_is_an_error(self):
        job = self.mgr.enqueue_url(self.server.url("/file/b.safetensors"), kind="loras",
                                   filename="b.safetensors", expected_sha256="0" * 64)
        self.wait(job)
        self.assertEqual(job.state, "error")
        self.assertIn("Checksum", job.error)
        self.assertFalse((self.models / "loras" / "b.safetensors").exists())

    def test_exact_duplicate_detected_before_and_after(self):
        first = self.wait(self.mgr.enqueue_url(self.server.url("/file/c.safetensors"), kind="loras",
                                               filename="c.safetensors", expected_sha256=PAYLOAD_SHA))
        self.assertEqual(first.state, "done")
        # before: Civitai told us the hash
        again = self.wait(self.mgr.enqueue_url(self.server.url("/file/c2.safetensors"), kind="loras",
                                               filename="other-name.safetensors", expected_sha256=PAYLOAD_SHA))
        self.assertEqual(again.state, "duplicate")
        # after: hash unknown up front, detected once downloaded
        blind = self.wait(self.mgr.enqueue_url(self.server.url("/file/c3.safetensors"), kind="checkpoints",
                                               filename="blind.safetensors"))
        self.assertEqual(blind.state, "duplicate")
        self.assertFalse((self.models / "checkpoints" / "blind.safetensors").exists())

    def test_same_size_different_content_is_not_a_duplicate(self):
        other = self.models / "loras" / "same-size-but-different.safetensors"
        other.parent.mkdir(parents=True, exist_ok=True)
        other.write_bytes(b"x" * len(PAYLOAD))
        self.hashes.hash_now(other, timeout=10)
        job = self.wait(self.mgr.enqueue_url(self.server.url("/file/d.safetensors"), kind="loras",
                                             filename="d.safetensors"))
        self.assertEqual(job.state, "done")

    def test_resume_after_connection_drop(self):
        self.server.drop_after = 1024 * 1024
        job = self.wait(self.mgr.enqueue_url(self.server.url("/file/e.safetensors"), kind="loras",
                                             filename="e.safetensors", expected_sha256=PAYLOAD_SHA), timeout=30)
        self.assertEqual(job.state, "done", job.error)
        self.assertGreaterEqual(job.attempts, 2)
        ranged = [p for p, _ in self.server.seen_auth if p.startswith("/file/e")]
        self.assertGreaterEqual(len(ranged), 2)

    def part(self, name):
        p = self.library.kind_dir("loras") / f"{name}.part"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def test_complete_part_is_checked_and_kept(self):
        self.part("a.safetensors").write_bytes(PAYLOAD)      # Atelier closed while checking the file
        job = self.wait(self.mgr.enqueue_url(self.server.url("/a"), kind="loras", filename="a.safetensors",
                                             expected_sha256=PAYLOAD_SHA))
        self.assertEqual((job.state, job.attempts), ("done", 1), job.error)
        self.assertEqual(Path(job.final_path).read_bytes(), PAYLOAD)

    def test_forced_download_continues_a_part_from_before_a_restart(self):
        copy = self.library.kind_dir("loras") / "renamed.safetensors"
        self.part("a.safetensors").write_bytes(PAYLOAD[:1000])
        copy.write_bytes(PAYLOAD)
        self.hashes.put(copy, PAYLOAD_SHA)
        job = self.wait(self.mgr.enqueue_url(self.server.url("/a"), kind="loras", filename="a.safetensors",
                                             expected_sha256=PAYLOAD_SHA, force=True))
        self.assertEqual((job.state, Path(job.final_path).name), ("done", "a.safetensors"), job.error)
        self.assertEqual(self.server.ranges, ["bytes=1000-"])
        self.assertEqual(Path(job.final_path).read_bytes(), PAYLOAD)

    def test_part_that_is_too_long_starts_again(self):
        self.part("a.safetensors").write_bytes(b"x" * (len(PAYLOAD) + 5))
        job = self.wait(self.mgr.enqueue_url(self.server.url("/a"), kind="loras", filename="a.safetensors",
                                             expected_sha256=PAYLOAD_SHA))
        self.assertEqual(job.state, "done", job.error)

    def test_someone_elses_part_is_not_continued_without_a_checksum(self):
        self.part("a.safetensors").write_bytes(b"another model")
        job = self.wait(self.mgr.enqueue_url(self.server.url("/a"), kind="loras", filename="a.safetensors"))
        self.assertEqual(job.state, "done", job.error)
        self.assertEqual(Path(job.final_path).read_bytes(), PAYLOAD)

    def test_same_name_at_the_same_time_gets_its_own_file(self):
        self.server.fail_with = 503                          # keeps the first one busy retrying
        a = self.mgr.enqueue_url(self.server.url("/a"), kind="loras", filename="model.safetensors")
        b = self.mgr.enqueue_url(self.server.url("/b"), kind="loras", filename="model.safetensors")
        self.assertEqual((a.filename, b.filename), ("model.safetensors", "model_2.safetensors"))

    def test_cancel_ends_the_wait_before_a_retry_at_once(self):
        self.server.fail_with = 503
        job = self.mgr.enqueue_url(self.server.url("/a"), kind="loras", filename="a.safetensors")
        deadline = time.time() + 5
        while "retrying" not in (job.message or "") and time.time() < deadline:
            time.sleep(0.01)
        self.mgr.cancel(job.id)
        self.wait(job, timeout=1)
        self.assertEqual((job.state, job.error), ("cancelled", None))
        self.server.fail_with = None                         # and Retry starts with a fresh set of attempts
        self.mgr.retry(job.id)
        self.wait(job)
        self.assertEqual((job.state, job.attempts), ("done", 1))

    def test_unexpected_error_does_not_end_the_worker(self):
        real = self.mgr._download
        self.mgr._download = lambda job: {}["boom"]
        with self.assertLogs("atelier.models.downloads", "ERROR"):
            jobs = [self.wait(self.mgr.enqueue_url(self.server.url(f"/{i}"), kind="loras", filename=f"{i}.safetensors"))
                    for i in range(3)]
        self.assertEqual({j.state for j in jobs}, {"error"})
        self.mgr._download = real
        self.assertEqual(self.wait(self.mgr.enqueue_url(self.server.url("/ok"), kind="loras",
                                                        filename="ok.safetensors")).state, "done")

    def test_authorization_not_forwarded_to_other_host(self):
        job = self.wait(self.mgr.enqueue_url(self.server.url("/redirect"), kind="loras",
                                             filename="r.safetensors", source="civitai"))
        self.assertEqual(job.state, "done", job.error)
        first, second = self.server.seen_auth[-2], self.server.seen_auth[-1]
        self.assertEqual(first[1], "Bearer SECRET-TOKEN")
        self.assertIsNone(second[1])

    def test_filename_from_content_disposition(self):
        job = self.wait(self.mgr.enqueue_url(self.server.url("/cd"), kind="loras"))
        self.assertEqual(job.state, "done", job.error)
        self.assertEqual(Path(job.final_path).name, "named-by-server.safetensors")

    def test_pickle_refused_unless_trusted(self):
        with self.assertRaises(ValueError):
            self.mgr.enqueue_url(self.server.url("/file/x.ckpt"), kind="checkpoints", filename="x.ckpt")
        job = self.mgr.enqueue_url(self.server.url("/file/x.pth"), kind="vae_approx", filename="x.pth", trusted=True)
        self.wait(job)
        self.assertEqual(job.state, "done")

    def test_plain_http_rejected_in_production(self):
        self.mgr.allow_insecure_localhost = False
        with self.assertRaises(ValueError):
            self.mgr.enqueue_url("http://example.com/a.safetensors", kind="loras")

    def test_diffusion_only_file_moved_out_of_checkpoints(self):
        src = self.tmp / "dit.safetensors"
        write_safetensors(src, {"cap_embedder.1.weight": ("BF16", [3840, 2560]),
                                "noise_refiner.0.attention.k_norm.weight": ("BF16", [128])}, payload=b"z" * 64)
        data = src.read_bytes()
        srv = self.server

        class OneFile(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), OneFile)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            job = self.wait(self.mgr.enqueue_url(f"http://127.0.0.1:{httpd.server_address[1]}/z.safetensors",
                                                 kind="checkpoints", filename="z.safetensors"))
            self.assertEqual(job.state, "done", job.error)
            self.assertIn("diffusion_models", job.final_path)
        finally:
            httpd.shutdown()
            httpd.server_close()
        del srv


if __name__ == "__main__":
    unittest.main()
