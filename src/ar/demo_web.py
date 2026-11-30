"""Single-operator keyboard input and paced MJPEG streaming."""

from dataclasses import dataclass
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Condition, Thread
import time


_PAGE = Path(__file__).with_name("demo.html")
_KEYS = frozenset(("forward", "brake", "left", "right"))


@dataclass(frozen=True)
class Input:
    keys: frozenset[str] = frozenset()
    speed_limit: float = 30.
    reset: bool = False


class Browser:
    def __init__(self, host, port, *, width, height, final_gan):
        self.condition = Condition()
        self.running = False
        self.received = 0.0
        self.input = Input()
        self.reset_requested = False
        self.epoch = 0
        self.warming = True
        self.warmup = None
        self.speed = 0.
        self.resolution = [width, height]
        self.final_gan = final_gan
        self.number = 0
        self.frame = None
        self.closed = False
        self.chunks = Queue(maxsize=1)
        browser = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                if self.path != "/keys":
                    self.send_error(404)
                    return
                if self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.send_error(403)
                    return
                self.connection.settimeout(2.0)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 256:
                        raise ValueError()
                    data = json.loads(self.rfile.read(size))
                    keys, running = data["keys"], data["running"]
                    if not isinstance(keys, list) or type(running) is not bool:
                        raise ValueError()
                    reset = data.get("reset", False)
                    limit = data.get("speed_limit", 30)
                    if type(reset) is not bool or type(limit) not in (int, float) or not 20 <= limit <= 200:
                        raise ValueError()
                    browser.update(keys, running, speed_limit=limit, reset=reset)
                except (ValueError, KeyError, TypeError, TimeoutError):
                    self.send_error(400)
                    return
                self.send_response(204)
                self.end_headers()

            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(_PAGE.read_bytes())
                elif self.path == "/status":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        self.wfile.write(json.dumps(browser.status()).encode())
                    except ConnectionError:
                        pass
                elif self.path.partition("?")[0] == "/frame.jpg":
                    with browser.condition:
                        jpeg = browser.frame
                    if jpeg is None:
                        self.send_error(503)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    try:
                        self.wfile.write(jpeg)
                    except ConnectionError:
                        pass
                elif self.path == "/stream":
                    self.stream_frames()
                else:
                    self.send_error(404)

            def stream_frames(self):
                self.connection.settimeout(5.0)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                seen = 0
                try:
                    while True:
                        with browser.condition:
                            browser.condition.wait_for(
                                lambda: browser.closed or (browser.frame is not None and seen != browser.number)
                            )
                            if browser.closed and seen == browser.number:
                                return
                            seen, jpeg = browser.number, browser.frame
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                            + jpeg + b"\r\n"
                        )
                except (TimeoutError, ConnectionError):
                    return

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.player = Thread(target=self.play, daemon=True)

    def __enter__(self):
        self.thread.start()
        self.player.start()
        return self

    def __exit__(self, *_exc_info):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.player.join()

    def update(self, keys, running, *, speed_limit=30., reset=False):
        keys = frozenset(keys)
        if not keys <= _KEYS:
            raise ValueError("Unknown keyboard action")
        with self.condition:
            self.input = Input(keys, speed_limit)
            self.reset_requested |= reset
            self.running = running and not self.reset_requested and not self.warming
            self.received = time.monotonic()
            self.condition.notify_all()

    def status(self):
        with self.condition:
            playing = self.running and time.monotonic() - self.received < .75
            return dict(warming=self.warming, warmup=self.warmup, running=playing,
                        resetting=self.reset_requested, speed=self.speed, frame=self.number,
                        resolution=self.resolution, final_gan=self.final_gan)

    def set_warmup(self, done, total):
        with self.condition:
            self.warmup = [done, total]

    def ready(self):
        with self.condition:
            self.warming = False

    def next_input(self):
        with self.condition:
            self.condition.wait_for(
                lambda: self.reset_requested or (self.running and time.monotonic() - self.received < .75)
            )
            return Input(self.input.keys, self.input.speed_limit, self.reset_requested)

    def publish(self, frame, *, epoch=None):
        with self.condition:
            if epoch is not None and self.epoch != epoch:
                return False
            self.number += 1
            self.frame = frame
            self.condition.notify_all()
            return True

    def new_drive(self, frame):
        with self.condition:
            self.epoch += 1
            self.reset_requested = False
            self.running = False
            self.speed = 0.
            self.publish(frame)

    def set_speed(self, speed):
        with self.condition:
            self.speed = speed

    def enqueue(self, frames):
        while not self.closed:
            try:
                self.chunks.put((self.epoch, frames), timeout=0.2)
                return
            except Full:
                continue

    def drain(self):
        self.chunks.join()

    def play(self):
        next_frame = time.monotonic()
        while not self.closed:
            try:
                epoch, frames = self.chunks.get(timeout=0.2)
            except Empty:
                continue
            try:
                for frame in frames:
                    if self.closed:
                        return
                    now = time.monotonic()
                    time.sleep(max(0.0, next_frame - now))
                    if not self.publish(frame, epoch=epoch):
                        next_frame = time.monotonic()
                        break
                    next_frame = max(now, next_frame) + 1 / 24
            finally:
                self.chunks.task_done()


def encode_jpeg(rgb, quality):
    from PIL import Image

    output = io.BytesIO()
    Image.fromarray(rgb).save(output, format="JPEG", quality=quality)
    return output.getvalue()
