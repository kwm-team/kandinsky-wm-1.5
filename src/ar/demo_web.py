"""Single-operator keyboard input and paced MJPEG streaming."""

from dataclasses import dataclass, replace
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, Full, Queue
from random import choice
from threading import Condition, Thread
import time

from .demo_control import Motion
from .demo_prompts import (
    DEFAULT_BINDINGS,
    MAX_PROMPT_LENGTH,
    MAX_RANDOM_INTERVAL,
    MIN_RANDOM_INTERVAL,
    PRESETS,
    RANDOM_INTERVAL,
    Prompt,
)


_PAGE = Path(__file__).with_name("demo.html")
_KEYS = frozenset(("forward", "brake", "left", "right"))
_MOTION = {
    "steering_response": ("Steering response", .25, 3., .05),
    "translation_scale": ("Camera translation", 0., 2., .01),
    "rotation_scale": ("Camera yaw", 0., 4., .01),
    "max_curvature": ("Maximum curvature (1/m)", .05, .60, .001),
    "lateral_limit": ("Lateral acceleration (m/s²)", 1., 50., .5),
}


def motion_settings(values, defaults):
    if not isinstance(values, dict) or values.keys() - _MOTION.keys():
        raise ValueError("Unknown motion setting")
    for name, value in values.items():
        _, low, high, _ = _MOTION[name]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError("Invalid motion setting")
    return replace(defaults, **values)


@dataclass(frozen=True)
class Input:
    keys: frozenset[str] = frozenset()
    speed_limit: float = 30.
    reset: bool = False
    motion: Motion = Motion()
    prompt: Prompt | None = None


class Browser:
    def __init__(self, host, port, *, width, height, final_gan, motion=Motion(),
                 start_label="Launch image", prompts=False):
        self.condition = Condition()
        self.running = False
        self.received = 0.0
        self.input = Input(motion=motion)
        self.defaults = motion
        self.start_label = start_label
        self.prompts = prompts
        self.prompt_pending = None
        self.prompt_active = None
        self.prompt_error = None
        self.random_enabled = prompts
        self.random_interval = RANDOM_INTERVAL
        self.next_random_at = None
        self.last_random_id = None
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
                if self.path not in ("/keys", "/prompt"):
                    self.send_error(404)
                    return
                if self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.send_error(403)
                    return
                self.connection.settimeout(2.0)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8192:
                        raise ValueError()
                    data = json.loads(self.rfile.read(size))
                    if self.path == "/prompt":
                        if not browser.queue_prompt(data["label"], data["text"]):
                            self.send_error(409)
                            return
                    else:
                        keys, running = data["keys"], data["running"]
                        if not isinstance(keys, list) or type(running) is not bool:
                            raise ValueError()
                        reset = data.get("reset", False)
                        limit = data.get("speed_limit", 30)
                        if type(reset) is not bool or type(limit) not in (int, float) or not 20 <= limit <= 200:
                            raise ValueError()
                        browser.update(keys, running, speed_limit=limit, reset=reset,
                                       motion=data.get("motion", {}), random_effects=data.get("random_effects"))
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
                elif self.path in ("/status", "/settings"):
                    data = browser.status() if self.path == "/status" else browser.settings()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        self.wfile.write(json.dumps(data).encode())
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

    def update(self, keys, running, *, speed_limit=30., reset=False, motion=None, random_effects=None):
        keys = frozenset(keys)
        if not keys <= _KEYS:
            raise ValueError("Unknown keyboard action")
        motion = motion_settings(motion, self.defaults) if motion is not None else self.defaults
        if random_effects is not None:
            if not isinstance(random_effects, dict):
                raise ValueError("Invalid random settings")
            enabled, interval = random_effects.get("enabled"), random_effects.get("interval")
            if (type(enabled) is not bool or type(interval) is not int
                    or not MIN_RANDOM_INTERVAL <= interval <= MAX_RANDOM_INTERVAL):
                raise ValueError("Invalid random settings")
        with self.condition:
            now = time.monotonic()
            was_playing = self.running and now - self.received < .75
            changed = False
            if random_effects is not None:
                enabled = self.prompts and enabled
                changed = (enabled, interval) != (self.random_enabled, self.random_interval)
                self.random_enabled, self.random_interval = enabled, interval
            self.input = replace(self.input, keys=keys, speed_limit=speed_limit, motion=motion,
                                 prompt=None if reset else self.input.prompt)
            self.reset_requested |= reset
            self.running = running and not self.reset_requested and not self.warming
            if not self.running or not self.random_enabled:
                self.next_random_at = None
            elif not was_playing or changed:
                self.next_random_at = now + self.random_interval
            self.received = now
            self.condition.notify_all()

    def status(self):
        with self.condition:
            playing = self.running and time.monotonic() - self.received < .75
            return dict(warming=self.warming, warmup=self.warmup, running=playing,
                        resetting=self.reset_requested, speed=self.speed, frame=self.number,
                        resolution=self.resolution, final_gan=self.final_gan,
                        prompt_pending=self.prompt_pending.label if self.prompt_pending else None,
                        prompt_active=self.prompt_active, prompt_error=self.prompt_error)

    def settings(self):
        return dict(
            start=self.start_label,
            prompts=PRESETS if self.prompts else [],
            prompt_max_length=MAX_PROMPT_LENGTH,
            default_bindings=DEFAULT_BINDINGS,
            random_effects=dict(enabled=self.prompts, interval=RANDOM_INTERVAL,
                                min=MIN_RANDOM_INTERVAL, max=MAX_RANDOM_INTERVAL),
            motion=[dict(name=name, label=label, min=low, max=high, step=step,
                         default=getattr(self.defaults, name))
                    for name, (label, low, high, step) in _MOTION.items()],
        )

    def queue_prompt(self, label, text):
        if not isinstance(label, str) or not isinstance(text, str):
            raise ValueError("Invalid prompt")
        label, text = label.strip(), text.strip()
        if not 1 <= len(label) <= 48 or not 1 <= len(text) <= MAX_PROMPT_LENGTH:
            raise ValueError("Invalid prompt length")
        with self.condition:
            if not self.prompts or not self.running or time.monotonic() - self.received >= .75:
                return False
            self.set_prompt(Prompt(label, text), time.monotonic())
            return True

    def set_prompt(self, request, now):
        # Call with the condition held so resets and manual edits are ordered.
        self.input = replace(self.input, prompt=request)
        self.prompt_pending = request
        self.prompt_error = None
        if self.random_enabled:
            self.next_random_at = now + self.random_interval

    def resolve_prompt(self, request, *, failed=False):
        with self.condition:
            if self.prompt_pending is request:
                self.prompt_pending = None
                if failed:
                    self.prompt_error = "Could not encode the prompt"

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
            now = time.monotonic()
            if (not self.reset_requested and self.next_random_at is not None
                    and now >= self.next_random_at and not (self.prompt_pending or self.prompt_active)):
                preset = choice([preset for preset in PRESETS if preset["id"] != self.last_random_id])
                self.last_random_id = preset["id"]
                self.set_prompt(Prompt(preset["label"], preset["text"]), now)
            controls = replace(self.input, reset=self.reset_requested)
            self.input = replace(self.input, prompt=None)
            return controls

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
            self.prompt_pending = self.prompt_active = self.prompt_error = None
            self.next_random_at = None
            self.publish(frame)

    def set_speed(self, speed):
        with self.condition:
            self.speed = speed

    def enqueue(self, frames, prompt=None):
        while not self.closed:
            try:
                self.chunks.put((self.epoch, frames, prompt), timeout=0.2)
                return
            except Full:
                continue

    def drain(self):
        self.chunks.join()

    def play(self):
        next_frame = time.monotonic()
        while not self.closed:
            try:
                epoch, frames, prompt = self.chunks.get(timeout=0.2)
            except Empty:
                continue
            try:
                for frame in frames:
                    if self.closed:
                        return
                    now = time.monotonic()
                    time.sleep(max(0.0, next_frame - now))
                    with self.condition:
                        if not self.publish(frame, epoch=epoch):
                            next_frame = time.monotonic()
                            break
                        self.prompt_active = prompt.label if prompt else None
                        if prompt is not None:
                            self.resolve_prompt(prompt)
                    next_frame = max(now, next_frame) + 1 / 24
            finally:
                self.chunks.task_done()


def encode_jpeg(rgb, quality):
    from PIL import Image

    output = io.BytesIO()
    Image.fromarray(rgb).save(output, format="JPEG", quality=quality)
    return output.getvalue()
