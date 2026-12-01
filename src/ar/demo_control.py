"""Keyboard trajectories, role placement and RGB framing for the AR demo."""

from dataclasses import dataclass
import math
import struct

import numpy as np


@dataclass(frozen=True)
class Layout:
    dit: tuple[int, ...]
    vae: int
    sr: int

    @classmethod
    def resolve(cls, world, *, dit_ranks=None, vae_rank=None, sr_rank=None):
        vae = world - 1 if vae_rank is None else vae_rank
        sr = vae if sr_rank is None else sr_rank
        count = (1 if world == 1 else vae) if dit_ranks is None else dit_ranks
        if not (0 <= vae < world and 0 <= sr < world):
            raise ValueError("VAE and SR rank must be inside the torchrun world")
        if not 1 <= count <= world or (world > 1 and min(vae, sr) < count):
            raise ValueError("DiT ranks must precede the dedicated VAE and SR ranks")
        return cls(tuple(range(count)), vae, sr)


def local_device_index(layout, rank, local_rank, vae_device):
    if rank == layout.vae and vae_device is not None:
        return vae_device
    return local_rank


@dataclass(frozen=True)
class DriveWindow:
    poses: np.ndarray
    accepted_planes: int
    reset_after: bool


@dataclass(frozen=True)
class Vehicle:
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    speed: float = 0.
    steer: float = 0.


@dataclass(frozen=True)
class Motion:
    steering_response: float = 1.
    translation_scale: float = 1.
    rotation_scale: float = 1.
    max_curvature: float = math.tan(.5) / 2.7
    lateral_limit: float = 30.


def bicycle_tick(state, keys, speed_limit, motion=Motion()):
    """Integrate one 120 Hz keyboard-control tick."""
    dt = 1 / 120
    wheelbase = 2.7
    lateral_limit = motion.lateral_limit
    turn = int("left" in keys) - int("right" in keys)
    steer_limit = math.atan(wheelbase * min(motion.max_curvature, lateral_limit / max(state.speed**2, 1e-12)))
    rate = (.7 if turn else .9) * motion.steering_response
    steer = state.steer + float(np.clip(turn * steer_limit - state.steer, -rate * dt, rate * dt))
    if "brake" in keys or state.speed > speed_limit:
        acceleration = -6.
    else:
        acceleration = 2.5 if "forward" in keys else -.25
    curvature = math.tan(steer) / wheelbase
    cap = min(max(speed_limit, state.speed - 6 * dt), math.sqrt(lateral_limit / max(abs(curvature), 1e-12)))
    speed = float(np.clip(state.speed + acceleration * dt, 0, cap))
    moving = min(dt, max(0., (speed - state.speed) / acceleration))
    distance = state.speed * moving + .5 * acceleration * moving**2 + speed * (dt - moving)
    yaw_change = distance * math.tan((state.steer + steer) / 2) / wheelbase
    travel = distance * float(np.sinc(yaw_change / math.tau))
    heading = state.yaw + yaw_change / 2
    return Vehicle(state.x + travel * math.cos(heading), state.y + travel * math.sin(heading),
                   math.remainder(state.yaw + yaw_change, math.tau), speed, steer)


class Drive:
    """Generate camera anchors from the free-driving keyboard profile."""

    def __init__(self, startup_pose, *, reset_frames=120, chunk_planes=4, world_up=None,
                 translation_scale=1., rotation_scale=1.):
        self.pose = np.asarray(startup_pose, dtype=np.float64).copy()
        up = -self.pose[:3, 1].copy() if world_up is None else np.array(world_up, dtype=float)
        if not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
            raise ValueError("World up must be a finite nonzero vector")
        up /= np.linalg.norm(up)
        forward = self.pose[:3, 2] - up * (up @ self.pose[:3, 2])
        if np.linalg.norm(forward) < 1e-6:
            raise ValueError("The camera must face along the driving plane")
        forward /= np.linalg.norm(forward)
        self.basis = np.column_stack((forward, np.cross(up, forward), up))
        self.motion = Motion(translation_scale=translation_scale, rotation_scale=rotation_scale)
        self.origin = self.pose[:3, 3].copy()
        self.reset_frames = reset_frames
        self.chunk_planes = chunk_planes
        self.reset()

    @property
    def speed_kmh(self):
        return 3.6 * self.state.speed

    def reset(self):
        self.state = Vehicle()
        self.frame = 0
        self.position = self.origin.copy()
        self.virtual_position = np.zeros(2)
        self.virtual_yaw = 0.

    def next_window(self, keys, frame_limit=None, *, max_speed_kmh=30., motion=None):
        motion = self.motion if motion is None else motion
        visible = min(
            self.chunk_planes * 4,
            self.reset_frames - self.frame % self.reset_frames,
            frame_limit - self.frame if frame_limit is not None else self.chunk_planes * 4,
        )
        if visible < 4 or visible % 4:
            raise ValueError("The next AR window must contain whole latent planes")
        state = self.state
        position = self.virtual_position.copy()
        yaw = self.virtual_yaw
        poses = []
        for index in range(1, self.chunk_planes * 4 + 1):
            previous = state
            for _ in range(5):
                state = bicycle_tick(state, keys, max_speed_kmh / 3.6, motion)
            turn = math.remainder(state.yaw - previous.yaw, math.tau)
            distance = math.hypot(state.x - previous.x, state.y - previous.y) / np.sinc(turn / math.tau)
            virtual_turn = turn * motion.rotation_scale
            middle = yaw + virtual_turn / 2
            arc = motion.translation_scale * distance * np.sinc(virtual_turn / math.tau)
            position += arc * np.array((math.cos(middle), math.sin(middle)))
            yaw += virtual_turn
            if index == visible:
                self.state = state
                self.virtual_position = position.copy()
                self.virtual_yaw = yaw
                self.position = self.origin + self.basis[:, :2] @ position
            if index % 4 == 0:
                cosine, sine = math.cos(yaw), math.sin(yaw)
                rotation = np.array(((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1)))
                pose = self.pose.copy()
                if yaw:
                    pose[:3, :3] = self.basis @ rotation @ self.basis.T @ self.pose[:3, :3]
                pose[:3, 3] = self.origin + self.basis[:, :2] @ position
                poses.append(pose)
        self.frame += visible
        return DriveWindow(np.stack(poses), visible // 4, self.frame % self.reset_frames == 0)


def resize_intrinsics(intrinsics, source_size, target_size):
    sx, sy = (target / source for source, target in zip(source_size, target_size))
    pixel_resize = np.array(
        ((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)),
        dtype=intrinsics.dtype,
    )
    return pixel_resize @ intrinsics


def center_crop(image, intrinsics, target_size):
    width, height = target_size
    if width > image.width or height > image.height:
        raise ValueError("Crop dimensions cannot exceed the source image")
    left, top = (image.width - width) // 2, (image.height - height) // 2
    pixel_crop = np.array(((1, 0, -left), (0, 1, -top), (0, 0, 1)), dtype=intrinsics.dtype)
    return image.crop((left, top, left + width, top + height)), pixel_crop @ intrinsics


_RGB_HEADER = struct.Struct("!III")


def _read_exact(stream, size, *, allow_eof=False):
    data = bytearray(size)
    view = memoryview(data)
    received = 0
    while received < size:
        count = stream.readinto(view[received:])
        if not count:
            if allow_eof and received == 0:
                return None
            raise EOFError("Incomplete RGB message")
        received += count
    return data


def read_rgb(stream):
    header = _read_exact(stream, _RGB_HEADER.size, allow_eof=True)
    if header is None:
        return None
    frames, height, width = _RGB_HEADER.unpack(header)
    if not (0 < frames <= 64 and 0 < height <= 4320 and 0 < width <= 7680):
        raise ValueError("Invalid RGB message dimensions")
    data = _read_exact(stream, frames * height * width * 3)
    return np.frombuffer(data, dtype=np.uint8).reshape(frames, height, width, 3)


def write_rgb(stream, frames):
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB frames with shape [T,H,W,3]")
    stream.write(_RGB_HEADER.pack(*frames.shape[:3]))
    stream.write(memoryview(np.ascontiguousarray(frames)).cast("B"))
    stream.flush()
