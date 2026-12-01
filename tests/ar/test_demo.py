import io
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import pytest
import torch
from PIL import Image

import ar.parallel as parallel
from ar.demo import dit_worker, parse_args
from ar.demo_control import Drive, Layout, center_crop, local_device_index, read_rgb, resize_intrinsics, write_rgb
from ar.demo_web import Browser
from ar.model import SolverSettings
from ar.parallel import local_caption_routing
from ar.runtime import active_camera_levels
from ar.solver import (
    PiFlowPolicy,
    apply_rollout_coefficients,
    build_solver_segments,
    precompute_rollout_coefficients,
    rollout_policy,
)
from ar.stream import pack


def test_caption_routing_for_a_partial_latent_plane():
    source = {"rf_text_run_frames": torch.tensor([4]), "carla_stream": True}
    # The 6144 visual tokens split over seven ranks give 878 queries on rank 0.
    # That local span can attend to the same caption without dividing by four.
    assert local_caption_routing(source, torch.tensor([0, 35])) == {"carla_stream": True}
    assert "rf_text_run_frames" in source
    with pytest.raises(ValueError, match="one caption"):
        local_caption_routing(source, torch.tensor([0, 35, 70]))


def test_visual_stack_gathers_hidden_state_only_before_output(monkeypatch):
    shapes, gathered = [], []

    class Block(torch.nn.Module):
        def forward(self, x, *_):
            shapes.append(len(x))
            return x + 1

    def native_init(self, *args, **kwargs):
        self.blocks = [Block(), Block(), Block()]
        self.originals = []

    class Shard:
        def __init__(self, _):
            pass

        def bounds(self, total):
            assert total == 7
            return 0, 3, 3

        def gather(self, value, total):
            gathered.append(value.clone())
            return torch.cat((value, value.new_zeros(total - len(value))))

    monkeypatch.setattr(parallel.NativeStream, "__init__", native_init)
    monkeypatch.setattr(parallel, "TokenGroup", Shard)
    stream = parallel.ParallelNativeStream(group=None)
    value = torch.arange(7)
    with torch.inference_mode():
        for block in stream.blocks:
            value = block(value, None, None, None, torch.tensor([0, 7]),
                          torch.tensor([0, 2]), torch.zeros(7), {}, None)

    assert shapes == [3, 3, 3]
    assert len(gathered) == 1
    assert value.tolist() == [3, 4, 5, 0, 0, 0, 0]


def test_roles_allow_one_gpu_and_split_across_three_nodes():
    solo = Layout.resolve(1)
    assert (solo.dit, solo.vae, solo.sr) == ((0,), 0, 0)
    dedicated = Layout.resolve(8)
    assert (dedicated.dit, dedicated.vae, dedicated.sr) == (tuple(range(7)), 7, 7)
    split = Layout.resolve(24, dit_ranks=8, vae_rank=8, sr_rank=16)
    assert (split.dit, split.vae, split.sr) == (tuple(range(8)), 8, 16)
    with pytest.raises(ValueError, match="DiT"):
        Layout.resolve(8, dit_ranks=7, vae_rank=6)
    with pytest.raises(ValueError, match="rank"):
        Layout.resolve(8, sr_rank=8)


def test_vae_process_can_share_a_local_card_with_a_dit_rank():
    dedicated = Layout.resolve(8, dit_ranks=7, vae_rank=7)
    sp8 = Layout.resolve(9, dit_ranks=8, vae_rank=8)
    assert local_device_index(dedicated, 7, 7, None) == 7
    assert local_device_index(sp8, 8, 8, 7) == 7
    assert local_device_index(sp8, 1, 1, 7) == 1
    args = parse_args(["--weights", "ar", "--image", "frame.jpg", "--prompt", "Drive",
                       "--calibration", "drive.json", "--dit-parallel", "sp", "--vae-device", "7"])
    assert (args.dit_parallel, args.vae_device) == ("sp", 7)


def test_drive_stationary_and_right_turn_preserve_opencv_camera_pose():
    drive = Drive(np.eye(4))
    stationary = drive.next_window(set())
    np.testing.assert_array_equal(stationary.poses, np.repeat(np.eye(4)[None], 4, axis=0))
    turn = drive.next_window({"forward", "right"})
    assert turn.poses[-1, 0, 2] > 0
    assert turn.poses[-1, 2, 3] > 0
    for pose in turn.poses:
        np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-9)
        assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)


def test_realtime_profile_selects_dedicated_decoder_and_final_gan():
    args = parse_args(["--realtime", "--weights", "ar", "--image", "frame.jpg",
                       "--prompt", "Drive", "--calibration", "drive.json"])
    assert (args.dit_parallel, args.dit_ranks, args.vae_rank) == ("tp", 7, 7)
    assert args.crop == (768, 432)
    assert args.final_gan and args.dit_graphs and args.compile_dit
    assert args.prime_chunks > 0
    assert args.idle_timeout_minutes == 120


def test_dit_worker_waits_for_browser_commands_on_the_cpu_group(monkeypatch):
    control_group = object()
    commands = iter(((4, 1), (-2, 1), (4, 0), (-3, 0), (4, 0), (-1, 0), (0, 0)))
    events = []

    def broadcast(message, src, *, group):
        assert message.device.type == "cpu" and src == 0
        assert group is control_group
        if message.dtype == torch.float32:
            message.fill_(2)
        else:
            message.zero_()
            message[-2:] = torch.tensor(next(commands))

    def prepare_text(features):
        tokens, pooled = features
        assert tokens.shape == (1, 3584) and pooled.shape == (768,)
        assert tokens.min() == 2 and pooled.min() == 2
        return "edit"

    def generate(poses, intrinsics, accepted, *, reset_after, text=None):
        assert poses.device.type == "cpu" and poses.shape == (4, 4, 4)
        events.append((accepted, reset_after, text))

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    runtime = SimpleNamespace(generate=generate, prepare_text=prepare_text, reset=lambda: events.append("reset"))
    config = SimpleNamespace(solver=SimpleNamespace(chunk_planes=4))
    dit_worker(runtime, config, None, Layout((0, 1), 2, 2), 1, control_group)
    assert events == [(4, True, None), (4, False, "edit"), (4, False, None), "reset"]


def test_browser_restart_invalidates_queued_frames_and_clears_speed():
    with Browser("127.0.0.1", 0, width=768, height=432, final_gan=True) as browser:
        browser.publish(b"opening frame")
        with urlopen(f"http://127.0.0.1:{browser.server.server_port}/frame.jpg", timeout=2) as preview:
            assert preview.headers["Content-Type"] == "image/jpeg"
            assert preview.read() == b"opening frame"
        browser.update(["forward"], True)
        assert browser.status()["warming"] and not browser.status()["running"]
        browser.ready()
        browser.update(["forward"], True, speed_limit=40)
        assert browser.next_input().speed_limit == 40
        browser.set_speed(12.)
        epoch = browser.epoch
        browser.update([], False, reset=True)
        assert browser.next_input().reset
        browser.new_drive(b"opening frame")
        assert not browser.publish(b"old generation", epoch=epoch)
        assert browser.frame == b"opening frame"
        status = browser.status()
        assert status["final_gan"] and status["speed"] == 0
        assert not status["running"] and not status["resetting"]


def test_window_at_reset_commits_only_accepted_motion():
    drive = Drive(np.eye(4), reset_frames=24)
    drive.next_window({"forward"})
    reset = drive.next_window({"forward"})
    assert (reset.accepted_planes, reset.reset_after) == (2, True)
    np.testing.assert_allclose(drive.position, reset.poses[1, :3, 3])
    assert reset.poses[3, 2, 3] > drive.position[2]
    next_window = drive.next_window({"forward"}, frame_limit=28)
    assert (next_window.accepted_planes, next_window.reset_after) == (1, False)


def test_demo_can_align_history_resets_to_full_generation_chunks():
    args = parse_args(["--weights", "ar", "--image", "frame.jpg", "--prompt", "Drive",
                       "--calibration", "drive.json", "--reset-frames", "128"])
    drive = Drive(np.eye(4), reset_frames=args.reset_frames)
    windows = [drive.next_window({"forward"}) for _ in range(8)]
    assert all(window.accepted_planes == 4 for window in windows)
    assert not any(window.reset_after for window in windows[:-1])
    assert windows[-1].reset_after


def test_sr_framing_roundtrips_rgb_and_detects_truncated_data():
    source = np.arange(120, dtype=np.uint8).reshape(2, 4, 5, 3)
    stream = io.BytesIO()
    write_rgb(stream, source)
    payload = stream.getvalue()
    np.testing.assert_array_equal(read_rgb(io.BytesIO(payload)), source)
    assert read_rgb(io.BytesIO()) is None
    with pytest.raises(EOFError, match="RGB"):
        read_rgb(io.BytesIO(payload[:-1]))


def test_intrinsics_follow_pixel_centers_when_downsampling():
    calibration = np.array([[[768, 0, 383.5], [0, 512, 255.5], [0, 0, 1]]], dtype=np.float32)
    resized = resize_intrinsics(calibration, (768, 512), (576, 384))
    np.testing.assert_array_equal(resized[0], [[576, 0, 287.5], [0, 384, 191.5], [0, 0, 1]])


def test_demo_crops_to_16_by_9_without_rescaling_pixels_or_focal_length():
    pixels = np.arange(512 * 768, dtype=np.int32).reshape(512, 768)
    intrinsics = np.array([[[768, 0, 380], [0, 768, 250], [0, 0, 1]]], dtype=np.float32)
    cropped, adjusted = center_crop(Image.fromarray(pixels), intrinsics, (768, 432))
    np.testing.assert_array_equal(cropped, pixels[40:472])
    np.testing.assert_array_equal(adjusted[0], [[768, 0, 380], [0, 768, 210], [0, 0, 1]])
    assert intrinsics[0, 1, 2] == 250
    with pytest.raises(ValueError, match="source image"):
        center_crop(cropped, adjusted, (768, 512))


def test_demo_crop_can_be_selected_without_resizing():
    common = ["--weights", "ar", "--image", "frame.jpg", "--prompt", "Drive", "--calibration", "drive.json"]
    args = parse_args([*common, "--crop", "768", "432"])
    assert args.crop == [768, 432] and args.size is None
    with pytest.raises(SystemExit):
        parse_args([*common, "--crop", "768", "432", "--size", "768", "432"])


def test_linear_rollout_matches_all_eight_reference_solver_segments():
    settings = SolverSettings(8, 8, 4, 8, 10.0, 0.5, 128, 1e-5)
    schedule = build_solver_segments(8, 0.5, 10.0, 1e-5, "cpu")
    coefficients = precompute_rollout_coefficients(schedule, settings)
    rng = torch.Generator().manual_seed(42)
    latent = torch.randn((4, 128), generator=rng)
    grid = torch.randn((4, settings.grid_points, 128), generator=rng)
    for weights, (src, dst, sigma, _, step_size) in zip(coefficients, zip(*schedule)):
        policy = PiFlowPolicy(grid, latent, sigma.expand(4), step_size.expand(4), 10, 1e-5)
        reference, _ = rollout_policy(latent, sigma.expand(4, 1), src.expand(4), dst.expand(4), 128, policy)
        fast = apply_rollout_coefficients(latent, grid, weights)
        torch.testing.assert_close(fast, reference, rtol=3e-6, atol=4e-6)


def test_camera_schedule_retains_boundary_levels_and_skips_uniform_zero_gate():
    sigmas = torch.tensor([1.0, 0.8, 0.6, 0.59, 0.35])
    assert active_camera_levels(sigmas, (0.0, 0.4)) == (True, True, True, False, False)
    assert all(active_camera_levels(sigmas, None))


def test_single_timestep_packing_preserves_inputs_and_labels_optimized_layout():
    captured = []

    def model(*args, **kwargs):
        captured.append((args, kwargs["sparse_params"]))
        return args[0]

    frames = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2, 1)
    inputs = (
        model, frames, torch.tensor([1, 0]), torch.arange(2), torch.tensor([0.8, 0.0]),
        torch.zeros(2, dtype=torch.int32),
        {"text": torch.zeros(2, 1), "pooled": torch.zeros(1), "cu": torch.tensor([0, 2]), "rope": torch.arange(2)},
        {},
    )
    assert torch.equal(pack(*inputs), pack(*inputs, single_timestep=True))
    assert captured[1][1]["carla_single_timestep"]
    assert "rf_text_run_frames" not in captured[1][1]
    assert torch.equal(captured[0][1]["rf_time_idx"]["text"], captured[1][1]["rf_time_idx"]["text"])


def test_default_kutuzovsky_start_keeps_the_calibrated_anchor():
    from ar.trajectory import load_trajectory

    args = parse_args(["--weights", "ar"])
    assert args.kutuzovsky and args.world_up == (0, 0, 1)
    trajectory = load_trajectory(args.calibration, startup_only=True)
    assert trajectory.camera_to_world.shape == (1, 4, 4)
    with Image.open(args.image) as image:
        assert image.size == trajectory.image_size == (768, 512)
    assert args.prompt_file.read_text().strip()


def test_motion_take_effect_on_the_next_camera_window():
    from ar.demo_control import Motion

    drive = Drive(np.eye(4))
    keys = {"forward", "right"}
    with_motion = drive.next_window(keys, motion=Motion(steering_response=3))
    drive.reset()
    default = drive.next_window(keys)
    assert with_motion.poses[-1, 0, 2] > default.poses[-1, 0, 2]
    drive.reset()
    stationary = drive.next_window(keys, motion=Motion(translation_scale=0, rotation_scale=0))
    np.testing.assert_array_equal(stationary.poses, np.repeat(np.eye(4)[None], 4, axis=0))


def test_prompt_latest_wins_counts_generation_and_can_be_cleared():
    from concurrent.futures import Future

    from ar.demo_prompts import EFFECT_FRAMES, Prompt, PromptEffects

    class Worker:
        def submit(self, encode, text):
            future = Future()
            jobs.append((future, encode(text)))
            return future

    jobs = []
    effects = PromptEffects(lambda text: (text,), Worker())
    first = Prompt("First", "first")
    second = Prompt("Second", "second")
    assert effects.advance(first) == (None, None)
    assert effects.advance(second) == (None, None)
    jobs[0][0].set_result(jobs[0][1])
    assert effects.advance(None) == (None, None)
    jobs[1][0].set_result(jobs[1][1])
    assert effects.advance(None) == (("second",), None)
    assert effects.generated(EFFECT_FRAMES) == second
    assert effects.advance(None) == ((), None)
    assert effects.generated(16) is None

    effects.advance(first)
    effects.clear()
    jobs[2][0].set_result(jobs[2][1])
    assert effects.advance(None) == (None, None)


def test_browser_submits_prompt_once_and_rejects_invalid_motion():
    from urllib.error import HTTPError
    from urllib.request import Request
    import json

    with Browser("127.0.0.1", 0, width=768, height=432, final_gan=True, prompts=True) as browser:
        base = f"http://127.0.0.1:{browser.server.server_port}"

        def post(path, values):
            request = Request(base + path, json.dumps(values).encode(), {"Content-Type": "application/json"})
            return urlopen(request, timeout=2)

        with urlopen(base + "/settings", timeout=2) as response:
            settings = json.load(response)
            labels = {row["label"] for row in settings["prompts"]}
            assert len(labels) == 42
            assert {"Falling tree", "Horse", "Lightning strike", "Godzilla"} <= labels
            assert settings["default_bindings"] == {"7": "falling-tree", "8": "horse"}
        with pytest.raises(HTTPError, match="409"):
            post("/prompt", {"label": "Custom", "text": "A boulder rolls into view."})
        browser.ready()
        with pytest.raises(HTTPError, match="400"):
            post("/keys", {"keys": [], "running": True, "motion": {"steering_response": -1}})
        with post("/keys", {"keys": [], "running": True, "motion": {"steering_response": 2}}):
            pass
        with post("/prompt", {"label": "Custom", "text": "A boulder rolls into view."}):
            pass
        controls = browser.next_input()
        assert controls.motion.steering_response == 2
        assert controls.prompt.text == "A boulder rolls into view."
        assert browser.next_input().prompt is None


def test_random_effects_use_the_featured_pool_and_wait_for_manual_playback(monkeypatch):
    import ar.demo_web as web

    started = 100
    monkeypatch.setattr(web, "time", SimpleNamespace(monotonic=lambda: started))
    monkeypatch.setattr(web, "choice", lambda entries: entries[0])
    browser = Browser("127.0.0.1", 0, width=768, height=432, final_gan=True, prompts=True)
    try:
        browser.ready()
        browser.update([], True)
        assert browser.next_random_at == 108
        started = 108
        browser.received = started
        first = browser.next_input().prompt
        assert first.label == "Falling tree"
        browser.resolve_prompt(first)

        browser.queue_prompt("Manual", "An edited action.")
        assert browser.next_random_at == 116
        manual = browser.next_input().prompt
        assert manual.label == "Manual"
        browser.resolve_prompt(manual)
        browser.prompt_active = manual.label
        started = 116
        browser.received = started
        assert browser.next_input().prompt is None
        browser.prompt_active = None
        second = browser.next_input().prompt
        assert second.label == "Volcanic bomb"

        browser.update([], False)
        assert browser.next_random_at is None
        browser.update([], True, random_effects={"enabled": False, "interval": 8})
        assert browser.next_random_at is None
    finally:
        browser.server.server_close()
