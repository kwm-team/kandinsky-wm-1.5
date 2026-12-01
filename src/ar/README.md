# AR · Autoregressive video

Generate an autoregressive driving video from a starting image, a caption, and a trajectory. AR uses eight transformer evaluations per chunk. It commits generated latents to a causal key/value cache and rolls that context forward as new poses arrive.

## Install

The reference environment uses Python 3.12.9, PyTorch 2.7.0, CUDA 12.8, and an NVIDIA H100. Install from the repository root using `uv`. Build FlashAttention with the matching CUDA toolkit and a C++ compiler.

```bash
uv sync --locked --python 3.12 --extra hub --extra ucpe-ar --group flash-build
MAX_JOBS=4 uv pip install --no-build-isolation flash-attn==2.7.4.post1
MAX_JOBS=4 FLASH_ATTENTION_DISABLE_BACKWARD=TRUE FLASH_ATTENTION_DISABLE_SM80=TRUE \
  uv pip install --no-build-isolation \
  'git+https://github.com/Dao-AILab/flash-attention.git@7b0bfcc3d1f69786f0c4277c582ad58acdfb297d#subdirectory=hopper'
source .venv/bin/activate
```

Qwen caption encoding uses FlashAttention 2. Install the Hopper extension to use the default `--backend flash3` for the video transformer. [FlashAttention build instructions](https://github.com/Dao-AILab/flash-attention#flashattention-3-beta-release).

## Drive with the keyboard

The keyboard demo opens on Kutuzovsky (P2). The starting image picker shows
the calibrated frame used for the drive. Driving uses the AIJ free-driving
bicycle model at 120 Hz, sampled at 24 fps. The browser demo uses both AR transformers in the
`--realtime` profile: the base model handles steps 1–7 and the GAN-tuned model
handles step 8.

On the GPU host, complete [Install](#install). From the checkout, download the
pinned AR bundle. If the weights require access, sign in with `hf auth login`.

```bash
python scripts/weights.py fetch --repo-id kandinskylab/Kandinsky-WM-1.5-AV \
  --revision 4d0011bb8650201985e51d39b2a1d75240ab37b5 \
  --model ar --output weights
```

The realtime profile uses eight H100s on one host, with seven-way tensor
parallelism on GPUs 0–6 and TurboVAE on GPU 7. It defaults to a calibrated
768×432 center crop and warms up the CUDA graphs before enabling the controls.
For custom camera tracks whose world vertical is known, pass it explicitly,
for example `--world-up 0 0 1` for a Z-up track.

```bash
unset TORCH_COMPILE_DISABLE TORCHDYNAMO_DISABLE
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 \
  torchrun --standalone --nproc-per-node=8 scripts/demo_ar.py --realtime \
  --weights weights/ar
```

The server binds to loopback. For a remote GPU host, open a tunnel on the
machine running your browser.

```bash
ssh -N -L 7860:127.0.0.1:7860 user@gpu-host
```

Open `http://127.0.0.1:7860`. Press **Space** to start or pause, **W** to
accelerate, **S** to brake, **A/D** to steer, and **R** to return to the
starting image. The controls become available when warm-up completes.
The distributed demo allows up to 120 minutes between commands by default.
Set `--idle-timeout-minutes` to change that limit.

The eight-H100 profile delivered 24.00 fps over SSH in a steering test at
768×432 after warm-up, with the final-step GAN enabled. To measure JPEG-ready
generation throughput on your setup, append `--benchmark-chunks 24 --warmup-chunks 12`.
To exercise the browser with a bounded run, append `--frames 384` instead.

Open **Driving sensitivity** for steering response, camera translation and yaw.
The **Advanced** section adjusts maximum curvature and lateral acceleration.
Changes apply at the next generation chunk. **Reset sensitivity** restores
the launch defaults.

Open **Driving prompts** to select any of the [42 AIJ effects](../../examples/ar/prompt-effects/README.md)
and apply it during a drive. You can assign effects to keyboard shortcuts and
edit their action text. Press **7** for Falling tree or **8** for Horse with the
default bindings.

**Random effects** samples the same pool during driving and avoids immediate
repeats. It starts enabled with an eight-second interval. Turn it off for
manual prompts only. Each effect adds its action to the driving caption for
about five seconds of generated video. Press **R** to restart with the
original caption.

For a calibrated start of your own, pass `--image`, `--calibration` and
`--prompt-file` (or `--prompt`). A session launched with `--text-features`
uses its precomputed caption for the whole drive.

Real-time super-resolution can be applied on top of the base AR checkpoint.
Release timing is TBD.

## Run a trajectory

From the repository root, point the runner at the AR weight directory. The example uses the bundled text encoder and TurboVAE for video decoding.

```bash
TORCH_COMPILE_DISABLE=1 python scripts/infer_ar.py \
  --weights weights/ar \
  --image examples/reference.jpg \
  --prompt-file examples/prompt.txt \
  --trajectory examples/rollout.json \
  --seed 42 \
  --deterministic \
  --output outputs/ar.mp4
```

The default attention backend is FlashAttention 3 on Hopper. Use `--backend flash2` or `--backend sdpa` on supported hardware if that extension is unavailable. Use `--decoder hunyuan` to decode with the base VAE. The starting image is encoded independently at one frame with Hunyuan. The output contains generated frames and starts at trajectory frame 1.

The reference comparison used eager execution (`TORCH_COMPILE_DISABLE=1`) and deterministic cuDNN kernels for the VAE (`--deterministic`). For distributed token sharding across two local GPUs, launch the same script with `torchrun --standalone --nproc-per-node=2 scripts/infer_ar.py` and pass the arguments above.

The default command loads `transformer.safetensors` for all eight denoiser evaluations in each chunk. With `--final-gan`, the same transformer handles evaluations one through seven and `final_transformer.safetensors` handles evaluation eight. The primary transformer commits the causal history in either mode.

### Camera coordinates

The standalone JSON trajectory contains `frame_indices` beginning at zero and advancing by one per RGB frame at `fps: 24`. `camera_to_world` contains a 4×4 rigid transform per frame. Camera axes follow OpenCV conventions with +x right, +y down and +z forward. Translation is in metres, expressed in one fixed world frame. Supply the **effective camera poses** for the model, including any motion scaling applied to a captured trajectory.

Set `intrinsics` to one 3×3 calibration matrix or one matrix per frame. Focal lengths and principal point use pixels at the startup image resolution. Set `image_size` to `[width, height]` to enable a calibration size check. Frame zero describes the starting image. The model uses a new pose every four RGB frames. A full chunk generates sixteen frames from four latent planes. The terminal chunk pads its pose window with the final pose when the trajectory ends before all four planes have a sample.

The runtime retains the startup image in the cache while its temporal history rolls forward. At each 120-frame boundary it commits only the visible planes and trims its history. The decoder retains accepted latent overlap across that boundary.

### Weight directory

```text
ar/
  config.json
  transformer.safetensors
  vae/
    config.json
    diffusion_pytorch_model.safetensors
  text/
    config.json
    text_encoder/
    text_encoder_2/
    tokenizer/
  turbo_decoder.pt                     # used by the default TurboVAE decoder
  final_transformer.safetensors        # optional final-step GAN
```

Use `--text-weights` to point to a different copy of these assets or the compatible UCPE bundle. Pass `--text-features` to reuse precomputed features. The Safetensors file contains `tokens` with shape `[L,3584]` for up to 256 tokens and `pooled` with shape `[768]` or `[1,768]`.

## Incremental inference

`ARRuntime` retains causal state across calls to `generate`. Initialize it once with a DiT, a startup latent, a pose and calibration, caption features, and the settings from `load_configuration`. Call

```python
latents = runtime.generate(
    poses, intrinsics, accepted_planes=4, reset_after=False,
)
rgb_frames = decoder.decode(latents, accepted_planes=4)
```

Each call accepts four future camera matrices `[4,4,4]` and four calibration matrices `[4,3,3]`. Provide the number of visible latent planes and whether a scheduled history trim follows this chunk. Keep one runtime and one `OverlapDecoder` for the whole rollout. A separate streaming application can call this API once its next poses are available.
