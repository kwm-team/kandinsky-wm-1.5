<div align="center">

<img src="assets/logo.png" width="760" alt="Kandinsky WM 1.5" />

# Kandinsky WM 1.5 · Autonomous Driving

<a href="https://kandinskylab.ai/"><img alt="KandinskyLab" src="https://img.shields.io/badge/KandinskyLab-76E0B7?style=for-the-badge"></a>
<a href="https://huggingface.co/kandinskylab/Kandinsky-WM-1.5-AV"><img alt="HF Model" src="https://img.shields.io/badge/HF%20Model-FFD21E?style=for-the-badge"></a>
<a href="https://habr.com/ru/companies/sberbank/articles/1110862"><img alt="Habr article" src="https://img.shields.io/badge/Habr%20article-D9622B?style=for-the-badge"></a>

</div>


## Overview

Kandinsky WM (World Model) 1.5 is a family of video generation models for autonomous driving. It adapts the pretrained video backbone of Kandinsky 6.0 Video Lite to road scenes, using a latent video diffusion transformer, a HunyuanVideo VAE and Qwen and CLIP text encoders. The models generate synthetic driving footage for Physical AI research, with an emphasis on plausible vehicle motion, road geometry and interactions in both routine and rare scenarios. [Kandinsky 6.0 Video technical report](https://arxiv.org/abs/2610.05608)

Base AV was adapted on five-second clips of traffic, manoeuvres and collisions across different roads, weather and lighting. Its training uses flow matching, followed by fine-tuning with partial correction of the predicted denoising direction and merging of specialised models. The checkpoint supports an image or video prefix and can assign different prompts to different time windows.

The release also includes explicit camera control, autoregressive continuation and generation between two reference frames. The short-clip models target approximately five seconds at 768×512 and 24 fps. AR extends a scene in successive 16-frame windows and accepts camera poses from either a trajectory file or the keyboard demo.

## Model Zoo

The four checkpoints are stored in one Hugging Face repository. Each has its own inference configuration and assets. The GitHub quickstarts run each checkpoint with its native pipeline.

| Checkpoint | Generation mode | Quickstart |
| --- | --- | --- |
| [**Base AV**](https://huggingface.co/kandinskylab/Kandinsky-WM-1.5-AV/tree/31d256c33787729408a534d03b89d79f0254f09a/base-av) | Image-to-video and video continuation with text or timed prompts | [Base AV](src/base_av/README.md) |
| [**UCPE**](https://huggingface.co/kandinskylab/Kandinsky-WM-1.5-AV/tree/31d256c33787729408a534d03b89d79f0254f09a/ucpe) | Text, image or video conditioning with a calibrated camera trajectory | [UCPE](src/ucpe/README.md) |
| [**AR**](https://huggingface.co/kandinskylab/Kandinsky-WM-1.5-AV/tree/4d0011bb8650201985e51d39b2a1d75240ab37b5/ar) | Autoregressive continuation with a calibrated camera trajectory or live steering | [AR](src/ar/README.md) · [Keyboard demo](src/ar/README.md#drive-with-the-keyboard) |
| [**Multireference**](https://huggingface.co/kandinskylab/Kandinsky-WM-1.5-AV/tree/c08a59a195b45fc2d3dea4c025e7175e78cd54a7/multireference) | Multireference generation along a calibrated camera path | [Multireference](src/multireference/README.md) |

[Example inputs and coordinate conventions](examples/README.md)

## Examples

### Base AV

Each example includes its conditioning frame and generation prompt.

<table width="100%">
  <thead>
    <tr>
      <th width="50%">Intersection collision</th>
      <th width="50%">Driving in rain at night</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/intersection-collision.mp4"><img src="examples/base-av/intersection-collision/preview.webp" alt="Intersection collision" width="480"></a></td>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/rainy-night.mp4"><img src="examples/base-av/rainy-night/preview.webp" alt="Rainy night" width="480"></a></td>
    </tr>
    <tr>
      <td><a href="examples/base-av/intersection-collision/reference.jpg">Input frame</a> · <a href="examples/base-av/intersection-collision/prompt.txt">Prompt</a></td>
      <td><a href="examples/base-av/rainy-night/reference.jpg">Input frame</a> · <a href="examples/base-av/rainy-night/prompt.txt">Prompt</a></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%">Motorcycle overtake</th>
      <th width="50%">Opening car door</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/motorcycle-overtake.mp4"><img src="examples/base-av/motorcycle-overtake/preview.webp" alt="Motorcycle overtake" width="480"></a></td>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/opening-car-door.mp4"><img src="examples/base-av/opening-car-door/preview.webp" alt="Opening car door" width="480"></a></td>
    </tr>
    <tr>
      <td><a href="examples/base-av/motorcycle-overtake/reference.jpg">Input frame</a> · <a href="examples/base-av/motorcycle-overtake/prompt.txt">Prompt</a></td>
      <td><a href="examples/base-av/opening-car-door/reference.jpg">Input frame</a> · <a href="examples/base-av/opening-car-door/prompt.txt">Prompt</a></td>
    </tr>
  </tbody>
</table>

### Accident scenes

Three dashcam scenes rendered with Base AV. [First frames, prompts and generation command](examples/accidents/README.md)

<table width="100%">
  <thead>
    <tr>
      <th width="33.333%">Van and oncoming SUV at dusk</th>
      <th width="33.333%">SUV clips a pickup on the freeway</th>
      <th width="33.333%">Sideswipe on a curve at night</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="33.333%" valign="top"><a href="examples/accidents/van-and-suv-at-dusk/video.mp4"><img src="examples/accidents/van-and-suv-at-dusk/video.webp" alt="An oncoming SUV passes close to a white van at dusk" width="480"></a></td>
      <td width="33.333%" valign="top"><a href="examples/accidents/freeway-pickup-collision/video.mp4"><img src="examples/accidents/freeway-pickup-collision/video.webp" alt="A green SUV hits the right rear of a white pickup" width="480"></a></td>
      <td width="33.333%" valign="top"><a href="examples/accidents/nighttime-sideswipe/video.mp4"><img src="examples/accidents/nighttime-sideswipe/video.webp" alt="Two cars sideswipe on a lit curve at night" width="480"></a></td>
    </tr>
  </tbody>
</table>

### Temporal text · motorcycle entry

Four Base AV runs use the same image and seed. The prompt schedules move the rider's entry through the clip. The times below label the requested entry windows. [Prompts and reproduction command](examples/base-av/temporal-motorcycle/README.md)

<table width="100%">
  <thead>
    <tr>
      <th width="50%">Prompted at 0.5 s</th>
      <th width="50%">Prompted at 1.5 s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/temporal-motorcycle/entry-0.5s.mp4"><img src="examples/base-av/temporal-motorcycle/entry-0.5s.webp" alt="Prompted motorcycle entry at 0.5 seconds" width="480"></a></td>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/temporal-motorcycle/entry-1.5s.mp4"><img src="examples/base-av/temporal-motorcycle/entry-1.5s.webp" alt="Prompted motorcycle entry at 1.5 seconds" width="480"></a></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%">Prompted at 2.5 s</th>
      <th width="50%">Prompted at 3.5 s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/temporal-motorcycle/entry-2.5s.mp4"><img src="examples/base-av/temporal-motorcycle/entry-2.5s.webp" alt="Prompted motorcycle entry at 2.5 seconds" width="480"></a></td>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/base-av/temporal-motorcycle/entry-3.5s.mp4"><img src="examples/base-av/temporal-motorcycle/entry-3.5s.webp" alt="Prompted motorcycle entry at 3.5 seconds" width="480"></a></td>
    </tr>
  </tbody>
</table>

### UCPE camera control

Four continuations share a reference frame, prompt and seed. [Shared reference frame](examples/reference.jpg) · [Shared prompt](examples/prompt.txt)

<table width="100%">
  <thead>
    <tr>
      <th width="50%">Left turn</th>
      <th width="50%">Right turn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/ucpe/left.mp4"><img src="examples/ucpe/left.webp" alt="Left turn" width="480"></a></td>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/ucpe/right.mp4"><img src="examples/ucpe/right.webp" alt="Right turn" width="480"></a></td>
    </tr>
    <tr>
      <td><a href="examples/left.json">Trajectory</a></td>
      <td><a href="examples/right.json">Trajectory</a></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%">Straight ahead</th>
      <th width="50%">Stationary camera</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/ucpe/straight.mp4"><img src="examples/ucpe/straight.webp" alt="Straight ahead" width="480"></a></td>
      <td width="50%" valign="top"><a href="https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/8060bc2656ea72acbc40d64838e05d5b4cd923f5/kandinsky-wm-1.5/av/ucpe/stationary.mp4"><img src="examples/ucpe/stationary.webp" alt="Stationary camera" width="480"></a></td>
    </tr>
    <tr>
      <td><a href="examples/straight.json">Trajectory</a></td>
      <td><a href="examples/stationary.json">Trajectory</a></td>
    </tr>
  </tbody>
</table>

### Autoregressive continuation

A long driving scene continued by the AR checkpoint. The preview shows an excerpt at 10× playback speed. [Keyboard demo](src/ar/README.md#drive-with-the-keyboard)

The AR checkpoint also responds to prompts that introduce events while you drive. In the second clip, trees fall across the road. [Tested driving prompts](examples/ar/prompt-effects/README.md)

<table>
  <tbody>
    <tr>
      <td width="50%" valign="top"><strong>Long drive</strong></td>
      <td width="50%" valign="top"><strong>Driving with prompt effects</strong></td>
    </tr>
    <tr>
      <td width="50%" valign="top"><img src="examples/ar/long-drive/preview.webp" alt="Autoregressive driving scene preview" width="480"></td>
      <td width="50%" valign="top"><a href="https://github.com/kwm-team/kandinsky-wm-1.5/raw/refs/heads/main/examples/ar/prompt-effects/prompt-effects.mp4"><img src="examples/ar/prompt-effects/preview.jpg" alt="Fallen trees across a city road" width="480"></a><br><a href="https://github.com/kwm-team/kandinsky-wm-1.5/raw/refs/heads/main/examples/ar/prompt-effects/prompt-effects.mp4">Watch the 10-second clip (MP4)</a></td>
    </tr>
  </tbody>
</table>

### Multireference endpoint control

Three camera paths share the same endpoints, captions and seed. The left and right arcs shift the midpoint by 3.5 m. [Inputs and reproduction command](examples/multireference/directions/README.md)

![Multireference camera paths from left to right: straight path, left arc and right arc](examples/multireference/directions/comparison.webp)

[Straight path MP4](https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/ec6014f8ba40c9c14c0832b78412a6fdee54a464/kandinsky-wm-1.5/av/multireference/directions/straight.mp4) · [Left arc MP4](https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/ec6014f8ba40c9c14c0832b78412a6fdee54a464/kandinsky-wm-1.5/av/multireference/directions/left-3.5m.mp4) · [Right arc MP4](https://huggingface.co/datasets/sashakunitsyn/static_videos/resolve/ec6014f8ba40c9c14c0832b78412a6fdee54a464/kandinsky-wm-1.5/av/multireference/directions/right-3.5m.mp4)

## PAI-Bench-G results

The compared runs cover the same 118 image-to-video scene IDs and benchmark questions. Each video contributes equally to the accuracy score. The eight accident scenes are included in the AV total. [PAI-Bench-G](https://github.com/SHI-Labs/physical-ai-bench/tree/main/generation)

| Model | Qwen3-VL 235B · AV ↑ | Qwen3-VL 235B · Accidents ↑ | ChatGPT frame review · AV ↑ | ChatGPT frame review · Accidents ↑ |
| --- | ---: | ---: | ---: | ---: |
| **Kandinsky WM 1.5 Base AV** | **78.06** | **81.80** | 71.32 | 76.71 |
| MiniMax H3 | 76.84 | 76.07 | 71.42¹ | 76.15¹ |
| Cosmos3-Nano | 74.94 | 67.18 | 68.98 | 49.63 |
| Cosmos3-Edge | 65.91 | 34.79 | 60.15 | 15.00 |

The Qwen scores share an evaluator and question set. Generation settings and prompt adaptation vary by model. The ChatGPT columns report supplementary sampled-frame reviews. ¹ MiniMax H3 used a separate ChatGPT review.

## Installation

Install `uv` and run from the repository root on Linux x86-64. Use Python 3.12 and the CUDA 12.8 toolkit for the GPU quickstarts. The dependency sets are locked in `uv.lock`. Use `base-av-multireference` for Base AV or Multireference, or `ucpe-ar` for UCPE or AR. Each quickstart gives the matching FlashAttention build command. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

Set up the Base AV environment and download its weights at the pinned release revision. Use `--model ucpe` at the same revision. The AR and Multireference quickstarts specify their own revisions.

```bash
uv sync --locked --python 3.12 --extra hub --extra base-av-multireference --group flash-build
MAX_JOBS=4 uv pip install --no-build-isolation flash-attn==2.7.4.post1
source .venv/bin/activate
python scripts/weights.py fetch --repo-id kandinskylab/Kandinsky-WM-1.5-AV \
  --revision 31d256c33787729408a534d03b89d79f0254f09a \
  --model base-av --output weights
```

## Base AV

Generate from the example frame. Use the same seed and prompt when comparing two implementations.

```bash
python scripts/infer_base_av.py --mode i2v --model-dir weights/base-av \
  --image examples/reference.jpg --prompt "$(cat examples/prompt.txt)" \
  --seed 42 --output outputs/base-av.mp4
```

For continuation, pass `--mode v2v`, an input video through `--video` and an observed prefix length through `--prefix-frames`. [Base AV quickstart](src/base_av/README.md)

Base AV can also assign different prompts to different portions of a clip. [Temporal prompt JSON and examples](src/base_av/README.md)

## UCPE

Start from one image and compare the four example camera paths. Each file specifies camera-to-world matrices and pixel intrinsics independently of the image and prompt. The merged UCPE weights are loaded as one inference checkpoint.

```bash
python scripts/infer_ucpe.py --weights-dir weights/ucpe --image examples/reference.jpg \
  --prompt-file examples/prompt.txt --trajectory examples/straight.json \
  --deterministic --seed 42 --output outputs/ucpe-straight.mp4
```

Repeat with `examples/left.json`, `examples/right.json` or `examples/stationary.json` and a different output path. UCPE also accepts a video prefix or generates from text and a calibrated trajectory. [UCPE quickstart](src/ucpe/README.md)

## AR

Use `examples/rollout.json` to replay multiple chunks, including a history reset. The runtime advances the latent history with each generated chunk. Render the full example with the Turbo decoder.

```bash
TORCH_COMPILE_DISABLE=1 python scripts/infer_ar.py --weights weights/ar \
  --image examples/reference.jpg --prompt-file examples/prompt.txt \
  --trajectory examples/rollout.json --deterministic --seed 42 \
  --output outputs/ar.mp4
```

The AR guide covers direct prompt encoding, precomputed text features, the decoder and the optional final-step model. [AR quickstart](src/ar/README.md)

For keyboard driving, the `--realtime` profile uses eight H100s at 768×432 with the final-step GAN. [Keyboard demo](src/ar/README.md#drive-with-the-keyboard)

## Multireference

Generate a five-second transition between two reference images with calibrated camera poses. Use `--offset-m 3.5` and a new output path to generate a right arc between the same anchors.

```bash
python scripts/infer_multireference.py --weights weights/multireference \
  --a examples/multireference/first.png --b examples/multireference/last.png \
  --camera examples/multireference/camera.json \
  --prompt-file examples/multireference/prompt.txt --scene-file examples/multireference/scene.txt \
  --deterministic --seed 2026102991 --output outputs/multireference-straight.mp4
```

[Multireference quickstart and camera format](src/multireference/README.md)

## Upscale a generated video

Kandinsky 6.0 VSR 2.0 runs offline on one CUDA GPU. The command uses the
same pinned two-step, 2.25× profile as the 18 MP4s in the example gallery.

```bash
UV_PROJECT_ENVIRONMENT=.venv-vsr uv sync --locked --python 3.12 --extra base-av-multireference
.venv-vsr/bin/python scripts/upscale_video.py --input outputs/ar.mp4 --output outputs/ar-sr.mp4
```

## Repository layout

| Directory | Responsibility |
|---|---|
| `src/base_av/` | Text-conditioned image and video inference |
| `src/ucpe/` | Camera-conditioned inference and checkpoint export |
| `src/ar/` | Causal generation, solver, history and chunk decoding |
| `src/multireference/` | Two-reference generation, metric camera geometry and RF sampling |
| `scripts/` | Inference launchers for all four models |
| `examples/` | Reference frame, prompt and standalone metric camera paths |
| `scripts/weights.py` | Model-agnostic weight downloads and integrity checks |
| `tests/` | Release checks |

Kandinsky code is available under MIT. The adapted video autoencoders retain Apache-2.0. Both license texts are included in the repository license file. [License](LICENSE)

## Related links

[Kandinsky WM 1.0](https://github.com/kandinskylab/kandinsky-wm) · [Habr article on WM 1.0](https://habr.com/ru/companies/sberbank/articles/1054966/)
