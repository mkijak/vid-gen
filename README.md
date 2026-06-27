# vid — text/image-to-video

Standalone, containerized **diffusers** pipeline: text prompt (and optionally an
image) in → MP4 out. Sibling of `../img`, same watch-folder workflow.
Two interchangeable models so you can compare them on the same prompt:

- **Wan 2.x** — best open-weight *text-to-video* quality + prompt adherence. The
  default **Wan2.2 TI2V-5B** runs text-to-video and fits 16 GB with offload. Swap
  in **Wan2.1 T2V-1.3B** for faster runs. (Its diffusers I2V isn't wired up — use
  LTX or Cog for image-to-video.)
- **LTX-Video 2B** — very fast, near-real-time, lightweight. Does T2V **and** I2V.
- **CogVideoX-5B-I2V** — the higher-quality **image-to-video** option; slower, but
  better motion/coherence. Image-to-video only, locked to 720×480.

```
vid/
  vid-gen/        ← share THIS folder over SMB to the Windows PC
    input/        ← drop a prompt .txt here (+ optional same-named image for I2V)
    output/       ← <name>.wan.mp4 / <name>.ltx.mp4 (+ a .json of every parameter)
  models/         ← (optional) local checkpoints if you swap models
```

Built for **RTX 50-series (Blackwell)** — CUDA 12.8 + cu128 PyTorch.

> **One profile at a time.** Video transformers want the whole 16 GB. Run Wan,
> then LTX — outputs are model-tagged so the two clips of one prompt sit side by
> side in `vid-gen/output/`.

---

## 1. One-time setup

Install **Docker** + the **NVIDIA Container Toolkit**, and verify the GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

Optional: `cp env.example .env` to change models/defaults or add an `HF_TOKEN`
(only needed if a model is gated). The defaults work without it.

---

## 2. Run

**Wan 2.x:**
```bash
docker compose --profile wan up -d --build
```
First build downloads a few GB; first generation downloads the model weights into
a cached volume (only once).

**LTX-Video:**
```bash
docker compose --profile ltx up -d --build
```

**CogVideoX-5B-I2V** (image-to-video only — needs an image beside each prompt):
```bash
docker compose --profile cog up -d --build      # first run pulls ~5B weights
```

Then drop a prompt and watch:
```bash
cp prompt.example.txt vid-gen/input/waves.txt
docker compose logs -f
```
The MP4 appears in `vid-gen/output/` (e.g. `waves.wan.mp4`) next to a
`waves.wan.json` recording the exact prompt + seed + params. Switch profiles with
`docker compose --profile wan down` then `... --profile ltx up -d`.

---

## The prompt file

A plain `.txt`. The body is the positive prompt; optional `key = value` lines
(anywhere, `#` comments allowed) tune the render and are stripped from the prompt:

```
a slow aerial push-in over a lighthouse at dusk, waves crashing, cinematic

neg    = blurry, distorted, low quality   # negative prompt
seed   = 42                               # omit for random (recorded in the .json anyway)
size   = 832x480                          # native render size; or width = / height =
frames = 81                               # clip length, snapped to 8n+1
fps    = 16                               # encode rate (Wan ~16, LTX ~24)
n      = 1                                # generate this many (seed increments)
# steps/cfg default per profile (Wan 40/5.0, LTX 50/3.0); set them to override
```

Because MP4 containers have no PNG-style text chunks, every parameter (including
the resolved seed) is written to a **sidecar `<name>.<tag>.json`** beside the clip
— so any video is reproducible from the file next to it.

---

## Image-to-video

To animate a still instead of generating from text alone, either:

- drop a **same-named image** beside the prompt — `waves.txt` + `waves.png` — and
  it's picked up automatically, or
- set `image = waves.png` in the prompt file (absolute, or relative to the prompt).

The text prompt then describes the **motion** you want. With no image present it's
plain text-to-video. If you don't give an explicit `size =`, the render follows
the input image's aspect ratio. Both the Wan TI2V-5B and LTX defaults support I2V.

---

## Resolution, length & upscaling

These models compose best near their training resolution (~480–720p, a few
seconds). Going far above OOMs and degrades motion coherence. Good starting points
on 16 GB:

| Model | `size =` | `frames =` @ `fps =` |
|---|---|---|
| Wan 2.2 TI2V-5B | `832x480` (or `1280x704` 720p) | `81` @ `16` ≈ 5 s |
| Wan 2.1 T2V-1.3B | `832x480` | `81` @ `16` |
| LTX-Video | `704x480` | `121` @ `24` ≈ 5 s |

Spatial dims snap to /32; `frames` snaps to `8n+1` (valid for both models). For
bigger output, set `upscale = N`: it renders native, then enlarges **each frame**
with **Real-ESRGAN** (Lanczos fallback). This runs the upscaler per frame, so it's
**slow** — leave it off unless you need a high-res clip. **VAE tiling is on by
default** (`VAE_TILING=1`) so the decode spike won't OOM at moderate sizes.

---

## Usage notes

- **It's a watch folder.** The container stays up with the model loaded in VRAM,
  so subsequent prompts are fast (no reload). Generation is minutes per clip.
- **Re-running:** a prompt is skipped if this profile's output already exists
  (`<name>.<tag>.mp4`). Delete it to regenerate. Wan and LTX are independent.
- **One-shot instead of watching:** set `WATCH=0` in `.env` → it renders every
  prompt in `vid-gen/input/` once and exits.
- **Stop / start:** `docker compose --profile <wan|ltx> down` / `... up -d`.
- **Offload:** on by default so a clip fits 16 GB. On a bigger card set
  `WAN_OFFLOAD=0` / `LTX_OFFLOAD=0` for speed.

## Tuning

| Setting | What it does |
|---|---|
| `WAN_MODEL` / `LTX_MODEL` | which checkpoint each profile loads |
| `STEPS` (`WAN_STEPS`/`LTX_STEPS`) | more = slower, usually better |
| `CFG` (`WAN_CFG`/`LTX_CFG`) | guidance strength (Wan ~5, LTX ~3) |
| `WIDTH`/`HEIGHT`, `NUM_FRAMES`, `FPS` | default render size / length / rate (per-prompt overrides) |
| `NEGATIVE` | default negative prompt |
| `OFFLOAD` | CPU↔GPU offload (on by default to fit 16 GB) |
| `UPSCALE` | post-gen per-frame enlarge factor; Real-ESRGAN → Lanczos |
| `VAE_TILING` | tile the VAE decode to avoid high-res OOM (on by default) |

> **Note:** the Wan / LTX diffusers pipelines move quickly — the image installs
> `diffusers` from source for that reason. If a model id or pipeline class has
> shifted upstream, adjust `WAN_MODEL`/`LTX_MODEL` or the pipeline import in
> `gen.py` (live-mounted, so a tweak needs only `docker compose restart`).
