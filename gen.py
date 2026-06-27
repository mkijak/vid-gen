#!/usr/bin/env python3
"""
Generate videos from text prompts (and optionally an input image) with Wan 2.x or
LTX-Video, writing MP4 clips.

Drop a prompt file into /data/input; clips appear in /data/output as:
  <name>.<tag>.mp4      e.g. sunset.wan.mp4  /  sunset.ltx.mp4

Every parameter used is written to a sidecar <name>.<tag>.json next to the clip
(video containers have no PNG-style text chunks), so any clip is reproducible
from the file beside it.

The prompt file is plain text: the body is the positive prompt. Optional
'key = value' lines (anywhere, '#' comments allowed) tune the render and are
stripped from the prompt:

    neg    = blurry, distorted, low quality     # negative prompt
    seed   = 12345                              # omit -> random, recorded in JSON
    steps  = 40
    cfg    = 5.0                                # guidance scale
    size   = 832x480                            # or width=/height= separately
    frames = 81                                 # clip length (snapped to 8n+1)
    fps    = 16                                 # playback / encode rate
    image  = castle.png                         # image-to-video: animate this image
    n      = 1                                  # how many clips

IMAGE-TO-VIDEO: set 'image = <file>', OR just drop a same-named image beside the
prompt (castle.txt + castle.png) and it's picked up automatically. With no image,
it's plain text-to-video.

Behaviour is env-driven (see env.example). Runs as a watcher by default (stays
up, model stays loaded in VRAM -> fast subsequent prompts), or renders the prompt
files passed as CLI args once and exits.
"""
import os
import re
import gc
import sys
import json
import glob
import time
import random
import traceback
from pathlib import Path

import torch

# ---- config from environment -------------------------------------------------
def _bool(v, default):
    if v is None or v == "":
        return default
    return str(v).strip().lower() not in ("0", "false", "no", "off")


MODEL   = os.getenv("MODEL", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
# wan | ltx. Inferred from the model name when not set explicitly.
KIND    = os.getenv("MODEL_TYPE", "").strip().lower()
DEVICE  = os.getenv("DEVICE", "cuda")
# Output filename tag so Wan and LTX results of the same prompt coexist.
TAG     = os.getenv("TAG", "").strip()

if not KIND:
    if re.search(r"ltx", MODEL, re.I):
        KIND = "ltx"
    elif re.search(r"cogvideo", MODEL, re.I):
        KIND = "cog"
    else:
        KIND = "wan"
if not TAG:
    TAG = KIND

# Is the loaded checkpoint an image-to-video model? CogVideoX and Wan2.1 ship
# SEPARATE I2V checkpoints (different latent channels) -> we load their I2V
# pipeline directly. LTX / Wan-TI2V use one checkpoint for both modes. Inferred
# from the model name; force with I2V=1.
BASE_I2V = (bool(re.search(r"i2v|image.?to.?video", MODEL, re.I))
            or _bool(os.getenv("I2V"), default=False))

# Per-model render defaults: (steps, cfg, width, height, frames, fps).
_DEFAULTS = {
    "wan": (40, 5.0, 832, 480, 81, 16),
    "ltx": (50, 3.0, 704, 480, 121, 24),
    "cog": (50, 6.0, 720, 480, 49, 8),     # CogVideoX is trained at 720x480, 49f@8fps
}
_d = _DEFAULTS.get(KIND, _DEFAULTS["wan"])
STEPS   = int(os.getenv("STEPS", str(_d[0])))
CFG     = float(os.getenv("CFG", str(_d[1])))
WIDTH   = int(os.getenv("WIDTH", str(_d[2])))
HEIGHT  = int(os.getenv("HEIGHT", str(_d[3])))
FRAMES  = int(os.getenv("NUM_FRAMES", os.getenv("FRAMES", str(_d[4]))))
FPS     = int(os.getenv("FPS", str(_d[5])))

# Video transformers + text encoders are large -> CPU offload on by default so a
# clip fits in 16GB. Turn off (OFFLOAD=0) on a bigger card for speed.
OFFLOAD = _bool(os.getenv("OFFLOAD"), default=True)
# Default negative prompt (per-file 'neg =' overrides it).
NEGATIVE = os.getenv("NEGATIVE", "").strip()

# Spatial upscale applied AFTER generation, per frame (1 = off). Render at native
# resolution (where the model composes correctly), then enlarge each frame with
# Real-ESRGAN (Lanczos fallback). Per-file 'upscale = 2' overrides. NOTE: this
# runs the upscaler on every frame, so it is slow — leave off unless you need it.
try:
    UPSCALE = float(os.getenv("UPSCALE", "1") or "1")
except ValueError:
    UPSCALE = 1.0
# VAE tiling/slicing bounds the decode VRAM spike. On by default; ~free.
VAE_TILING = _bool(os.getenv("VAE_TILING"), default=True)

WATCH        = _bool(os.getenv("WATCH"), default=True)
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "3"))

IN_DIR  = Path(os.getenv("INPUT_DIR", "/data/input"))
OUT_DIR = Path(os.getenv("OUTPUT_DIR", "/data/output"))

PROMPT_EXT = {".txt", ".prompt"}
IMAGE_EXT  = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def log(msg):
    print(f"[vid] {msg}", flush=True)


def _free():
    """Release cached VRAM between clips so the allocator hands the next render a
    clean, unfragmented heap -> kills the 'fine on clip 1, OOM on clip 2' pattern."""
    gc.collect()
    if DEVICE == "cuda":
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


# Spatial rounding granularity per model (Wan needs /16, LTX /32). CogVideoX is
# locked to its training resolution and is special-cased in build_job, not here.
_SNAP_MULT = {"wan": 16, "ltx": 32, "cog": 16}


def snap(x):
    """Round a spatial dimension to this model's required multiple."""
    m = _SNAP_MULT.get(KIND, 16)
    return max(256, int(round(x / m)) * m)


def snap_frames(f):
    """Snap clip length to 8n+1 — valid for both Wan (4n+1) and LTX (8n+1)."""
    return max(9, int(round((f - 1) / 8)) * 8 + 1)


# ---- prompt file parsing -----------------------------------------------------
# key -> canonical name. Aliases let you write whichever feels natural.
KEYS = {
    "neg": "neg", "negative": "neg",
    "seed": "seed",
    "steps": "steps", "step": "steps",
    "cfg": "cfg", "guidance": "cfg",
    "width": "width", "w": "width",
    "height": "height", "h": "height",
    "size": "size",
    "frames": "frames", "num_frames": "frames", "length": "frames", "len": "frames",
    "fps": "fps",
    "image": "image", "init": "image",
    "n": "n", "batch": "n", "count": "n",
    "upscale": "upscale", "up": "upscale",
    "fit": "fit",
}
DIRECTIVE = re.compile(r"^\s*([A-Za-z_]+)\s*[:=]\s*(.*?)\s*$")


def parse_prompt_file(text):
    """Split a prompt file into (positive_prompt, params dict).

    A line is treated as a directive only if it's 'key = value' / 'key: value'
    AND key is one we recognise -> ordinary prompt lines like 'Style: noir' are
    left untouched as prompt text.
    """
    params, body = {}, []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        m = DIRECTIVE.match(line)
        if m and m.group(1).lower() in KEYS:
            # Strip a trailing ' # comment' (whole-line '#' handled above). The
            # space before '#' keeps a leading '#rrggbb'-style token intact.
            val = re.sub(r"\s+#.*$", "", m.group(2)).strip()
            params[KEYS[m.group(1).lower()]] = val
        else:
            body.append(line)
    return "\n".join(body).strip(), params


def _int(v):
    v = (v or "").strip()
    return int(v) if v.lstrip("-").isdigit() else None


def _float(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def find_init_image(prompt_path, params):
    """Resolve the image-to-video conditioning image, if any. Priority:
    an explicit 'image =' path (absolute, or relative to the prompt file), then a
    sibling file with the same stem and an image extension (castle.txt+castle.png)."""
    if params.get("image"):
        p = Path(params["image"])
        if not p.is_absolute():
            p = prompt_path.parent / p
        return p if p.is_file() else None
    for ext in sorted(IMAGE_EXT):
        cand = prompt_path.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def build_job(prompt, params, init_image):
    w, h = WIDTH, HEIGHT
    if "size" in params:
        m = re.match(r"\s*(\d+)\s*[xX*]\s*(\d+)", params["size"])
        if m:
            w, h = int(m.group(1)), int(m.group(2))
    w = _int(params.get("width")) or w
    h = _int(params.get("height")) or h
    frames = snap_frames(_int(params.get("frames")) or FRAMES)
    if KIND == "cog":
        # CogVideoX only generates at its fixed training resolution and caps at
        # 49 frames — overriding either raises inside the pipeline.
        w, h = WIDTH, HEIGHT
        frames = min(49, frames)
    else:
        w, h = snap(w), snap(h)
    return {
        "prompt": prompt,
        "neg": params.get("neg", NEGATIVE),
        "seed": _int(params.get("seed")),          # None -> random per clip
        "steps": _int(params.get("steps")) or STEPS,
        "cfg": _float(params.get("cfg"), CFG),
        "width": w,
        "height": h,
        "frames": frames,
        "fps": _int(params.get("fps")) or FPS,
        "n": _int(params.get("n")) or 1,
        "image": init_image,
        # how an init image is made to fit a fixed render size: crop (cover, no
        # distortion — default), pad (letterbox), or stretch (squish to fit).
        "fit": (params.get("fit") or "crop").strip().lower(),
        # clamp to a sane 1x..4x (the x4 upscaler's range)
        "upscale": max(1.0, min(4.0, _float(params.get("upscale"), UPSCALE))),
    }


# ---- upscaling (per frame, optional) -----------------------------------------
# Real-ESRGAN x4 weight, pulled once at runtime from a public (ungated) HF repo
# and run via spandrel. Carried over from the img tool; here it runs per frame.
UPSCALE_REPO = os.getenv("UPSCALE_REPO", "ai-forever/Real-ESRGAN")
UPSCALE_FILE = os.getenv("UPSCALE_FILE", "RealESRGAN_x4.pth")
UPSCALE_TILE = int(os.getenv("UPSCALE_TILE", "512"))


def _esrgan_tiled(model, device, image, scale, tile=512, pad=16):
    """Run a spandrel ESRGAN model over a PIL image in padded, overlapping tiles
    so peak VRAM stays bounded, then stitch. Padding is cropped to avoid seams."""
    import numpy as np
    from PIL import Image
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    src = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    out = torch.zeros((1, 3, h * scale, w * scale), dtype=torch.float32)
    step = max(64, tile)
    for y in range(0, h, step):
        for x in range(0, w, step):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + step + pad), min(w, x + step + pad)
            with torch.no_grad():
                sr = model(src[:, :, y0:y1, x0:x1].to(device)).clamp(0, 1).float().cpu()
            ch, cw = min(step, h - y) * scale, min(step, w - x) * scale
            top, left = (y - y0) * scale, (x - x0) * scale
            out[:, :, y * scale:y * scale + ch, x * scale:x * scale + cw] = \
                sr[:, :, top:top + ch, left:left + cw]
            _free()
    out = (out.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype("uint8")
    return Image.fromarray(out)


class Upscaler:
    """Enlarge a finished frame with Real-ESRGAN x4 — model-agnostic. Loaded via
    spandrel; the weight is fetched once from a public HF repo. Falls back to
    high-quality Lanczos so it can never crash a run."""

    def __init__(self):
        self.model = None
        self.scale = 4
        self.device = DEVICE if (DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
        try:
            from spandrel import ModelLoader
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=UPSCALE_REPO, filename=UPSCALE_FILE,
                                   token=os.getenv("HF_TOKEN") or None)
            desc = ModelLoader().load_from_file(path)
            desc.eval().to(self.device)
            self.model = desc
            self.scale = int(getattr(desc, "scale", 4) or 4)
            log(f"upscaler: Real-ESRGAN x{self.scale} ready (spandrel, tile={UPSCALE_TILE})")
        except Exception as e:
            log(f"upscaler: Real-ESRGAN unavailable ({type(e).__name__}: {e}) "
                f"-> Lanczos fallback")

    def enlarge(self, image, factor):
        from PIL import Image
        tw, th = snap(image.width * factor), snap(image.height * factor)
        if self.model is not None:
            try:
                sr = _esrgan_tiled(self.model, self.device, image, self.scale, UPSCALE_TILE)
                if sr.size != (tw, th):
                    sr = sr.resize((tw, th), Image.LANCZOS)
                _free()
                return sr
            except Exception as e:
                log(f"upscale failed ({type(e).__name__}: {e}) -> Lanczos")
        return image.resize((tw, th), Image.LANCZOS)


# ---- image helpers -----------------------------------------------------------
def fit_to_area(image, target_w, target_h):
    """Resize an init image to the render aspect/area: keep the image's aspect
    ratio but match the target pixel area, snapped so the VAE is happy. Used for
    Wan/LTX, which accept arbitrary sizes -> no cropping needed."""
    from PIL import Image
    area = target_w * target_h
    ar = image.width / image.height
    h = snap((area / ar) ** 0.5)
    w = snap(h * ar)
    return image.resize((w, h), Image.LANCZOS), w, h


def resize_fixed(image, w, h, mode="crop"):
    """Fit an init image into an EXACT (w, h) frame the model can't deviate from
    (e.g. CogVideoX's 720x480). 'crop' fills the frame and centre-crops the
    overflow (no distortion — the sane default), 'pad' letterboxes with black,
    'stretch' squishes to fit (distorts)."""
    from PIL import Image, ImageOps
    if mode == "stretch":
        return image.resize((w, h), Image.LANCZOS)
    if mode == "pad":
        return ImageOps.pad(image, (w, h), method=Image.LANCZOS, color=(0, 0, 0))
    return ImageOps.fit(image, (w, h), method=Image.LANCZOS, centering=(0.5, 0.5))


# ---- model loading (once) ----------------------------------------------------
class Generator:
    def __init__(self):
        log(f"loading {MODEL}  (kind={KIND}, tag={TAG}, base={'i2v' if BASE_I2V else 't2v'}, "
            f"offload={OFFLOAD}, steps={STEPS}, cfg={CFG}, {WIDTH}x{HEIGHT}x{FRAMES}@{FPS}fps)")
        t0 = time.monotonic()
        self.pipe = self._load_base()
        self._i2v = None        # lazy: built on first prompt that supplies an image
        self._upscaler = None   # lazy: built on first prompt that needs upscaling
        log(f"model ready in {time.monotonic() - t0:.0f}s")

    def _configure(self, pipe):
        """Apply offload + VAE tiling to a freshly built pipeline."""
        if OFFLOAD:
            # Shuffles components GPU<->CPU on demand (weights stay in RAM, not
            # reloaded from disk). Needed to fit a video transformer in 16GB.
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(DEVICE)
        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass
        if VAE_TILING:
            vae = getattr(pipe, "vae", None)
            for fn in ("enable_tiling", "enable_slicing"):
                try:
                    if vae is not None and hasattr(vae, fn):
                        getattr(vae, fn)()
                except Exception:
                    pass
        return pipe

    def _pipe_classes(self):
        """(text-to-video class, image-to-video class) for this KIND."""
        if KIND == "ltx":
            from diffusers import LTXPipeline, LTXImageToVideoPipeline
            return LTXPipeline, LTXImageToVideoPipeline
        if KIND == "cog":
            from diffusers import CogVideoXPipeline, CogVideoXImageToVideoPipeline
            return CogVideoXPipeline, CogVideoXImageToVideoPipeline
        from diffusers import WanPipeline, WanImageToVideoPipeline
        return WanPipeline, WanImageToVideoPipeline

    def _from_pretrained(self, Cls):
        """Load a pipeline class from MODEL with the right dtype/VAE for the KIND."""
        if KIND == "wan":
            # Wan's VAE wants float32 to avoid decode artifacts; the rest bf16.
            from diffusers import AutoencoderKLWan
            vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae",
                                                   torch_dtype=torch.float32)
            return Cls.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16)
        return Cls.from_pretrained(MODEL, torch_dtype=torch.bfloat16)

    def _load_base(self):
        """Load the base pipeline. If the checkpoint is itself an I2V model
        (BASE_I2V), load its image-to-video pipeline directly; else text-to-video."""
        t2v_cls, i2v_cls = self._pipe_classes()
        pipe = self._from_pretrained(i2v_cls if BASE_I2V else t2v_cls)
        return self._configure(pipe)

    def _i2v_pipe(self):
        """The image-to-video pipeline for KINDs where ONE checkpoint serves both
        modes (LTX, Wan-TI2V): build it lazily, reusing the already-loaded
        components so it costs no extra VRAM; fall back to a fresh load if needed.
        (When BASE_I2V, self.pipe is already the I2V pipeline — this isn't used.)"""
        if self._i2v is None:
            _, Cls = self._pipe_classes()
            try:
                self._i2v = Cls(**self.pipe.components)
                log(f"i2v: reusing loaded components for {Cls.__name__}")
            except Exception as e:
                log(f"i2v: building {Cls.__name__} fresh ({type(e).__name__}: {e})")
                self._i2v = self._configure(self._from_pretrained(Cls))
        return self._i2v

    def _upscale(self, image, factor):
        if self._upscaler is None:
            self._upscaler = Upscaler()
        return self._upscaler.enlarge(image, factor)

    def run(self, job):
        """Yield (list-of-PIL-frames, params-used dict) for each clip in the job."""
        from diffusers.utils import load_image
        base_seed = job["seed"]
        if base_seed is None:
            base_seed = random.randint(0, 2**32 - 1)

        has_image = job["image"] is not None
        init = None
        w, h = job["width"], job["height"]
        if has_image:
            init = load_image(str(job["image"])).convert("RGB")
            # CogVideoX is locked to its training resolution, and an explicit
            # 'size =' is a deliberate choice -> fit the image into (w, h) via the
            # chosen mode (crop by default, no distortion). Otherwise follow the
            # image's own aspect ratio (Wan/LTX accept arbitrary sizes).
            if KIND == "cog" or "size" in job.get("_explicit", ()):
                init = resize_fixed(init, w, h, job["fit"])
            else:
                init, w, h = fit_to_area(init, job["width"], job["height"])

        for i in range(job["n"]):
            seed = base_seed + i
            gen = torch.Generator(device="cpu").manual_seed(seed)
            kwargs = dict(
                prompt=job["prompt"],
                negative_prompt=job["neg"] or None,
                num_inference_steps=job["steps"],
                guidance_scale=job["cfg"],
                width=w, height=h,
                num_frames=job["frames"],
                generator=gen,
            )
            if has_image:
                kwargs["image"] = init
                # When BASE_I2V, self.pipe already IS the I2V pipeline.
                pipe = self.pipe if BASE_I2V else self._i2v_pipe()
            else:
                pipe = self.pipe
            frames = pipe(**kwargs).frames[0]   # list of PIL frames
            used = {
                "prompt": job["prompt"], "negative": job["neg"],
                "seed": seed, "steps": job["steps"], "cfg": job["cfg"],
                "width": w, "height": h, "frames": job["frames"], "fps": job["fps"],
                "model": MODEL, "tag": TAG, "kind": KIND,
                "mode": "i2v" if init is not None else "t2v",
            }
            if job["image"] is not None:
                used["image"] = str(job["image"].name)
                if KIND == "cog" or "size" in job.get("_explicit", ()):
                    used["fit"] = job["fit"]
            if job["upscale"] > 1.0:
                frames = [self._upscale(f, job["upscale"]) for f in frames]
                used["upscale"] = job["upscale"]
                used["final_width"], used["final_height"] = frames[0].size
            yield frames, used
            _free()


# ---- output ------------------------------------------------------------------
def save_video(frames, path, meta):
    """Encode frames to an MP4 and write a sidecar JSON with all parameters, so
    the clip is reproducible from the file beside it (containers have no PNG-style
    text chunks). Uses diffusers' export_to_video (imageio/ffmpeg under the hood)."""
    from diffusers.utils import export_to_video
    export_to_video(frames, str(path), fps=meta["fps"])
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def out_path(stem, idx, n):
    suffix = f"_{idx + 1:02d}" if n > 1 else ""
    return OUT_DIR / f"{stem}.{TAG}{suffix}.mp4"


def already_done(stem):
    # This profile already produced output for this prompt? (Other tags are
    # independent, so wan and ltx never block each other.)
    return bool(list(OUT_DIR.glob(f"{glob.escape(stem)}.{TAG}.mp4"))
                or list(OUT_DIR.glob(f"{glob.escape(stem)}.{TAG}_01.mp4")))


def stable(path, prev_sizes):
    """True once a file's size has stopped changing (avoids half-written files)."""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    ok = prev_sizes.get(path) == size and size > 0
    prev_sizes[path] = size
    return ok


def process(gen, prompt_path):
    text = prompt_path.read_text(encoding="utf-8", errors="replace")
    prompt, params = parse_prompt_file(text)
    if not prompt:
        log(f"skip {prompt_path.name}: empty prompt")
        return
    init_image = find_init_image(prompt_path, params)
    if BASE_I2V and init_image is None:
        # The loaded checkpoint is image-to-video only (e.g. CogVideoX-5b-I2V,
        # Wan2.1-I2V) — it has nothing to animate without an image.
        log(f"skip {prompt_path.name}: {MODEL} is an image-to-video model — add an "
            f"image (a same-named file beside the prompt, or 'image = ...').")
        return
    if init_image is not None and KIND == "wan" and not BASE_I2V:
        # Wan2.2 TI2V-5B conditions on an image by latent replacement, but the
        # diffusers WanImageToVideoPipeline feeds concatenated channels (48+48+4)
        # -> patch_embedding shape mismatch. Steer I2V to LTX or CogVideoX, which
        # support it cleanly. (To use a real Wan I2V checkpoint, set I2V=1 + a
        # Wan2.1-I2V model so it loads the I2V pipeline directly.)
        log(f"skip {prompt_path.name}: Wan2.2-5B image-to-video isn't supported via "
            f"this pipeline. Use the LTX or CogVideoX (cog) profile for I2V, or remove "
            f"the image for text-to-video.")
        return
    job = build_job(prompt, params, init_image)
    job["_explicit"] = set(params)     # so run() knows if 'size' was given
    stem = prompt_path.stem
    seed_note = "random" if job["seed"] is None else job["seed"]
    mode = "i2v" if init_image is not None else "t2v"
    img_note = f", image={init_image.name}" if init_image is not None else ""
    up = ""
    if job["upscale"] > 1.0:
        up = (f", upscale x{job['upscale']:g} -> "
              f"{snap(job['width'] * job['upscale'])}x{snap(job['height'] * job['upscale'])}")
    log(f"generating: {prompt_path.name}  ({mode}, n={job['n']}, "
        f"{job['width']}x{job['height']}x{job['frames']}@{job['fps']}fps, "
        f"steps={job['steps']}, cfg={job['cfg']}, seed={seed_note}{img_note}{up})")
    t0 = time.monotonic()
    for idx, (frames, used) in enumerate(gen.run(job)):
        path = out_path(stem, idx, job["n"])
        save_video(frames, path, used)
        size = f"{used.get('final_width', used['width'])}x{used.get('final_height', used['height'])}"
        log(f"  -> {path.name}  ({size}, {used['frames']}f@{used['fps']}fps, seed {used['seed']})")
    log(f"done: {stem}  ({time.monotonic() - t0:.0f}s)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen = Generator()

    args = [Path(a) for a in sys.argv[1:]]
    if args:  # one-shot mode
        for p in args:
            try:
                process(gen, p)
            except Exception:
                log(f"ERROR on {p}:\n{traceback.format_exc()}")
        return

    IN_DIR.mkdir(parents=True, exist_ok=True)
    log(f"watching {IN_DIR} (drop prompt .txt files here)")
    prev_sizes = {}
    while True:
        for p in sorted(IN_DIR.iterdir()):
            if (p.is_file() and p.suffix.lower() in PROMPT_EXT
                    and not already_done(p.stem) and stable(p, prev_sizes)):
                try:
                    process(gen, p)
                except Exception:
                    log(f"ERROR on {p.name}:\n{traceback.format_exc()}")
        if not WATCH:
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
