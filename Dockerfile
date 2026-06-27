# Text/image-to-video (Wan 2.x / LTX-Video) via diffusers — Blackwell-ready.
#
# CUDA 12.8 base: required for RTX 50-series (Blackwell, sm_120). The cu128 torch
# wheels below match it.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv git ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Isolated venv (Ubuntu 24.04 is PEP-668 "externally managed").
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# PyTorch built for CUDA 12.8 (Blackwell needs cu128+).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128

# diffusers from source: the Wan / LTX video pipelines move fast and are often
# newer than the last PyPI release. ftfy is used by the text encoders; imageio +
# imageio-ffmpeg back diffusers' export_to_video (the system ffmpeg is the encoder).
RUN pip install --no-cache-dir \
        "git+https://github.com/huggingface/diffusers" \
        transformers accelerate safetensors huggingface_hub \
        sentencepiece protobuf einops peft pillow ftfy \
        imageio "imageio-ffmpeg" numpy

# Upscaler (optional, per-frame): spandrel loads the Real-ESRGAN weight at runtime
# and runs on current torch. Kept as the LAST layer so it doesn't invalidate the
# cached torch/diffusers layers above -> quick rebuild.
RUN pip install --no-cache-dir spandrel

WORKDIR /app
COPY gen.py /app/gen.py

ENTRYPOINT ["python3", "/app/gen.py"]
