"""
models.py
---------
Discovery Phase — Backend Setup

Loads the `segmind/tiny-sd` distilled Stable Diffusion pipeline once at import
time (so the (expensive) model load only happens a single time per process,
not per-request) and exposes a single function, `generate_image`, that turns
a text prompt into a PIL.Image.Image.

Why tiny-sd?
    `segmind/tiny-sd` is a distilled version of Stable Diffusion. It has
    roughly half the UNet parameters of SD 1.5, which means faster inference
    and a smaller memory footprint — a good fit for local/dev deployment
    where you don't have a data-center GPU sitting around.

No dataset is required for this project: we are doing *inference* with a
pretrained checkpoint, not training. The first time `from_pretrained` runs,
`diffusers` will download the weights from the Hugging Face Hub and cache
them locally (default cache dir: ~/.cache/huggingface). Subsequent runs load
from the local cache and do not need internet access.
"""

import logging
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

MODEL_ID = "segmind/tiny-sd"

# Pick the best available device. CUDA >> MPS (Apple Silicon) >> CPU.
if torch.cuda.is_available():
    DEVICE = "cuda"
    TORCH_DTYPE = torch.float16
elif torch.backends.mps.is_available():
    DEVICE = "mps"
    TORCH_DTYPE = torch.float32  # fp16 is flaky on MPS
else:
    DEVICE = "cpu"
    TORCH_DTYPE = torch.float32

logger.info(f"Loading '{MODEL_ID}' on device='{DEVICE}' with dtype={TORCH_DTYPE} ...")

try:
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        safety_checker=None,  # tiny-sd ships without a bundled safety checker;
                               # see README for a discussion on production
                               # content-moderation strategy.
    )
    pipe = pipe.to(DEVICE)

    # Memory-efficient attention if xformers is available (mostly a CUDA win).
    if DEVICE == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            logger.info("xformers memory-efficient attention enabled.")
        except Exception as exc:  # xformers not installed / not supported
            logger.warning(f"xformers not enabled ({exc}). Continuing without it.")

    MODEL_LOADED = True
    logger.info("Model loaded successfully.")
except Exception as exc:
    # We don't want an import-time crash to take down the whole API process
    # if, e.g., there is no internet access on first boot. Instead we flag
    # the failure and let /generate/image return a clear 503 at request time.
    pipe = None
    MODEL_LOADED = False
    logger.error(f"Failed to load model '{MODEL_ID}': {exc}")


def generate_image(
    prompt: str,
    negative_prompt: Optional[str] = None,
    num_inference_steps: int = 25,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Run the tiny-sd pipeline and return a single PIL Image.

    Parameters
    ----------
    prompt : str
        The text description of the desired image.
    negative_prompt : Optional[str]
        Concepts to steer the model AWAY from (e.g. "blurry, watermark,
        extra limbs, text, low quality"). See README.md for why this matters
        for brand-safety / quality control in production.
    num_inference_steps : int
        Number of denoising steps. Higher = generally better quality but
        slower. 20-30 is a reasonable range for tiny-sd.
    guidance_scale : float
        Classifier-free guidance scale. Higher values make the model follow
        the prompt more literally at some cost to image diversity/quality.
    height, width : int
        Output image dimensions. Must be multiples of 8. 512x512 is the
        native resolution tiny-sd was distilled at.
    seed : Optional[int]
        If provided, makes generation deterministic/reproducible.

    Returns
    -------
    PIL.Image.Image

    Raises
    ------
    RuntimeError
        If the pipeline failed to load at import time.
    """
    if not MODEL_LOADED or pipe is None:
        raise RuntimeError(
            "The tiny-sd pipeline is not loaded. Check server logs for the "
            "underlying error (commonly: no internet access on first boot, "
            "or insufficient memory)."
        )

    generator = None
    if seed is not None:
        generator = torch.Generator(device=DEVICE).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        height=height,
        width=width,
        generator=generator,
    )

    image: Image.Image = result.images[0]
    return image


if __name__ == "__main__":
    # Quick manual smoke test: `python models.py`
    test_prompt = "a small red panda reading a book, studio lighting, product photo"
    img = generate_image(test_prompt, negative_prompt="blurry, low quality, watermark")
    img.save("smoke_test_output.png")
    print("Saved smoke_test_output.png")
