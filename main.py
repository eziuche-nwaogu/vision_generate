"""
main.py
-------
Technical Phase — API & UI

FastAPI application exposing a single POST endpoint, `/generate/image`,
which accepts a text prompt (plus optional generation parameters) and
streams back a PNG image, generated on-the-fly by the segmind/tiny-sd
pipeline defined in models.py.

Run locally with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Then either:
    - open http://localhost:8000/docs for interactive Swagger UI, or
    - run `streamlit run client.py` for the chat-style front end.
"""

import logging
import time

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from models import generate_image, MODEL_LOADED
from utils import image_to_bytes

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Text-to-Image Service (tiny-sd)",
    description="Generative AI microservice serving segmind/tiny-sd for "
                 "rapid creative/marketing concept generation.",
    version="1.0.0",
)


class GenerateImageRequest(BaseModel):
    """Request body schema for POST /generate/image."""

    prompt: str = Field(..., description="Text description of the desired image.")
    negative_prompt: str | None = Field(
        default="blurry, low quality, watermark, text, extra limbs, deformed",
        description="Concepts to steer the model away from. See README for "
                     "why this matters for production quality/brand control.",
    )
    num_inference_steps: int = Field(default=25, ge=1, le=100)
    guidance_scale: float = Field(default=7.5, ge=0.0, le=20.0)
    height: int = Field(default=512, ge=64, le=1024)
    width: int = Field(default=512, ge=64, le=1024)
    seed: int | None = Field(default=None, description="Optional seed for reproducibility.")


@app.get("/health")
def health_check():
    """Simple liveness/readiness probe."""
    return {"status": "ok" if MODEL_LOADED else "model_not_loaded"}


@app.post(
    "/generate/image",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
def generate_image_endpoint(payload: GenerateImageRequest):
    """
    Generate an image from a text prompt and return it as a raw PNG byte
    stream (media_type="image/png"). No file is ever written to disk --
    the PIL Image produced by models.generate_image is converted straight
    to bytes in memory via utils.image_to_bytes.
    """
    if not MODEL_LOADED:
        raise HTTPException(
            status_code=503,
            detail="Model failed to load at startup. Check server logs.",
        )

    if not payload.prompt or not payload.prompt.strip():
        raise HTTPException(status_code=400, detail="`prompt` must not be empty.")

    start = time.perf_counter()
    try:
        image = generate_image(
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            num_inference_steps=payload.num_inference_steps,
            guidance_scale=payload.guidance_scale,
            height=payload.height,
            width=payload.width,
            seed=payload.seed,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error during image generation")
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")

    elapsed = time.perf_counter() - start
    logger.info(f"Generated image for prompt={payload.prompt!r} in {elapsed:.2f}s")

    png_bytes = image_to_bytes(image, image_format="PNG")

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"X-Generation-Time-Seconds": f"{elapsed:.3f}"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
