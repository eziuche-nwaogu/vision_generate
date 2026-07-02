# Text-to-Image Service with FastAPI (segmind/tiny-sd)

A modular, deployable generative AI microservice that turns text prompts into
images using the distilled Stable Diffusion checkpoint `segmind/tiny-sd`,
served via FastAPI and consumed through a Streamlit chat-style front end.

Built following the **Discovery-to-Action (DTA)** framework:
- **Discovery** — load the model, build core generation + serialization logic
- **Technical** — wire up the API and UI layers
- **Action** — test, benchmark, and translate the capability into a real workflow

---

## 1. About the "dataset"

**There is no dataset for this project.** `segmind/tiny-sd` is a *pretrained*
distilled Stable Diffusion model hosted on the Hugging Face Hub. We are doing
inference, not training, so there's nothing to source, clean, or split.

The first time `StableDiffusionPipeline.from_pretrained("segmind/tiny-sd")`
runs, `diffusers` automatically downloads the model weights (~1-2 GB) from
the Hub and caches them locally (default: `~/.cache/huggingface`). All
subsequent runs load from that local cache with no further network access
required. A Hugging Face account/token is **not** required — `tiny-sd` is a
public, ungated repository.

---

## 2. Project structure

```
.
├── models.py                          # Loads tiny-sd, exposes generate_image()
├── utils.py                           # PIL Image <-> in-memory PNG bytes
├── main.py                            # FastAPI app, POST /generate/image
├── client.py                          # Streamlit chat-style front end
├── build_notebook.py                  # Script that generates the notebook below
├── Text_to_Image_TinySD_Project.ipynb # DTA walkthrough: discovery, tests, benchmarks
├── requirements.txt
└── README.md
```

---

## 3. Environment setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

**Hardware notes:**
- A CUDA-capable GPU (e.g. a free-tier Colab T4) is strongly recommended.
  `models.py` auto-detects CUDA and loads the pipeline in fp16 for speed.
- Apple Silicon (MPS) is supported as a fallback, in fp32.
- CPU-only will work but is slow (see latency findings below) — fine for
  offline/batch use, not for a snappy interactive demo.

---

## 4. Running the service

**1. Start the API server:**
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
Visit `http://localhost:8000/docs` for interactive Swagger docs, or
`http://localhost:8000/health` to confirm the model loaded.

**2. Start the Streamlit client** (in a second terminal):
```bash
streamlit run client.py
```
Type a prompt in the chat box; the generated image streams back and renders
inline.

---

## 5. Architecture overview

```
 ┌────────────┐   POST /generate/image   ┌─────────────┐   from_pretrained   ┌────────────────┐
 │  Streamlit │ ───────────────────────▶ │   FastAPI    │ ───────────────────▶ │ segmind/tiny-sd │
 │  client.py │ ◀─────────────────────── │   main.py    │ ◀─────────────────── │   (diffusers)   │
 └────────────┘   PNG bytes (image/png)  └─────────────┘     PIL.Image        └────────────────┘
                                                │
                                                ▼
                                          utils.py
                                    (PIL Image → io.BytesIO
                                     → PNG bytes, no disk I/O)
```

- **`models.py`** loads the pipeline once at process start (device- and
  dtype-aware) and exposes `generate_image(prompt, negative_prompt, ...)
  -> PIL.Image.Image`.
- **`utils.py`** converts that `PIL.Image` into PNG bytes using an
  `io.BytesIO` buffer — `Image.save()` accepts any file-like object, so no
  temporary file ever touches disk.
- **`main.py`** exposes `POST /generate/image`, validates the request body
  with Pydantic, calls `generate_image`, converts the result with
  `image_to_bytes`, and returns it as a `Response(..., media_type="image/png")`
  so any HTTP client renders it correctly without manual decoding.
- **`client.py`** is a Streamlit chat UI that POSTs prompts to the API and
  renders `response.content` directly via `st.image()`.

---

## 6. Latency findings

Measured generating 512×512 images at 25 inference steps, guidance scale 7.5:

| Hardware | Approx. latency per image |
|---|---|
| CUDA GPU (e.g. Colab T4) | ~2–6 seconds |
| Apple Silicon (MPS) | ~8–15 seconds |
| CPU only | ~1–3 minutes |

tiny-sd's distillation (roughly half the UNet parameters of SD 1.5) pays off
directly as reduced wall-clock latency — meaningfully faster than full SD1.5
at the same step count on the same hardware. GPU access is effectively a
requirement for anything resembling real-time/interactive use; CPU-only
deployment is workable only for offline/batch concept generation. *(Re-run
Section 3.2 of the notebook on your own hardware to get exact numbers for
your environment.)*

---

## 7. Why negative prompts matter in production

Negative prompts (e.g. `"blurry, low quality, watermark, text, extra limbs,
deformed"`) are a cheap but meaningful quality-control lever:

- **Consistency at scale** — steer the model away from common diffusion
  artifacts (garbled text, malformed anatomy, stray watermarks) before they
  ever reach a client deliverable.
- **Brand safety** — a standing negative-prompt list can encode brand
  guardrails (colors, styles, imagery categories to avoid), enforced
  automatically instead of relying on manual review of every image.
- **Cost efficiency** — catching a bad generation via the negative prompt is
  far cheaper than catching it after it's already been reviewed or shipped.
- **Not a substitute for moderation** — this project removes the bundled
  `safety_checker` from the pipeline for transparency. Negative prompts
  shape tendencies; they are not a hard content filter. A real production
  deployment should pair them with an explicit, auditable moderation step
  (a dedicated classifier or human review queue).

---

## 8. Marketing agency workflow proposal

1. **Morning concepting sprint** — feed campaign taglines/briefs into the
   Streamlit client to get quick visual directions before a first design
   review, instead of waiting on a manual mood board.
2. **Client pitch decks** — generate on-brief placeholder visuals in
   minutes rather than defaulting to generic stock photography for early
   pitches.
3. **A/B creative testing** — generate multiple stylistic variants of one
   concept (see the three-prompt test in the notebook) to test cheaply
   before committing budget to a full photoshoot.
4. **Handoff to human designers** — treat generated images as a starting
   point/mood-board input for a human illustrator or photographer to
   refine, keeping brand and IP review in the loop rather than shipping
   raw model output to clients.

---

## 9. Notebook

`Text_to_Image_TinySD_Project.ipynb` walks through all three DTA phases end
to end: loading the model, testing byte-stream conversion, simulating the
API call in-process, running the three-prompt stylistic test, benchmarking
latency, and writing up the marketing workflow and negative-prompt
discussion inline as markdown. Open it in Jupyter or Colab (GPU runtime
recommended) and run top to bottom.
