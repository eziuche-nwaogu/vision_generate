"""
client.py
---------
Technical Phase — API & UI

A lightweight Streamlit front end that sends prompts to the FastAPI
`/generate/image` endpoint and renders the returned PNG bytes directly with
`st.image(response.content)` -- no file is ever saved to disk on the client
side either; the bytes go straight from the HTTP response into the widget.

Run with:
    streamlit run client.py

Make sure `uvicorn main:app` is already running (default: http://localhost:8000).
"""

import time

import requests
import streamlit as st

API_URL = "http://localhost:8000/generate/image"

st.set_page_config(page_title="Tiny-SD Creative Studio", page_icon="🎨", layout="centered")

st.title("🎨 Tiny-SD Creative Studio")
st.caption(
    "A minimal chat-style interface for the segmind/tiny-sd text-to-image "
    "service. Type a prompt, hit Generate, and the image streams back from "
    "the FastAPI backend as raw PNG bytes -- no temp files, client or server side."
)

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: {prompt, negative_prompt, image_bytes, elapsed}

with st.sidebar:
    st.header("Generation settings")
    negative_prompt = st.text_area(
        "Negative prompt",
        value="blurry, low quality, watermark, text, extra limbs, deformed",
        help="Concepts the model should avoid. Important for quality control "
             "and brand safety -- see README.md.",
    )
    num_inference_steps = st.slider("Inference steps", min_value=5, max_value=75, value=25)
    guidance_scale = st.slider("Guidance scale", min_value=1.0, max_value=15.0, value=7.5)
    seed_enabled = st.checkbox("Use fixed seed", value=False)
    seed = st.number_input("Seed", value=42, step=1) if seed_enabled else None

# Chat-style prompt input
prompt = st.chat_input("Describe the image you want to generate...")

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})

    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
    }

    with st.spinner("Generating image..."):
        start = time.perf_counter()
        try:
            response = requests.post(API_URL, json=payload, timeout=300)
            response.raise_for_status()
            elapsed = time.perf_counter() - start
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "image_bytes": response.content,
                    "elapsed": elapsed,
                    "prompt": prompt,
                }
            )
        except requests.exceptions.RequestException as exc:
            st.session_state.history.append(
                {"role": "assistant", "error": f"Request failed: {exc}"}
            )

# Render conversation history
for turn in st.session_state.history:
    if turn.get("role") == "user":
        with st.chat_message("user"):
            st.write(turn["content"])
    else:
        with st.chat_message("assistant"):
            if "error" in turn:
                st.error(turn["error"])
            else:
                # Render the raw PNG bytes directly -- no local file written.
                st.image(turn["image_bytes"], caption=turn["prompt"])
                st.caption(f"Generated in {turn['elapsed']:.2f}s")
