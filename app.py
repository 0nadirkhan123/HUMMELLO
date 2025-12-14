import streamlit as st
import requests, io
from PIL import Image

# ---------------------------------------------
# SET YOUR BACKEND URL HERE
# ---------------------------------------------
BACKEND_URL = "https://d40ad675f97b.ngrok-free.app"

# ---------------------------------------------
# STREAMLIT UI
# ---------------------------------------------
st.title("🎵 Hummello — AI Melody-to-Bansuri Generator")

uploaded = st.file_uploader("Upload a humming .wav file", type=["wav"])

if uploaded:
    original_audio_bytes = uploaded.getvalue()

    files = {"file": (uploaded.name, original_audio_bytes, "audio/wav")}
    st.info("Uploading to backend…")

    # UPLOAD TO BACKEND
    r = requests.post(BACKEND_URL + "/upload", files=files)

    if r.status_code == 200:
        path = r.json().get("path")
        st.success(f"Uploaded: {uploaded.name}")

        # RUN INFERENCE BUTTON
        if st.button("Generate Output 🎼"):
            with st.spinner("Generating bansuri output…"):
                r2 = requests.post(BACKEND_URL + "/infer", json={"path": path})

            if r2.status_code == 200:
                out_path = r2.json()["out_path"]
                mel_npy = r2.json()["mel_npy"]

                st.success("Generation complete!")

                # =====================
                # MEL PNG DISPLAY
                # =====================
                st.subheader("Mel Spectrogram (Decoder Output)")
                r3 = requests.get(BACKEND_URL + "/mel_png", params={"mel": mel_npy})

                if r3.status_code == 200:
                    img = Image.open(io.BytesIO(r3.content))
                    st.image(img)

                # =====================
                # GENERATED AUDIO
                # =====================
                st.subheader("🎶 Generated Bansuri Output")
                r4 = requests.get(BACKEND_URL + "/download", params={"p": out_path})

                if r4.status_code == 200:
                    st.audio(r4.content, format="audio/wav")
                else:
                    st.error("Could not download generated audio.")

                # =====================
                # ORIGINAL HUMMING
                # =====================
                st.subheader("🎤 Original Humming Input")
                st.audio(original_audio_bytes, format="audio/wav")

            else:
                st.error("Inference failed: " + r2.text)

    else:
        st.error("Upload failed: " + r.text)
