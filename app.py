import streamlit as st
import os
from pipeline import run_pipeline
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================
# 🎨 PAGE CONFIG
# ==============================

st.set_page_config(page_title="Voice Style Transfer", layout="centered")

st.title("🎤 Voice Style Transfer App")

# ==============================
# 📤 UPLOAD SONG
# ==============================

uploaded_file = st.file_uploader("Upload a song", type=["wav", "mp3"])

# ==============================
# 🎛️ VOICE SELECTION
# ==============================

voice_option = st.selectbox(
    "Select Target Voice",
    ["SID", "Hiphop Tamizha", "Shreya Ghoshal"]
)

# ==============================
# 🚀 RUN BUTTON
# ==============================

if st.button("🚀 Convert Voice"):

    if uploaded_file is None:
        st.warning("Please upload a file first!")
    else:
        # Save uploaded file
        input_path = os.path.join(BASE_DIR, "test_song.wav")

        with open(input_path, "wb") as f:
            f.write(uploaded_file.read())

        st.success("✅ File uploaded successfully!")

        # ==============================
        # 🔄 RUN PIPELINE
        # ==============================

        with st.spinner("Processing... This may take a while ⏳"):
            output_audio, spec_file = run_pipeline(input_path, voice_option)

        st.success("🎉 Conversion Completed!")

        # ==============================
        # 📊 SHOW SPECTROGRAM
        # ==============================

        st.subheader("📊 Spectrogram Preview")

        # 🔍 DEBUG
        st.write("Spectrogram path:", spec_file)
        st.write("Exists:", os.path.exists(spec_file))

        try:
            if not os.path.exists(spec_file):
                st.error("Spectrogram file not found!")
            else:
                data = np.load(spec_file, allow_pickle=True)

                st.write("Shape:", data.shape)

                fig, ax = plt.subplots()

                # Handle shape properly
                if len(data.shape) == 3:
                    ax.imshow(data[0], aspect='auto', origin='lower')
                else:
                    ax.imshow(data, aspect='auto', origin='lower')

                ax.set_title("Mel Spectrogram")

                st.pyplot(fig)

        except Exception as e:
            st.error(f"Error displaying spectrogram: {e}")

        # ==============================
        # 🔊 AUDIO OUTPUT
        # ==============================

        st.subheader("🎧 Output Audio")
        st.audio(output_audio)

        # ==============================
        # ⬇️ DOWNLOAD BUTTON
        # ==============================

        with open(output_audio, "rb") as f:
            st.download_button(
                label="⬇️ Download Output",
                data=f,
                file_name=os.path.basename(output_audio),
                mime="audio/mp3"
            )