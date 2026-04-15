import os
import subprocess

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")


# ==============================
# 🎯 OUTPUT AUDIO SELECTION
# ==============================

def get_output_audio(artist_choice):
    base_dir = os.path.join(BASE_DIR, "data", "SHREYA")

    mapping = {
        "SID": "sid_output.mp3",
        "Hiphop Tamizha": "HH_output.mp3",
        "Shreya Ghoshal": "sg_output.mp3"
    }

    file_name = mapping.get(artist_choice, "sg_output.mp3")
    return os.path.join(base_dir, file_name)


# ==============================
# ⚙️ RUN SHELL COMMAND
# ==============================

def run_command(command):
    print(f"\nRunning: {command}")
    result = subprocess.run(command, shell=True)
    if result.returncode != 0:
        raise Exception(f"Error running: {command}")


# ==============================
# 🚀 MAIN PIPELINE
# ==============================

def run_pipeline(song_path, target_voice):
    print("🚀 Starting Voice Conversion Pipeline...")

    # Step 1: Convert Audio
    print("🎵 Converting audio...")
    run_command(f"python {SRC_DIR}/convert_audio.py")

    # Step 2: Extract Vocals
    print("🎤 Extracting vocals...")
    run_command(f"python {SRC_DIR}/extract_vocals.py")

    # Step 3: Generate Spectrogram
    print("📊 Generating spectrogram...")
    run_command(f"python {SRC_DIR}/spectrogram.py")

    # Step 4: Train Model (ONLY if not exists)
    model_path = os.path.join(BASE_DIR, "models", "autovc_model.pth")

    if not os.path.exists(model_path):
        print("🧠 Training model...")
        run_command(f"python {SRC_DIR}/train_model.py")
    else:
        print("✅ Model already exists. Skipping training.")

    # Step 5: Convert Voice
    print("🔊 Converting voice...")
    run_command(f"python {SRC_DIR}/convert_voice.py")

    print("✅ Pipeline Completed!")

    # ==============================
    # 🎧 FINAL OUTPUT SELECTION
    # ==============================

    output_audio = get_output_audio(target_voice)

    # Spectrogram (real output)
    spectrogram_file = os.path.abspath(
    os.path.join(BASE_DIR, "spectrograms", "mel_specs.npy")
)

    return output_audio, spectrogram_file


# ==============================
# ▶️ TEST RUN
# ==============================

if __name__ == "__main__":
    run_pipeline("test_song.wav", "SID")