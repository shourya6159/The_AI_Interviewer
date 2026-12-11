import torch
import torch.nn as nn
from torchvision import transforms
import sounddevice as sd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import io
from pathlib import Path
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. LIGHTWEIGHT MODEL ARCHITECTURE
# ==========================================
class TinyCNN(nn.Module):
    def __init__(self,input_shape,hidden_units,output_shape):
        super().__init__()
        self.conv_block_1=nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.conv_block_2=nn.Sequential(
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*256, out_features=output_shape)
        )

    def forward(self,x):
        x=self.conv_block_1(x)
        x=self.conv_block_2(x)
        x=self.classifier(x)
        return x

# ==========================================
# 2. SETUP AND LOAD MODEL
# ==========================================
CLASSES = ["garbage", "like", "nothing", "umm"]

# Resolved next to this file so the integrator can import this module from any folder.
WEIGHTS_PATH = Path(__file__).resolve().parent / "tiny_cnn_weights.pth"

model = TinyCNN(1,15,4)
model.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
model.eval()

data_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

# ==========================================
# 3. LIVE AUDIO PIPELINE (LIGHTWEIGHT)
# ==========================================
TARGET_SR = 22050
DURATION = 1.0
STEP = 0.25     # 👈 THE STRADDLE FIX: Slide forward by 0.25 seconds (75% overlap)

# The integrator sets this to False so it doesn't write a PNG 4 times a second.
SAVE_DEBUG_SPECTROGRAM = True

def audio_to_tensor(audio_data):
    S = librosa.feature.melspectrogram(y=audio_data, sr=TARGET_SR, n_mels=64, n_fft=1024, hop_length=345)
    S_dB = librosa.power_to_db(S, ref=1.0)

    fig = plt.figure(figsize=(1, 1), dpi=64)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    fig.add_axes(ax)

    ax.imshow(S_dB, cmap='gray', origin='lower', aspect='auto')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=64)
    if SAVE_DEBUG_SPECTROGRAM:
        fig.savefig("live_debug_spectrogram.png", format='png', dpi=64)
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).convert('RGB')
    tensor = data_transform(img).unsqueeze(0)
    return tensor

# ==========================================
# 4. THE CONTINUOUS SLIDING WINDOW LOOP
# ==========================================
VOLUME_THRESHOLD = 0.005
CONFIDENCE_THRESHOLD = 0.6

# 👈 NEW: The Cooldown Timers
COOLDOWN_LIMIT = 4   # 4 frames * 0.25s step = 1.0 seconds of blindness after a detection

def run_stream(stop_event=None, on_detect=None, verbose=True):
    """
    The live sliding-window loop.

    Run directly (python stream_audio_fast.py) it prints every step, as before.
    The integrator runs this same loop in a background thread with
    verbose=False: only LIKE / UMM detections are printed, each one is passed
    to on_detect(label, confidence), and the loop ends when stop_event is set.
    """
    buffer = np.zeros(int(TARGET_SR * DURATION), dtype='float32')
    chunk_size = int(TARGET_SR * STEP)

    cooldown_frames = 0

    def log(message):
        if verbose:
            print(message, flush=True)

    with sd.InputStream(samplerate=TARGET_SR, channels=1, dtype='float32', blocksize=chunk_size) as stream:
        while stop_event is None or not stop_event.is_set():
            # 1. Read the next 0.25 seconds
            chunk, overflowed = stream.read(chunk_size)
            chunk = chunk.flatten()

            # 2. Slide the buffer
            buffer = np.roll(buffer, -len(chunk))
            buffer[-len(chunk):] = chunk

            # 👈 NEW: Manage the cooldown timer
            if cooldown_frames > 0:
                cooldown_frames -= 1
                log("Listening... [ COOLDOWN ACTIVE - Ignoring overlaps ]")
                continue

            # 3. Check the Noise Gate
            volume = np.sqrt(np.mean(buffer**2))
            if volume < VOLUME_THRESHOLD:
                log(f"Listening... [ NOTHING ] (Silenced by gate, vol: {volume:.4f})")
                continue

            # 4. Convert and Predict
            input_tensor = audio_to_tensor(buffer)

            with torch.inference_mode():
                logits = model(input_tensor)
                predicted_class_idx = torch.argmax(logits, dim=1).item()
                confidence = torch.softmax(logits, dim=1)[0][predicted_class_idx].item()

            predicted_label = CLASSES[predicted_class_idx]

            # 5. Output Logic
            if confidence < CONFIDENCE_THRESHOLD:
                log(f"Listening... [ IGNORED - Low Confidence: {predicted_label} at {confidence*100:.1f}% ]")
            else:
                if predicted_label == "nothing":
                     log(f"Listening... [ {predicted_label.upper()} ] (vol: {volume:.4f})")
                elif predicted_label == "garbage":
                     log(f"Listening... [ IGNORED - GARBAGE/SPEECH ] ({confidence*100:.1f}%)")
                else:
                     if verbose:
                         print(f"Listening... [ *** {predicted_label.upper()} *** ] ({confidence*100:.1f}%)", flush=True)
                     else:
                         print(f"\n[Audio CNN] {predicted_label.upper()} detected ({confidence*100:.1f}%)", flush=True)

                     if on_detect is not None:
                         on_detect(predicted_label, confidence)

                     # 👈 NEW: Trigger the cooldown so we don't count the exact same 'umm' 4 times in a row
                     cooldown_frames = COOLDOWN_LIMIT


if __name__ == "__main__":
    print("\n🎙️ Starting CONTINUOUS Sliding Audio Stream...")
    print("Press Ctrl+C to stop.\n")

    try:
        run_stream()
    except KeyboardInterrupt:
        print("\nLive listening stopped.")
