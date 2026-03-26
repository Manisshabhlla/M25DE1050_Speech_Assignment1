import soundfile as sf
import numpy as np

audio_path = "data/test-clean/61/70968/61-70968-0000.flac"

print("Loading audio...")

signal, sr = sf.read(audio_path)

signal = np.array(signal)

print("Loaded successfully!")
print("Shape:", signal.shape)
print("Sample Rate:", sr)