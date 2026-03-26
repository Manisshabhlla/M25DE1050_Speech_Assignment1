import librosa
import numpy as np
import os

def simple_quality(file):
    y, sr = librosa.load(file, sr=None)
    return np.mean(np.abs(y))

scores = []

for f in os.listdir("examples/transformed")[:50]:
    if f.endswith(".wav"):
        scores.append(simple_quality(os.path.join("examples/transformed", f)))

print("Avg Quality Score:", np.mean(scores))