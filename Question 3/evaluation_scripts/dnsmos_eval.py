import numpy as np
import os
import librosa

def compute_embedding(file):
    y, sr = librosa.load(file, sr=None)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr), axis=1)
    return mfcc

def compute_fad(dir1, dir2, n_samples=50):
    emb1 = []
    emb2 = []

    for f in os.listdir(dir1)[:n_samples]:
        if f.endswith(".wav") or f.endswith(".mp3"):
            emb = compute_embedding(os.path.join(dir1, f))
            if not np.isnan(emb).any():
                emb1.append(emb)

    for f in os.listdir(dir2)[:n_samples]:
        if f.endswith(".wav") or f.endswith(".mp3"):
            emb = compute_embedding(os.path.join(dir2, f))
            if not np.isnan(emb).any():
                emb2.append(emb)

    if len(emb1) == 0 or len(emb2) == 0:
        raise ValueError("No valid embeddings found in one of the directories!")

    emb1 = np.array(emb1)
    emb2 = np.array(emb2)

    return np.linalg.norm(emb1.mean(axis=0) - emb2.mean(axis=0))


score = compute_fad("data/commonvoice-hi/clips", "examples/transformed")
print("FAD Score:", score)