import os
import pandas as pd
import librosa
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

META_PATH = "data/commonvoice-hi/validated.tsv"
AUDIO_DIR = "data/commonvoice-hi/clips"

os.makedirs("plots_commonvoice", exist_ok=True)
os.makedirs("audit_commonvoice", exist_ok=True)

df = pd.read_csv(META_PATH, sep="\t")
df = df[df["gender"].notna()]

print("Total labeled clips:", len(df))


def extract_features(path):
    try:
        y, sr = librosa.load(os.path.join(AUDIO_DIR, path), sr=None)
        if len(y) == 0:
            return 0, 0, 0

        pitches, _ = librosa.piptrack(y=y, sr=sr)
        pitches = pitches[pitches > 0]
        pitch = np.mean(pitches) if len(pitches) > 0 else 0

        duration = librosa.get_duration(y=y, sr=sr)
        energy = np.mean(y*y)

        return pitch, duration, energy
    except:
        return 0, 0, 0


records = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    p, d, e = extract_features(row["path"])
    records.append({
        "gender": row["gender"],
        "pitch": p,
        "duration": d,
        "energy": e
    })

feat_df = pd.DataFrame(records)

feat_df.to_csv("audit_commonvoice/commonvoice_hi_audit.csv", index=False)

# 🔥 PLOTS
plt.figure(figsize=(8,6))
feat_df.boxplot(column="pitch", by="gender")
plt.title("Pitch by Gender (Common Voice Hindi)")
plt.suptitle("")
plt.savefig("plots_commonvoice/fairness_plot.pdf")

print("✅ Audit + plots done")