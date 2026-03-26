import os
from privacymodule import transform_voice
from tqdm import tqdm

INPUT_DIR = "data/commonvoice-hi/clips"
OUTPUT_DIR = "examples/transformed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".mp3")]

for f in tqdm(files[:200]):  # limit to 200 for speed
    inp = os.path.join(INPUT_DIR, f)
    out = os.path.join(OUTPUT_DIR, f.replace(".mp3", ".wav"))

    transform_voice(inp, out, "female_young")

print("✅ Privacy transformation done")