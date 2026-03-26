import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("graphs", exist_ok=True)

def plot_all():
    # Spectral leakage
    df = pd.read_csv("results/snr_leakage.csv")
    plt.figure(figsize=(10,5))
    plt.plot(df["file"], df["rectangular_leakage"], label="Rectangular")
    plt.plot(df["file"], df["hamming_leakage"], label="Hamming")
    plt.plot(df["file"], df["hanning_leakage"], label="Hanning")
    plt.xticks(rotation=90)
    plt.ylabel("Spectral Leakage")
    plt.title("Leakage comparison for all files")
    plt.legend()
    plt.tight_layout()
    plt.savefig("graphs/leakage_comparison.png")
    plt.close()

    # Voiced/Unvoiced ratio
    df_vu = pd.read_csv("results/voiced_unvoiced.csv")
    voiced_ratio = df_vu["num_voiced_frames"] / (df_vu["num_voiced_frames"] + df_vu["num_unvoiced_frames"])
    plt.figure(figsize=(10,5))
    plt.plot(df_vu["file"], voiced_ratio, label="Voiced ratio")
    plt.xticks(rotation=90)
    plt.ylabel("Voiced Ratio")
    plt.title("Voiced/Unvoiced ratio per file")
    plt.tight_layout()
    plt.savefig("graphs/voiced_unvoiced_ratio.png")
    plt.close()

    # RMSE
    df_rmse = pd.read_csv("results/phonetic_rmse.csv")
    plt.figure(figsize=(10,5))
    plt.plot(df_rmse["file"], df_rmse["rmse"], marker='o')
    plt.xticks(rotation=90)
    plt.ylabel("RMSE")
    plt.title("RMSE between manual and HuggingFace boundaries")
    plt.tight_layout()
    plt.savefig("graphs/rmse_per_file.png")
    plt.close()

plot_all()
print("Plots saved in 'graphs/' folder.")