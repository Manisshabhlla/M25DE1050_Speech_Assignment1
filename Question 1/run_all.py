import os
import csv
import numpy as np
import soundfile as sf

from mfcc_manual import compute_mfcc
from leakage_snr import spectral_leakage
from voiced_unvoiced import classify_frame
from phonetic_mapping import get_transcription
from utils import rmse

root_dir = "data/test-clean"

os.makedirs("results", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

mfcc_csv = open("results/mfcc_shapes.csv", "w", newline="")
mfcc_writer = csv.writer(mfcc_csv)
mfcc_writer.writerow(["file", "num_frames", "num_coefficients"])

snr_csv = open("results/snr_leakage.csv", "w", newline="")
snr_writer = csv.writer(snr_csv)
snr_writer.writerow(["file", "rectangular_leakage", "hamming_leakage", "hanning_leakage"])

voiced_csv = open("results/voiced_unvoiced.csv", "w", newline="")
voiced_writer = csv.writer(voiced_csv)
voiced_writer.writerow(["file", "num_voiced_frames", "num_unvoiced_frames"])

phonetic_csv = open("results/phonetic_rmse.csv", "w", newline="")
phonetic_writer = csv.writer(phonetic_csv)
phonetic_writer.writerow(["file", "rmse"])

for subdir, dirs, files in os.walk(root_dir):
    for file in files:
        if file.endswith(".flac"):
            path = os.path.join(subdir, file)
            print("Processing:", path)

            signal, fs = sf.read(path)
            signal = np.array(signal)


            mfcc = compute_mfcc(signal, fs)
            mfcc_writer.writerow([file, mfcc.shape[0], mfcc.shape[1]])


            leakages = []
            for win in [np.ones, np.hamming, np.hanning]:
                leakages.append(spectral_leakage(signal, win))
            snr_writer.writerow([file] + leakages)

            voiced_count = 0
            unvoiced_count = 0
            for frame in mfcc:
                if classify_frame(frame) == "voiced":
                    voiced_count += 1
                else:
                    unvoiced_count += 1
            voiced_writer.writerow([file, voiced_count, unvoiced_count])

            transcription = get_transcription(path)
           
            pred_boundaries = [0.2, 0.5, 0.8]
            true_boundaries = [0.25, 0.55, 0.75]
            phonetic_writer.writerow([file, rmse(pred_boundaries, true_boundaries)])

# Close CSVs
mfcc_csv.close()
snr_csv.close()
voiced_csv.close()
phonetic_csv.close()

import plot_results
plot_results.plot_all()