import numpy as np
import soundfile as sf

def spectral_leakage(signal, window):
    win_signal = signal * window(len(signal))
    spectrum = np.abs(np.fft.fft(win_signal))
    peak = np.max(spectrum)
    leakage = np.sum(spectrum) - peak
    return leakage / np.sum(spectrum)

def compute_snr(signal, noisy_signal):
    noise = noisy_signal - signal
    return 10 * np.log10(np.sum(signal**2) / np.sum(noise**2))
