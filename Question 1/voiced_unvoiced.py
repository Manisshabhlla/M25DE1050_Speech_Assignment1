import numpy as np
import soundfile as sf

def cepstrum(frame):
    spectrum = np.fft.fft(frame)
    log_spec = np.log(np.abs(spectrum) + 1e-10)
    return np.fft.ifft(log_spec).real

def classify_frame(frame):
    c = cepstrum(frame)
    low = np.sum(np.abs(c[:50]))
    high = np.sum(np.abs(c[50:200]))
    return "voiced" if high > low else "unvoiced"
