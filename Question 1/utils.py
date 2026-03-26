import numpy as np

# -------------------------
# RMSE FUNCTION
# -------------------------
def rmse(pred, true):
    return np.sqrt(np.mean((np.array(pred) - np.array(true))**2))


# -------------------------
# PRE-EMPHASIS
# -------------------------
def pre_emphasis(signal, alpha=0.97):
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])


# -------------------------
# WINDOW FUNCTIONS
# -------------------------
def get_window(window_type, N):
    if window_type == "hamming":
        return np.hamming(N)
    elif window_type == "hanning":
        return np.hanning(N)
    elif window_type == "rectangular":
        return np.ones(N)
    else:
        raise ValueError("Invalid window type")


# -------------------------
# FFT POWER SPECTRUM
# -------------------------
def fft_power(frames, NFFT=512):
    mag = np.absolute(np.fft.rfft(frames, NFFT))
    return (1.0 / NFFT) * (mag ** 2)