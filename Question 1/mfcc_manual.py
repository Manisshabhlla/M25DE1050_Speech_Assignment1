import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct
import soundfile as sf

def pre_emphasis(signal, alpha=0.97):
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])

def framing(signal, fs, frame_size=0.025, frame_stride=0.01):
    frame_len = int(frame_size * fs)
    frame_step = int(frame_stride * fs)
    num_frames = int(np.ceil(float(len(signal) - frame_len) / frame_step))
    pad_signal_length = num_frames * frame_step + frame_len
    z = np.zeros((pad_signal_length - len(signal)))
    signal = np.append(signal, z)
    indices = np.tile(np.arange(0, frame_len), (num_frames, 1)) + \
              np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    frames = signal[indices.astype(np.int32, copy=False)]
    return frames

def apply_window(frames):
    return frames * np.hamming(frames.shape[1])

def fft_power(frames, NFFT=512):
    mag = np.absolute(np.fft.rfft(frames, NFFT))
    return (1.0 / NFFT) * (mag ** 2)

def mel_filterbank(fs, NFFT, nfilt=26):
    low_mel = 0
    high_mel = 2595 * np.log10(1 + (fs/2)/700)
    mel_points = np.linspace(low_mel, high_mel, nfilt+2)
    hz_points = 700 * (10**(mel_points/2595) - 1)
    bins = np.floor((NFFT+1) * hz_points / fs)
    fbank = np.zeros((nfilt, int(NFFT/2 + 1)))
    for m in range(1, nfilt+1):
        f_m_minus = int(bins[m-1])
        f_m = int(bins[m])
        f_m_plus = int(bins[m+1])
        for k in range(f_m_minus, f_m):
            fbank[m-1, k] = (k - bins[m-1]) / (bins[m] - bins[m-1])
        for k in range(f_m, f_m_plus):
            fbank[m-1, k] = (bins[m+1] - k) / (bins[m+1] - bins[m])
    return fbank

def compute_mfcc(signal, fs):
    signal = pre_emphasis(signal)
    frames = framing(signal, fs)
    frames = apply_window(frames)
    power_spec = fft_power(frames)
    fbank = mel_filterbank(fs, 512)
    mel_energy = np.dot(power_spec, fbank.T)
    mel_energy = np.where(mel_energy == 0, np.finfo(float).eps, mel_energy)
    log_mel = np.log(mel_energy)
    mfcc = dct(log_mel, type=2, axis=1, norm='ortho')[:, :13]
    return mfcc