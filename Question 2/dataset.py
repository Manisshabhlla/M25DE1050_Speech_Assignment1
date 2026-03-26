import os
import torch
from torch.utils.data import Dataset
import librosa
import numpy as np

class LibriSpeechDataset(Dataset):
    def __init__(self, root_dir, sr=16000, n_mels=80, noise_dir=None):
        self.root_dir = root_dir
        self.sr = sr
        self.n_mels = n_mels
        self.file_list = []
        self.labels = []
        speakers = sorted(os.listdir(root_dir))
        self.speaker_map = {spk: idx for idx, spk in enumerate(speakers)}
        self.num_speakers = len(speakers)
        for speaker in speakers:
            spk_dir = os.path.join(root_dir, speaker)
            for chapter in os.listdir(spk_dir):
                chap_dir = os.path.join(spk_dir, chapter)
                for file in os.listdir(chap_dir):
                    if file.endswith(".flac"):
                        self.file_list.append(os.path.join(chap_dir, file))
                        self.labels.append(self.speaker_map[speaker])
        self.noise_dir = noise_dir

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        y, _ = librosa.load(path, sr=self.sr)
        if self.noise_dir:
            noise_file = np.random.choice(os.listdir(self.noise_dir))
            noise, _ = librosa.load(os.path.join(self.noise_dir, noise_file), sr=self.sr)
            rms_y = np.sqrt(np.mean(y**2))
            rms_n = np.sqrt(np.mean(noise**2))
            y = y + noise * (rms_y / (rms_n + 1e-8))
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=self.n_mels)
        log_mel = librosa.power_to_db(mel)
        max_len = 200
        if log_mel.shape[1] < max_len:
            pad_width = max_len - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0,0),(0,pad_width)), mode='constant')
        else:
            log_mel = log_mel[:, :max_len]
        return torch.tensor(log_mel).unsqueeze(0), self.labels[idx]
    
class SyntheticAudioDataset(Dataset):
    def __init__(self, num_samples=1000, n_mels=80, seq_len=200, num_speakers=10):
        self.data = np.random.randn(num_samples, 1, n_mels, seq_len).astype(np.float32)
        self.labels = np.random.randint(0, num_speakers, size=num_samples)
        self.num_speakers = num_speakers
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx]), torch.tensor(self.labels[idx])