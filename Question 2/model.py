import torch
import torch.nn as nn

class BaselineCNN(nn.Module):
    def __init__(self, n_mels=80, seq_len=200, num_speakers=10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc = nn.Linear(32, num_speakers)
    
    def forward(self, x):
        x = self.encoder(x).squeeze(-1).squeeze(-1)
        out = self.fc(x)
        return out

class DisentangledCNN(nn.Module):
    def __init__(self, n_mels=80, seq_len=200, speaker_dim=32, env_dim=32, num_speakers=10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.speaker_fc = nn.Linear(32, speaker_dim)
        self.env_fc = nn.Linear(32, env_dim)
        self.decoder = nn.Linear(speaker_dim + env_dim, n_mels)  # reconstruction
        self.spk_classifier = nn.Linear(speaker_dim, num_speakers)
    
    def forward(self, x):
        x_enc = self.encoder(x).squeeze(-1).squeeze(-1)
        z_s = self.speaker_fc(x_enc)
        z_e = self.env_fc(x_enc)
        x_hat = self.decoder(torch.cat([z_s, z_e], dim=1))
        spk_pred = self.spk_classifier(z_s)
        return x_hat, spk_pred, z_s, z_e