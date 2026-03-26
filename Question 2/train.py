import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import yaml
import matplotlib.pyplot as plt
from model import BaselineCNN, DisentangledCNN
from dataset import LibriSpeechDataset
import os

# ----------------------------
# Training function
# ----------------------------
def train_model(model, loader, config, disentangled=False):
    device = config['device']
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['training']['lr'])
    criterion_cls = nn.CrossEntropyLoss()

    epoch_losses = []
    epoch_accs = []

    for epoch in range(config['training']['epochs']):
        total_loss = 0
        correct = 0
        total = 0
        model.train()

        for x, y in loader:
            x, y = x.to(device), y.to(device)
            
            if disentangled:
                x_hat, spk_pred, z_s, z_e = model(x)
                z_s_norm = z_s / (z_s.norm(dim=1, keepdim=True) + 1e-8)
                z_e_norm = z_e / (z_e.norm(dim=1, keepdim=True) + 1e-8)
                ortho_loss = (z_s_norm * z_e_norm).sum(dim=1).pow(2).mean()
                loss = criterion_cls(spk_pred, y) + config['training']['alpha'] * ortho_loss
            else:
                spk_pred = model(x)
                loss = criterion_cls(spk_pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            # Accuracy
            preds = spk_pred.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        epoch_loss = total_loss / len(loader)
        epoch_acc = correct / total

        epoch_losses.append(epoch_loss)
        epoch_accs.append(epoch_acc)

        print(f"Epoch {epoch+1}, Loss: {epoch_loss:.2f}, Acc: {epoch_acc*100:.2f}%")
        if disentangled:
            torch.save(model.state_dict(), f"results/disentangled_epoch{epoch+1}.pt")
        else:
            torch.save(model.state_dict(), f"results/baseline_epoch{epoch+1}.pt")

    return epoch_losses, epoch_accs

# ----------------------------
# Main
# ----------------------------
if __name__=="__main__":
    os.makedirs("results", exist_ok=True)
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load dataset
    dataset = LibriSpeechDataset(
        root_dir=config['dataset']['path'],
        sr=16000,
        n_mels=config['dataset']['n_mels'],
        noise_dir=None
    )
    loader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=True)
    num_speakers = dataset.num_speakers

    # ----------------------------
    # Train BaselineCNN
    # ----------------------------
    print("Training BaselineCNN")
    baseline = BaselineCNN(n_mels=config['dataset']['n_mels'], seq_len=config['dataset']['seq_len'], num_speakers=num_speakers)
    baseline_losses, baseline_accs = train_model(baseline, loader, config, disentangled=False)

    # ----------------------------
    # Train DisentangledCNN
    # ----------------------------
    print("Training DisentangledCNN")
    disentangled = DisentangledCNN(
        n_mels=config['dataset']['n_mels'],
        speaker_dim=config['model']['speaker_embedding_dim'],
        env_dim=config['model']['env_embedding_dim'],
        num_speakers=num_speakers
    )
    disentangled_losses, disentangled_accs = train_model(disentangled, loader, config, disentangled=True)

    # ----------------------------
    # Plot comparison graphs
    # ----------------------------
    epochs = range(1, config['training']['epochs'] + 1)

    # Loss graph
    plt.figure()
    plt.plot(epochs, baseline_losses, 'o-', label='Baseline Loss')
    plt.plot(epochs, disentangled_losses, 's-', label='Disentangled Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.savefig("results/loss_comparison.png")
    print("Loss graph saved at results/loss_comparison.png")

    # Accuracy graph
    plt.figure()
    plt.plot(epochs, [a*100 for a in baseline_accs], 'o-', label='Baseline Accuracy')
    plt.plot(epochs, [a*100 for a in disentangled_accs], 's-', label='Disentangled Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training Accuracy Comparison')
    plt.legend()
    plt.savefig("results/accuracy_comparison.png")
    print("Accuracy graph saved at results/accuracy_comparison.png")