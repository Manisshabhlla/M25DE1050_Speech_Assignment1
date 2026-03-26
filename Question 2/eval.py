# eval.py
import torch
from torch.utils.data import DataLoader
from model import BaselineCNN, DisentangledCNN
from dataset import SyntheticAudioDataset
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np

def evaluate_model(model, dataset, device, disentangled=False):
    loader = DataLoader(dataset, batch_size=8)
    model.to(device)
    model.eval()
    all_labels = []
    all_embeddings = []

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if disentangled:
                _, spk_pred, z_s, z_e = model(x)
                emb = z_s.cpu().numpy()
            else:
                spk_pred = model(x)
                emb = model.encoder(x).squeeze(-1).squeeze(-1).cpu().numpy()
                correct += (spk_pred.argmax(dim=1) == y).sum().item()
                total += y.size(0)
            all_embeddings.append(emb)
            all_labels.append(y.cpu().numpy())

    all_embeddings = np.vstack(all_embeddings)
    all_labels = np.hstack(all_labels)

    # t-SNE plot
    tsne = TSNE(n_components=2)
    emb_2d = tsne.fit_transform(all_embeddings)
    plt.figure(figsize=(8,6))
    plt.scatter(emb_2d[:,0], emb_2d[:,1], c=all_labels, cmap='tab10')
    plt.colorbar()
    plt.savefig("results/embeddings_tsne.png")
    print("t-SNE plot saved in results/()")

    if not disentangled:
        acc = correct / total if total > 0 else 0
        print(f"BaselineCNN Accuracy: {acc*100:.2f}%")
    else:
        acc = correct / total if total > 0 else 0
        print(f"DisentangledCNN Accuracy: {acc*100:.2f}%")

if __name__=="__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dataset = SyntheticAudioDataset(num_samples=200)

    baseline = BaselineCNN(n_mels=80, seq_len=200, num_speakers=40)
    disentangled = DisentangledCNN(n_mels=80, speaker_dim=32, env_dim=32, num_speakers=40)

    baseline.load_state_dict(torch.load("results/baseline_epoch3.pt"))
    disentangled.load_state_dict(torch.load("results/disentangled_epoch3.pt"))

    print("Evaluating BaselineCNN")
    evaluate_model(baseline, dataset, device, disentangled=False)
    print("Evaluating DisentangledCNN")
    evaluate_model(disentangled, dataset, device, disentangled=True)