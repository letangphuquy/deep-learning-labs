import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from vanilla_rnn import VanillaRNN

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'outputs'), exist_ok=True)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sine_wave_results.png')


def generate_sine_data(n_points=200, seq_len=20):
    """Generate sliding-window sequences from a sine wave."""
    t = np.linspace(0, 4 * np.pi, n_points)
    wave = np.sin(t)

    X_list, Y_list = [], []
    for i in range(n_points - seq_len):
        X_list.append(wave[i: i + seq_len])
        Y_list.append(wave[i + 1: i + seq_len + 1])

    X = np.array(X_list)  # (N, seq_len)
    Y = np.array(Y_list)  # (N, seq_len)
    return X, Y, wave, t


def train_numpy_rnn(X, Y, hidden_size=16, epochs=100, lr=0.001):
    """Train the NumPy VanillaRNN on the sine wave task."""
    rnn = VanillaRNN(input_size=1, hidden_size=hidden_size, output_size=1)
    losses = []

    N = X.shape[0]
    for epoch in range(epochs):
        epoch_loss = 0.0
        for i in range(N):
            x_seq = X[i].reshape(-1, 1)  # (seq_len, 1)
            y_seq = Y[i].reshape(-1, 1)  # (seq_len, 1)
            loss = rnn.train_step(x_seq, y_seq, lr=lr)
            epoch_loss += loss
        losses.append(epoch_loss / N)

        if (epoch + 1) % 20 == 0:
            print(f"[NumPy RNN] Epoch {epoch + 1}/{epochs}  loss={losses[-1]:.6f}")

    return rnn, losses


def predict_numpy_rnn(rnn, X):
    """Run inference with the NumPy RNN."""
    preds = []
    for i in range(X.shape[0]):
        x_seq = X[i].reshape(-1, 1)
        ys = rnn.forward(x_seq)
        preds.append(ys[-1, 0])
    return np.array(preds)


# -----------------------------------------------------------------
# PyTorch equivalent
# -----------------------------------------------------------------
class TorchRNN(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.rnn(x)           # (batch, seq_len, hidden_size)
        out = self.fc(out)             # (batch, seq_len, output_size)
        return out


def train_torch_rnn(X, Y, hidden_size=16, epochs=100, lr=0.001):
    """Train the PyTorch nn.RNN on the sine wave task."""
    model = TorchRNN(hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # (N, seq_len, 1)
    Y_t = torch.tensor(Y, dtype=torch.float32).unsqueeze(-1)  # (N, seq_len, 1)

    losses = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(X_t)
        loss = criterion(preds, Y_t)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 20 == 0:
            print(f"[PyTorch RNN] Epoch {epoch + 1}/{epochs}  loss={losses[-1]:.6f}")

    return model, losses


def predict_torch_rnn(model, X):
    """Run inference with the PyTorch model (last-step prediction)."""
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
    with torch.no_grad():
        preds = model(X_t)          # (N, seq_len, 1)
    return preds[:, -1, 0].numpy()


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------
def main():
    print("Generating sine wave data ...")
    X, Y, wave, t = generate_sine_data(n_points=200, seq_len=20)
    N = X.shape[0]

    print("\n--- Training NumPy VanillaRNN ---")
    numpy_rnn, numpy_losses = train_numpy_rnn(X, Y, hidden_size=16, epochs=100, lr=0.001)

    print("\n--- Training PyTorch nn.RNN ---")
    torch_model, torch_losses = train_torch_rnn(X, Y, hidden_size=16, epochs=100, lr=0.001)

    # Predictions for the full window set
    numpy_preds = predict_numpy_rnn(numpy_rnn, X)
    torch_preds = predict_torch_rnn(torch_model, X)

    # Ground-truth targets (last step of each window)
    true_vals = Y[:, -1]

    # -----------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Sine Wave Prediction — NumPy RNN vs PyTorch RNN", fontsize=14, fontweight='bold')

    # Loss curves
    ax = axes[0, 0]
    ax.plot(numpy_losses, color='steelblue', label='NumPy RNN')
    ax.set_title("NumPy RNN — Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(torch_losses, color='darkorange', label='PyTorch RNN')
    ax.set_title("PyTorch RNN — Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Predictions
    x_axis = np.arange(N)

    ax = axes[1, 0]
    ax.plot(x_axis, true_vals, label='Ground Truth', color='black', linewidth=1.5)
    ax.plot(x_axis, numpy_preds, label='NumPy RNN Pred', color='steelblue', linestyle='--', linewidth=1.2)
    ax.set_title("NumPy RNN — Predictions vs Ground Truth")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(x_axis, true_vals, label='Ground Truth', color='black', linewidth=1.5)
    ax.plot(x_axis, torch_preds, label='PyTorch RNN Pred', color='darkorange', linestyle='--', linewidth=1.2)
    ax.set_title("PyTorch RNN — Predictions vs Ground Truth")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=120)
    print(f"\nPlot saved to: {OUTPUT_PATH}")
    plt.close()


if __name__ == '__main__':
    main()
