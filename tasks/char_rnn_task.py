import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from vanilla_rnn import VanillaRNN

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'outputs'), exist_ok=True)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'char_rnn_results.txt')

# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
TEXT = "hello world. to be or not to be that is the question. all that glitters is not gold."


# ---------------------------------------------------------------------------
# Vocabulary helpers
# ---------------------------------------------------------------------------
def build_vocab(text):
    chars = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}
    return chars, char_to_idx, idx_to_char


def one_hot(idx, vocab_size):
    v = np.zeros(vocab_size)
    v[idx] = 1.0
    return v


def text_to_sequences(text, char_to_idx, vocab_size, seq_len=10):
    """
    Convert text to sliding-window (X, Y) pairs of one-hot vectors.
    X[t] predicts Y[t] = X[t+1].
    """
    indices = [char_to_idx[c] for c in text]
    X_list, Y_list = [], []
    for i in range(len(indices) - seq_len):
        x_seq = np.array([one_hot(indices[i + t], vocab_size) for t in range(seq_len)])
        y_seq = np.array([one_hot(indices[i + t + 1], vocab_size) for t in range(seq_len)])
        X_list.append(x_seq)
        Y_list.append(y_seq)
    return X_list, Y_list


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_char_rnn(text, hidden_size=64, seq_len=10, epochs=200, lr=0.005):
    chars, char_to_idx, idx_to_char = build_vocab(text)
    vocab_size = len(chars)

    X_seqs, Y_seqs = text_to_sequences(text, char_to_idx, vocab_size, seq_len=seq_len)
    N = len(X_seqs)

    rnn = VanillaRNN(input_size=vocab_size, hidden_size=hidden_size, output_size=vocab_size)
    losses = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        # Shuffle order each epoch
        order = np.random.permutation(N)
        for i in order:
            loss = rnn.train_step(X_seqs[i], Y_seqs[i], lr=lr)
            epoch_loss += loss
        avg_loss = epoch_loss / N
        losses.append(avg_loss)

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}/{epochs}  avg_loss={avg_loss:.4f}")

    return rnn, chars, char_to_idx, idx_to_char, vocab_size, losses


# ---------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------
def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def generate_text(rnn, seed, char_to_idx, idx_to_char, vocab_size, n_chars=30, temperature=1.0):
    """
    Generate n_chars of text starting from seed string.
    Uses temperature-scaled softmax sampling.
    """
    generated = list(seed)

    # Build initial hidden state by running seed through the RNN
    seed_indices = [char_to_idx[c] for c in seed if c in char_to_idx]
    if not seed_indices:
        seed_indices = [0]

    # Prime the hidden state with the seed
    h = np.zeros(rnn.hidden_size)
    for idx in seed_indices:
        x_t = one_hot(idx, vocab_size)
        z = rnn.W_hh @ h + rnn.W_xh @ x_t + rnn.b_h
        h = np.tanh(z)

    # Now generate
    last_idx = seed_indices[-1]
    for _ in range(n_chars):
        x_t = one_hot(last_idx, vocab_size)
        z = rnn.W_hh @ h + rnn.W_xh @ x_t + rnn.b_h
        h = np.tanh(z)
        logits = rnn.W_hy @ h + rnn.b_y
        probs = softmax(logits / temperature)
        last_idx = np.random.choice(len(probs), p=probs)
        generated.append(idx_to_char[last_idx])

    return ''.join(generated)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("Character-level RNN — Training")
    print("=" * 60)
    print(f"Corpus ({len(TEXT)} chars): {TEXT}\n")

    rnn, chars, char_to_idx, idx_to_char, vocab_size, losses = train_char_rnn(
        TEXT,
        hidden_size=64,
        seq_len=10,
        epochs=200,
        lr=0.005,
    )

    print("\n--- Text Generation ---")
    seed = "hel"
    generated = generate_text(
        rnn, seed, char_to_idx, idx_to_char, vocab_size,
        n_chars=30, temperature=0.8,
    )
    print(f"Seed: '{seed}'")
    print(f"Generated: '{generated}'")

    # Save results
    lines = [
        "Character-level RNN Results",
        "=" * 40,
        f"Corpus: {TEXT}",
        f"Vocab size: {vocab_size}",
        f"Vocab chars: {''.join(chars)}",
        "",
        f"Training — final avg loss: {losses[-1]:.4f}",
        f"Loss history (every 50 epochs): "
        + ", ".join(f"{losses[i]:.4f}" for i in range(49, len(losses), 50)),
        "",
        f"Seed: '{seed}'",
        f"Generated text: '{generated}'",
    ]
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
