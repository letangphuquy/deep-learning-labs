# Lab 4a: RNN Fundamentals

A hands-on deep learning lab covering Vanilla RNN implementation from scratch, BPTT, vanishing gradients, and practical applications — with an interactive Streamlit learning tool for students.

---

## Project Structure

```
dl-lab4a-RNN/
├── vanilla_rnn.py          # Core NumPy VanillaRNN (forward pass, BPTT, gradient clipping)
├── app.py                  # Streamlit guiding software for students
├── requirements.txt        # Python dependencies
├── tasks/
│   ├── sine_wave_task.py   # Sine wave prediction: manual RNN vs PyTorch
│   └── char_rnn_task.py    # Character-level text generation
├── notebook/
│   └── lab4a_rnn.ipynb     # Guided lab notebook with TODO blocks for students
└── outputs/                # Generated plots and text (auto-created on first run)
```

---

## Setup

### 1. Create and activate a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt once activated.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**Requirements:** `numpy`, `torch`, `matplotlib`, `streamlit`, `jupyter`

> To deactivate the virtual environment when done: run `deactivate`

---

## Running the Lab

### 1. Interactive Student Tool (Streamlit App)

```bash
streamlit run app.py
```

Opens in your browser at `http://localhost:8501`. The app has 5 sections:

| Page | Description |
|------|-------------|
| 📚 Theory | RNN cell formula, hidden state, BPTT, vanishing gradients, gradient clipping — with LaTeX and explanations |
| 🔬 Visualizer | Adjust sequence length & hidden size, run a live RNN and see gradient norm plots |
| ❓ Quiz | 10-question MCQ covering all core RNN concepts, scored with explanations |
| 🎮 Forward Pass Game | Manually compute h_t from simple weights — check your answer, track your streak |
| 🎮 Gradient Detective | Predict whether/when gradients vanish, reveal the real result, session leaderboard |

---

### 2. Jupyter Notebook (Guided Lab)

```bash
jupyter notebook notebook/lab4a_rnn.ipynb
```

13-cell notebook walking through:
- RNN theory with LaTeX formulas
- `RNNCell` skeleton with `# TODO` blocks for students to implement
- Forward pass and BPTT implementation
- Sine wave training and gradient norm plots
- PyTorch `nn.RNN` comparison
- Reflection questions

---

### 3. Demo Scripts

**Sine wave prediction** (saves plot to `outputs/sine_wave_results.png`):
```bash
python tasks/sine_wave_task.py
```

**Character-level text generation** (saves to `outputs/char_rnn_results.txt`):

```bash
python tasks/char_rnn_task.py
```

---

### 4. Video Demo (Required Deliverable)

The lab requires a short video showing your RNN in action. Record your screen while running one of the demo scripts below.

**Option A — Sine wave prediction:**

```bash
python tasks/sine_wave_task.py
```

Then open and show `outputs/sine_wave_results.png` (loss curves + predictions vs ground truth).

**Option B — Character-level text generation:**

```bash
python tasks/char_rnn_task.py
```

Show the terminal output of generated text and `outputs/char_rnn_results.txt`.

**Recording tools (pick any):**

| OS | Tool | How |
| -- | ---- | --- |
| Windows | Xbox Game Bar | `Win + G` → Start recording |
| Windows | OBS Studio | Free, [obsproject.com](https://obsproject.com) |
| macOS | QuickTime Player | File → New Screen Recording |
| Any | OBS Studio | Free, cross-platform |

**What your video should include:**

1. Run the demo script in the terminal
2. Show the output plot or generated text
3. Briefly explain what the RNN learned (narration or text overlay)

Aim for **1–3 minutes**. Submit the video file alongside your completed notebook.

---

## Core Implementation

### VanillaRNN (`vanilla_rnn.py`)

```python
from vanilla_rnn import VanillaRNN
import numpy as np

rnn = VanillaRNN(input_size=1, hidden_size=16, output_size=1)

X = np.random.randn(30, 1)   # 30 timesteps, 1 feature
Y = np.random.randn(30, 1)   # targets

loss = rnn.train_step(X, Y, lr=0.01)
grad_norms = rnn.get_gradient_norms()  # list of gradient norms per timestep
```

**Key methods:**

| Method | Description |
|--------|-------------|
| `forward(X)` | Returns predictions `(T, output_size)`, caches hidden states |
| `backward(dY, clip_value=5.0)` | BPTT, applies gradient clipping, stores grad norms |
| `train_step(X, Y, lr)` | Full forward + backward + SGD update, returns MSE loss |
| `get_gradient_norms()` | Returns `[float]` of `‖dh_t‖` for each timestep |

---

## Lab Objectives

1. Implement `RNNCell`: `h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)`
2. Implement forward pass by looping over timesteps
3. Implement BPTT (Backpropagation Through Time) manually
4. Observe gradient magnitude decay across timesteps (vanishing gradient)
5. Apply gradient clipping
6. Apply to a sequence task (sine wave or character-level text)
7. Compare results against PyTorch `nn.RNN`

---

## Deliverables (Students)

- [ ] Completed `VanillaRNN` class with working forward and backward pass
- [ ] Plot: gradient magnitude vs timestep demonstrating vanishing gradients
- [ ] Video demo of text generation or sine wave prediction
