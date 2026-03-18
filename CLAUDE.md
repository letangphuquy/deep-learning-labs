# CLAUDE.md — Project Context for Claude Code

## Project Purpose

This is a deep learning lab (Lab 4a) on RNN fundamentals, designed for students. It includes:
- A reference NumPy implementation of Vanilla RNN
- A Streamlit interactive learning tool with quiz/mini-games
- A guided Jupyter notebook with student TODO blocks
- Demo scripts for sine wave and character-level text generation tasks

---

## Architecture

### Core Module
- **`vanilla_rnn.py`** — The canonical NumPy `VanillaRNN` class. All other files import from here via `sys.path.insert(0, root)`. Do not rename or move this file.

### Tasks (in `tasks/`)
Each task file does `sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))` to import `vanilla_rnn`. Both save outputs to `outputs/` (auto-created with `os.makedirs`).

### Streamlit App (`app.py`)
Multi-page app using `st.sidebar.radio`. Pages: Theory, Visualizer, Quiz, Forward Pass Game, Gradient Detective. All inter-page state is in `st.session_state`. The app imports `VanillaRNN` directly.

### Notebook (`notebook/lab4a_rnn.ipynb`)
13 cells. Student-facing: contains `# TODO` blocks intentionally left incomplete. The reference implementation is in `vanilla_rnn.py` — do not "fix" the TODOs in the notebook.

---

## Key Conventions

- **NumPy shapes:** inputs `X` are `(T, input_size)`, outputs `(T, output_size)`. Hidden state `h_t` is `(hidden_size,)`.
- **Gradient norms** are stored as a Python list in `self.grad_norms` after each `backward()` call, ordered from **t=0 to t=T-1** (earliest to latest timestep). This means index 0 = earliest, which typically shows the smallest gradient (vanishing effect).
- **Gradient clipping** is global norm clipping across all parameters combined, threshold default `clip_value=5.0`.
- **Outputs directory:** `outputs/` is gitignored-by-convention (not committed). Scripts create it on demand.

---

## Student-Facing vs Instructor-Facing Files

| File | Audience | Notes |
|------|----------|-------|
| `notebook/lab4a_rnn.ipynb` | Students | Has TODO blocks — do not complete them |
| `app.py` | Students | Interactive learning tool |
| `vanilla_rnn.py` | Instructor reference | Full working implementation |
| `tasks/*.py` | Demo / grading reference | Full working implementations |

---

## Running the Project

```bash
# Install dependencies
pip install -r requirements.txt

# Student learning tool
streamlit run app.py

# Guided lab notebook
jupyter notebook notebook/lab4a_rnn.ipynb

# Demo scripts
python tasks/sine_wave_task.py
python tasks/char_rnn_task.py
```

---

## Common Tasks for Claude

- **Adding quiz questions:** Edit the `QUESTIONS` list in `app.py` under the `"❓ Quiz"` page block. Each entry is a dict with keys: `question`, `options` (list of 4), `answer_index` (0-based int), `explanation`.
- **Adding a new mini-game:** Add a new page option to the `st.sidebar.radio` call and implement as an `elif` block. Use `st.session_state` for all persistent state.
- **Modifying the RNN cell formula:** Change `vanilla_rnn.py` → `forward()`. Update the LaTeX in `app.py` Theory page and `notebook/lab4a_rnn.ipynb` Cell 2 to match.
- **Adding a new task:** Create `tasks/new_task.py`, add the sys.path insert at the top, import `VanillaRNN`, save outputs to `outputs/`.
