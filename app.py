import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

from vanilla_rnn import VanillaRNN

# ============================================================
# Page config
# ============================================================
st.set_page_config(
    page_title="RNN Fundamentals Lab",
    page_icon="🧠",
    layout="wide",
)

# ============================================================
# Sidebar navigation
# ============================================================
PAGES = [
    "📚 Theory",
    "🔬 Visualizer",
    "❓ Quiz",
    "🎮 Forward Pass Game",
    "🎮 Gradient Detective",
]

st.sidebar.title("🧠 RNN Lab Navigation")
page = st.sidebar.radio("Go to", PAGES)

# ============================================================
# ============================================================
# PAGE 1 — THEORY
# ============================================================
# ============================================================
if page == "📚 Theory":
    st.title("📚 RNN Theory")
    st.markdown("Expand each card to learn about RNN fundamentals.")

    with st.expander("1. RNN Cell Formula", expanded=False):
        st.markdown("### The Core Recurrence")
        st.latex(r"h_t = \tanh(W_{hh}\, h_{t-1} + W_{xh}\, x_t + b_h)")
        st.latex(r"y_t = W_{hy}\, h_t + b_y")
        st.markdown("""
**Term-by-term breakdown:**

| Symbol | Shape | Role |
|--------|-------|------|
| $x_t$ | `(input_size,)` | Input vector at timestep $t$ |
| $h_{t-1}$ | `(hidden_size,)` | Hidden state from previous timestep |
| $W_{xh}$ | `(hidden_size, input_size)` | Weights mapping input → hidden |
| $W_{hh}$ | `(hidden_size, hidden_size)` | Recurrent weights hidden → hidden |
| $b_h$ | `(hidden_size,)` | Bias for hidden state |
| $h_t$ | `(hidden_size,)` | New hidden state (memory) |
| $W_{hy}$ | `(output_size, hidden_size)` | Weights mapping hidden → output |
| $b_y$ | `(output_size,)` | Bias for output |
| $y_t$ | `(output_size,)` | Output prediction at timestep $t$ |

The same weights $W_{xh}$, $W_{hh}$, $W_{hy}$ are **shared across all timesteps** — this is what makes an RNN parameter-efficient.
        """)

    with st.expander("2. Hidden State", expanded=False):
        st.markdown("### Hidden State as Memory")
        st.markdown("""
The hidden state $h_t$ is the RNN's **working memory**. It is a compressed, fixed-size summary of all inputs seen up to and including timestep $t$.

**Key properties:**
- $h_0$ is typically initialized to the zero vector.
- At every step, $h_t$ is recomputed from the *previous* hidden state and the *current* input — this is the recurrence that gives RNNs their sequential processing ability.
- Because the same weights are applied at every step, the network learns **time-invariant patterns**: recognizing "this token follows that token" regardless of position.

**Analogy:** Think of $h_t$ as a rolling summary — like the running total in an accumulator. Each new input updates the summary, but the older information gradually fades unless the weights reinforce it.

**Limitations:** Because information must be compressed into a fixed-size vector, very early inputs can be "forgotten" over long sequences — leading to the vanishing gradient problem.
        """)

    with st.expander("3. BPTT — Backpropagation Through Time", expanded=False):
        st.markdown("### Computing Gradients Across Time")
        st.latex(r"\frac{\partial \mathcal{L}}{\partial W_{hh}} = \sum_{t=1}^{T} \frac{\partial \mathcal{L}_t}{\partial W_{hh}}")
        st.markdown("""
To train an RNN we need gradients of the loss with respect to all weights. Because the same weights are reused at every timestep, we must sum contributions from **all timesteps**.

**Algorithm:**
1. Run the forward pass, storing all $h_t$ and $y_t$.
2. Starting at $t = T$, compute $\\delta_T = \\frac{\\partial \\mathcal{L}_T}{\\partial h_T}$.
3. For each $t$ from $T$ down to $1$:
   - Accumulate $\\frac{\\partial \\mathcal{L}}{\\partial W_{xh}},\\, \\frac{\\partial \\mathcal{L}}{\\partial W_{hh}}$ using the **chain rule**:
""")
        st.latex(r"\delta_t = \left(W_{hh}^\top \delta_{t+1}\right) \odot (1 - h_t^2)")
        st.markdown("""
4. The factor $(1 - h_t^2)$ is the **tanh derivative**, and $W_{hh}^\\top$ propagates the gradient backwards.

Because the gradient is multiplied by $W_{hh}$ once per timestep, the gradient at early timesteps involves $W_{hh}^{T-t}$ — a repeated matrix product that can shrink or explode exponentially.
        """)

    with st.expander("4. Vanishing Gradients", expanded=False):
        st.markdown("### Why Gradients Disappear in Long Sequences")
        st.latex(r"\frac{\partial h_t}{\partial h_k} = \prod_{i=k+1}^{t} W_{hh}^\top \cdot \text{diag}(1 - h_i^2)")
        st.markdown("""
**Two compounding causes:**

1. **tanh saturation:** When $|h_t|$ is close to 1, the derivative $(1 - h_t^2) \\approx 0$. Gradients are multiplied by near-zero values at each step, causing rapid decay.

2. **Repeated weight multiplication:** If the largest singular value of $W_{hh}$ is less than 1, repeated multiplication makes the gradient exponentially small. For a sequence of length $T$ with factor $\\lambda < 1$, the gradient at the first timestep is proportional to $\\lambda^T \\to 0$.

**Consequence:** The network effectively **cannot learn long-range dependencies** — gradients from the distant past carry almost no signal, so early weights receive negligible updates.

**Practical symptom:** Plotting gradient norms vs. timestep shows an exponential decay curve — the further back in time, the smaller the gradient.

**Solutions:** LSTM (Long Short-Term Memory) and GRU introduce **gating mechanisms** and an additive cell state that allows gradients to flow without repeated multiplication.
        """)

    with st.expander("5. Gradient Clipping", expanded=False):
        st.markdown("### Preventing Exploding Gradients")
        st.latex(r"g \leftarrow \begin{cases} g & \text{if } \|g\| \leq \theta \\ \dfrac{\theta}{\|g\|}\, g & \text{if } \|g\| > \theta \end{cases}")
        st.markdown("""
While vanishing gradients prevent learning, **exploding gradients** cause instability: a single huge update can completely destabilize the weight matrices, causing loss to spike to NaN.

**Gradient clipping by norm:**
1. Compute the global gradient norm $\\|g\\| = \\sqrt{\\sum_i g_i^2}$ across all parameters.
2. If $\\|g\\| > \\theta$ (the clip threshold), **rescale** the entire gradient vector so its norm equals exactly $\\theta$.
3. This preserves the **direction** of the gradient while bounding its **magnitude**.

**Why it works:** Large gradient norms signal that the loss surface has a "cliff" — a region of extreme curvature. Clipping prevents the optimizer from taking a catastrophically large step over the cliff.

**Typical values:** $\\theta \\in [1, 5]$ for most RNN tasks.

**Limitations:** Clipping does not fix vanishing gradients — it only addresses the exploding case. Long-range learning still requires architectural improvements (LSTM/GRU) or careful initialization.
        """)

# ============================================================
# ============================================================
# PAGE 2 — VISUALIZER
# ============================================================
# ============================================================
elif page == "🔬 Visualizer":
    st.title("🔬 Gradient Flow Visualizer")
    st.markdown(
        "Observe how gradients change magnitude as they propagate backwards through time. "
        "Longer sequences and larger hidden sizes amplify the vanishing gradient effect."
    )

    col1, col2 = st.columns(2)
    with col1:
        seq_len = st.slider("Sequence Length", min_value=5, max_value=80, value=30, step=1)
    with col2:
        hidden_size = st.slider("Hidden Size", min_value=4, max_value=64, value=16, step=4)

    if st.button("▶ Run Experiment", type="primary"):
        np.random.seed(42)
        rnn = VanillaRNN(input_size=1, hidden_size=hidden_size, output_size=1)
        X_rand = np.random.randn(seq_len, 1)
        dY_rand = np.random.randn(seq_len, 1)

        _ = rnn.forward(X_rand)
        _ = rnn.backward(dY_rand, clip_value=1000.0)  # high clip so we see raw norms
        grad_norms = rnn.get_gradient_norms()

        timesteps = list(range(seq_len))

        # Plot
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(timesteps, grad_norms, color='steelblue', linewidth=2, marker='o', markersize=4,
                label='Gradient norm ‖∂h_t‖')
        ax.axhline(y=0.1, color='red', linestyle='--', linewidth=1.5, label='Vanishing threshold (0.1)')
        ax.fill_between(timesteps, 0, grad_norms, alpha=0.15, color='steelblue')
        ax.set_xlabel("Timestep (0 = earliest, T-1 = latest)")
        ax.set_ylabel("Gradient Norm")
        ax.set_title(f"Gradient Norms vs Timestep  |  seq_len={seq_len}, hidden_size={hidden_size}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Count vanished
        n_vanished = sum(1 for n in grad_norms if n < 0.1)
        pct = 100 * n_vanished / seq_len if seq_len > 0 else 0

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Max Gradient Norm", f"{max(grad_norms):.4f}")
        col_b.metric("Min Gradient Norm", f"{min(grad_norms):.6f}")
        col_c.metric("Timesteps Below 0.1", f"{n_vanished} / {seq_len}  ({pct:.0f}%)")

        if pct > 50:
            st.warning(
                f"More than half ({pct:.0f}%) of gradients have vanished below 0.1. "
                "Early timesteps carry almost no learning signal."
            )
        elif pct > 0:
            st.info(f"{pct:.0f}% of gradients are below the vanishing threshold.")
        else:
            st.success("No gradients vanished in this configuration.")

        # Dataframe
        import pandas as pd
        df = pd.DataFrame({
            'Timestep': timesteps,
            'Gradient Norm': [f"{n:.6f}" for n in grad_norms],
            'Vanished (< 0.1)': ['Yes' if n < 0.1 else 'No' for n in grad_norms],
        })
        st.markdown("### Gradient Norm Table")
        st.dataframe(df, use_container_width=True)

# ============================================================
# ============================================================
# PAGE 3 — QUIZ
# ============================================================
# ============================================================
elif page == "❓ Quiz":
    st.title("❓ RNN Knowledge Quiz")

    QUESTIONS = [
        {
            "question": "What is the formula for the RNN hidden state?",
            "options": [
                "h_t = ReLU(W_xh x_t + b)",
                "h_t = tanh(W_hh h_{t-1} + W_xh x_t + b)",
                "h_t = sigmoid(W_xh x_t)",
                "h_t = W_hh h_{t-1}",
            ],
            "answer_index": 1,
            "explanation": "The full formula includes both input and recurrent connections with tanh activation.",
        },
        {
            "question": "What does the hidden state h_t represent?",
            "options": [
                "The output prediction",
                "A compressed memory of past inputs",
                "The input at time t",
                "The gradient at time t",
            ],
            "answer_index": 1,
            "explanation": "h_t encodes a compressed summary of all inputs seen up to timestep t, acting as the network's memory.",
        },
        {
            "question": "Why do gradients vanish in RNNs?",
            "options": [
                "Learning rate is too high",
                "Repeated multiplication of values < 1 across timesteps",
                "The loss function is wrong",
                "Weights are initialized too large",
            ],
            "answer_index": 1,
            "explanation": "During BPTT, gradients are multiplied by the recurrent weight matrix at every step. If values are < 1, repeated multiplication causes exponential decay.",
        },
        {
            "question": "What is BPTT?",
            "options": [
                "A type of RNN architecture",
                "Backpropagation through time - computing gradients across all timesteps",
                "A gradient clipping method",
                "Batch processing technique",
            ],
            "answer_index": 1,
            "explanation": "BPTT unrolls the RNN across all timesteps and applies the chain rule to compute gradients for each weight at every step.",
        },
        {
            "question": "What does gradient clipping prevent?",
            "options": [
                "Vanishing gradients",
                "Exploding gradients destabilizing training",
                "Overfitting",
                "Underfitting",
            ],
            "answer_index": 1,
            "explanation": "Gradient clipping rescales the gradient when its norm exceeds a threshold, preventing exploding gradients from causing instability.",
        },
        {
            "question": "Which weight matrix connects the hidden state to itself?",
            "options": [
                "W_xh",
                "W_hy",
                "W_hh",
                "b_h",
            ],
            "answer_index": 2,
            "explanation": "W_hh is the recurrent weight matrix. It maps h_{t-1} → contribution to h_t, creating the recurrent (self-connected) loop.",
        },
        {
            "question": "In the formula h_t = tanh(...), why use tanh?",
            "options": [
                "It is computationally cheap",
                "It squashes values to [-1,1] keeping hidden state bounded",
                "It prevents vanishing gradients",
                "It is required by BPTT",
            ],
            "answer_index": 1,
            "explanation": "tanh squashes outputs to the range [-1, 1], which keeps the hidden state bounded and prevents it from growing unboundedly across time.",
        },
        {
            "question": "What is the shape of W_hh for hidden_size=4?",
            "options": [
                "(4, 1)",
                "(1, 4)",
                "(4, 4)",
                "(4, input_size)",
            ],
            "answer_index": 2,
            "explanation": "W_hh maps hidden_size → hidden_size, so its shape is (hidden_size, hidden_size) = (4, 4).",
        },
        {
            "question": "What happens to gradients at early timesteps in a long sequence?",
            "options": [
                "They grow larger",
                "They stay constant",
                "They become very small (vanish)",
                "They become NaN",
            ],
            "answer_index": 2,
            "explanation": "Gradients at early timesteps travel through many multiplicative steps, causing them to shrink exponentially — this is the vanishing gradient problem.",
        },
        {
            "question": "When should you prefer LSTM over vanilla RNN?",
            "options": [
                "Always",
                "When sequences are very short",
                "When long-term dependencies matter",
                "When input is 2D",
            ],
            "answer_index": 2,
            "explanation": "LSTM uses gating and an additive cell state to preserve gradients over long sequences, making it better when long-term dependencies are important.",
        },
    ]

    # Session state initialization
    if "quiz_index" not in st.session_state:
        st.session_state.quiz_index = 0
    if "quiz_score" not in st.session_state:
        st.session_state.quiz_score = 0
    if "quiz_answers" not in st.session_state:
        st.session_state.quiz_answers = []
    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False

    total_questions = len(QUESTIONS)
    idx = st.session_state.quiz_index

    # --- Quiz complete ---
    if idx >= total_questions:
        score = st.session_state.quiz_score
        st.markdown(f"## Quiz Complete! 🎉")
        st.markdown(f"### Your Score: **{score} / {total_questions}**")

        if score == total_questions:
            msg = "Perfect score! You have mastered RNN fundamentals."
            st.success(msg)
        elif score >= 8:
            msg = "Excellent! You have a strong understanding of RNNs."
            st.success(msg)
        elif score >= 6:
            msg = "Good work! Review the theory cards for the questions you missed."
            st.info(msg)
        elif score >= 4:
            msg = "Keep studying! Visit the Theory page to reinforce your knowledge."
            st.warning(msg)
        else:
            msg = "Don't give up! Work through the Theory section carefully and try again."
            st.error(msg)

        st.markdown("### Answer Review")
        for i, ans in enumerate(st.session_state.quiz_answers):
            q = QUESTIONS[i]
            icon = "✅" if ans['correct'] else "❌"
            with st.expander(f"{icon} Q{i+1}: {q['question']}"):
                st.markdown(f"**Your answer:** {q['options'][ans['chosen']]}")
                st.markdown(f"**Correct answer:** {q['options'][q['answer_index']]}")
                st.markdown(f"**Explanation:** {q['explanation']}")

        if st.button("🔄 Restart Quiz"):
            st.session_state.quiz_index = 0
            st.session_state.quiz_score = 0
            st.session_state.quiz_answers = []
            st.session_state.quiz_submitted = False
            st.rerun()

    # --- Active question ---
    else:
        q = QUESTIONS[idx]
        st.markdown(f"**Progress: Question {idx + 1} / {total_questions}**")
        st.progress((idx) / total_questions)

        st.markdown(f"### Q{idx + 1}: {q['question']}")

        selected = st.radio(
            "Choose your answer:",
            options=q['options'],
            key=f"quiz_radio_{idx}",
        )
        chosen_idx = q['options'].index(selected)

        if not st.session_state.quiz_submitted:
            if st.button("Submit Answer", type="primary"):
                st.session_state.quiz_submitted = True
                correct = (chosen_idx == q['answer_index'])
                if correct:
                    st.session_state.quiz_score += 1
                st.session_state.quiz_answers.append({
                    'chosen': chosen_idx,
                    'correct': correct,
                })
                st.rerun()
        else:
            last = st.session_state.quiz_answers[-1]
            if last['correct']:
                st.success(f"✅ Correct! {q['explanation']}")
            else:
                st.error(
                    f"❌ Incorrect. The correct answer is: **{q['options'][q['answer_index']]}**\n\n"
                    f"{q['explanation']}"
                )

            if st.button("Next Question ➡"):
                st.session_state.quiz_index += 1
                st.session_state.quiz_submitted = False
                st.rerun()

# ============================================================
# ============================================================
# PAGE 4 — FORWARD PASS GAME
# ============================================================
# ============================================================
elif page == "🎮 Forward Pass Game":
    st.title("🎮 Forward Pass Game")
    st.markdown(
        "Practice computing the RNN hidden state manually. "
        "Given the weight matrices and input, compute $h_{new} = \\tanh(W_{hh}\\, h_{prev} + W_{xh}\\, x_t + b_h)$."
    )

    # Session state
    if "game_score" not in st.session_state:
        st.session_state.game_score = 0
    if "game_streak" not in st.session_state:
        st.session_state.game_streak = 0
    if "game_problem" not in st.session_state:
        st.session_state.game_problem = None
    if "game_feedback" not in st.session_state:
        st.session_state.game_feedback = None

    def new_problem():
        rng = np.random.default_rng()
        values = [-1, 0, 1]
        W_hh = rng.choice(values, size=(2, 2)).astype(float)
        W_xh = rng.choice(values, size=(2, 1)).astype(float)
        b_h = np.zeros(2)
        x_t = float(rng.choice([0, 1]))
        h_prev = rng.choice(values, size=2).astype(float)
        h_new = np.tanh(W_hh @ h_prev + W_xh.flatten() * x_t + b_h)
        st.session_state.game_problem = {
            'W_hh': W_hh,
            'W_xh': W_xh,
            'b_h': b_h,
            'x_t': x_t,
            'h_prev': h_prev,
            'h_new': h_new,
        }
        st.session_state.game_feedback = None

    if st.session_state.game_problem is None:
        new_problem()

    prob = st.session_state.game_problem

    col_score, col_streak = st.columns(2)
    col_score.metric("Score", st.session_state.game_score)
    col_streak.metric("Streak", st.session_state.game_streak)

    st.markdown("---")
    st.markdown("### Problem")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**W_hh** (2×2)")
        st.dataframe(
            {"col0": prob['W_hh'][:, 0].tolist(), "col1": prob['W_hh'][:, 1].tolist()},
            use_container_width=True,
        )
        st.markdown("**h_prev** (2,)")
        st.dataframe({"h_prev": prob['h_prev'].tolist()}, use_container_width=True)

    with c2:
        st.markdown("**W_xh** (2×1)")
        st.dataframe({"col0": prob['W_xh'][:, 0].tolist()}, use_container_width=True)
        st.markdown(f"**x_t** = `{prob['x_t']}`")
        st.markdown(f"**b_h** = `[0, 0]`")

    with c3:
        st.markdown("**Formula reminder:**")
        st.latex(r"h_{new} = \tanh(W_{hh}\, h_{prev} + W_{xh}\, x_t + b_h)")
        st.markdown("**Intermediate:**")
        pre_act = prob['W_hh'] @ prob['h_prev'] + prob['W_xh'].flatten() * prob['x_t'] + prob['b_h']
        st.markdown(f"$W_{{hh}} h_{{prev}} + W_{{xh}} x_t + b_h = [{pre_act[0]:.2f},\\, {pre_act[1]:.2f}]$")
        st.markdown("*(Apply tanh to each element)*")

    st.markdown("---")
    st.markdown("### Your Answer")

    in1 = st.number_input("h_new[0]", value=0.0, step=0.01, format="%.4f", key="fp_h0")
    in2 = st.number_input("h_new[1]", value=0.0, step=0.01, format="%.4f", key="fp_h1")

    btn_col1, btn_col2 = st.columns(2)

    with btn_col1:
        if st.button("✅ Check Answer", type="primary"):
            user_answer = np.array([in1, in2])
            correct_answer = prob['h_new']
            tol = 0.05
            correct = np.allclose(user_answer, correct_answer, atol=tol)

            if correct:
                st.session_state.game_score += 1
                st.session_state.game_streak += 1
                st.session_state.game_feedback = {
                    'correct': True,
                    'correct_answer': correct_answer,
                    'user_answer': user_answer,
                }
            else:
                st.session_state.game_streak = 0
                st.session_state.game_feedback = {
                    'correct': False,
                    'correct_answer': correct_answer,
                    'user_answer': user_answer,
                }
            st.rerun()

    with btn_col2:
        if st.button("🔀 New Problem"):
            new_problem()
            st.rerun()

    # Feedback
    if st.session_state.game_feedback is not None:
        fb = st.session_state.game_feedback
        ca = fb['correct_answer']
        ua = fb['user_answer']

        if fb['correct']:
            st.success(
                f"✅ Correct! h_new = [{ca[0]:.4f}, {ca[1]:.4f}]. "
                f"Your streak is now {st.session_state.game_streak}!"
            )
        else:
            st.error(
                f"❌ Not quite. Your answer: [{ua[0]:.4f}, {ua[1]:.4f}]. "
                f"Correct answer: [{ca[0]:.4f}, {ca[1]:.4f}]."
            )
            pre_act = prob['W_hh'] @ prob['h_prev'] + prob['W_xh'].flatten() * prob['x_t'] + prob['b_h']
            st.markdown("**Step-by-step:**")
            st.markdown(
                f"1. $W_{{hh}} h_{{prev}} = {prob['W_hh'].tolist()} @ {prob['h_prev'].tolist()}$"
            )
            st.markdown(
                f"2. $+ W_{{xh}} x_t = {prob['W_xh'].flatten().tolist()} \\times {prob['x_t']}$"
            )
            st.markdown(f"3. Pre-activation: $[{pre_act[0]:.4f},\\, {pre_act[1]:.4f}]$")
            st.markdown(f"4. $\\tanh([{pre_act[0]:.4f},\\, {pre_act[1]:.4f}]) = [{ca[0]:.4f},\\, {ca[1]:.4f}]$")

# ============================================================
# ============================================================
# PAGE 5 — GRADIENT DETECTIVE
# ============================================================
# ============================================================
elif page == "🎮 Gradient Detective":
    st.title("🎮 Gradient Detective")
    st.markdown(
        "Predict whether gradients will vanish in a given sequence. "
        "Run the experiment to see how well you did!"
    )

    # Session state
    if "detective_score" not in st.session_state:
        st.session_state.detective_score = 0
    if "detective_history" not in st.session_state:
        st.session_state.detective_history = []

    col1, col2 = st.columns(2)
    with col1:
        det_seq_len = st.slider("Sequence Length", min_value=5, max_value=60, value=25, step=1,
                                key="det_seq_len")
    with col2:
        vanish_guess = st.radio(
            "Will gradients vanish by the end?",
            ["Yes", "No"],
            key="det_vanish_guess",
        )
        timestep_guess = st.number_input(
            "At which timestep will gradient drop below 0.1? (0 = never)",
            min_value=0,
            max_value=det_seq_len,
            value=0,
            step=1,
            key="det_ts_guess",
        )

    if st.button("🔍 Reveal Answer", type="primary"):
        np.random.seed(None)
        rnn = VanillaRNN(input_size=1, hidden_size=8, output_size=1)
        X_rand = np.random.randn(det_seq_len, 1)
        dY_rand = np.random.randn(det_seq_len, 1)
        _ = rnn.forward(X_rand)
        _ = rnn.backward(dY_rand, clip_value=1000.0)
        grad_norms = rnn.get_gradient_norms()

        # Determine ground truth
        vanished_timesteps = [t for t, n in enumerate(grad_norms) if n < 0.1]
        did_vanish = len(vanished_timesteps) > 0
        first_vanish_ts = vanished_timesteps[0] if did_vanish else 0

        # Score
        round_score = 0
        vanish_correct = (vanish_guess == "Yes") == did_vanish
        ts_correct = (
            did_vanish
            and abs(timestep_guess - first_vanish_ts) <= 3
        ) or (
            not did_vanish
            and timestep_guess == 0
        )

        if vanish_correct:
            round_score += 2
        if ts_correct:
            round_score += 1

        st.session_state.detective_score += round_score
        st.session_state.detective_history.append({
            'seq_len': det_seq_len,
            'vanish_guess': vanish_guess,
            'vanish_truth': "Yes" if did_vanish else "No",
            'ts_guess': int(timestep_guess),
            'ts_truth': first_vanish_ts,
            'round_score': round_score,
        })

        # Plot
        fig, ax = plt.subplots(figsize=(10, 4))
        timesteps = list(range(det_seq_len))
        ax.plot(timesteps, grad_norms, color='steelblue', linewidth=2,
                marker='o', markersize=4, label='Gradient norm')
        ax.axhline(y=0.1, color='red', linestyle='--', linewidth=1.5,
                   label='Vanishing threshold (0.1)')
        if did_vanish:
            ax.axvline(x=first_vanish_ts, color='orange', linestyle=':',
                       linewidth=2, label=f'First vanish at t={first_vanish_ts}')
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Gradient Norm")
        ax.set_title(f"Gradient Norms | seq_len={det_seq_len}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Result summary
        result_col1, result_col2, result_col3 = st.columns(3)
        result_col1.metric("Vanished?", "Yes" if did_vanish else "No")
        result_col2.metric("First Vanish Timestep", str(first_vanish_ts) if did_vanish else "N/A")
        result_col3.metric("Round Score", f"+{round_score}")

        if vanish_correct:
            st.success(f"✅ Vanishing prediction correct! (+2 points)")
        else:
            st.error(
                f"❌ Vanishing prediction wrong. "
                f"Gradients {'did' if did_vanish else 'did not'} vanish."
            )
        if ts_correct:
            st.success(f"✅ Timestep guess within ±3 of actual! (+1 point)")
        else:
            if did_vanish:
                st.warning(f"Timestep guess: {int(timestep_guess)}, actual: {first_vanish_ts}")
            else:
                st.info("No vanishing occurred, so timestep guess should be 0.")

        st.markdown(f"**Total score this session: {st.session_state.detective_score}**")

    # Leaderboard
    if st.session_state.detective_history:
        st.markdown("---")
        st.markdown("### Session Leaderboard (top 5 rounds by score)")
        import pandas as pd
        hist_df = pd.DataFrame(st.session_state.detective_history)
        hist_df = hist_df.sort_values('round_score', ascending=False).head(5).reset_index(drop=True)
        hist_df.index += 1
        st.dataframe(hist_df, use_container_width=True)
