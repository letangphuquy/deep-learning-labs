import numpy as np


class VanillaRNN:
    """
    A Vanilla RNN implemented from scratch using NumPy.
    Supports forward pass, full BPTT, and weight updates.
    """

    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Weight matrices initialized with small random values
        self.W_xh = np.random.randn(hidden_size, input_size) * 0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b_h = np.zeros(hidden_size)

        self.W_hy = np.random.randn(output_size, hidden_size) * 0.01
        self.b_y = np.zeros(output_size)

        # Cache for backward pass
        self.cache = {}
        self.grad_norms = []

    def forward(self, X):
        """
        Forward pass through all timesteps.

        Parameters
        ----------
        X : np.ndarray, shape (T, input_size)

        Returns
        -------
        ys : np.ndarray, shape (T, output_size)
        """
        T = X.shape[0]
        hs = np.zeros((T + 1, self.hidden_size))  # hs[0] = h_{-1} = 0
        ys = np.zeros((T, self.output_size))

        for t in range(T):
            x_t = X[t]                        # (input_size,)
            h_prev = hs[t]                    # (hidden_size,)

            z_t = self.W_hh @ h_prev + self.W_xh @ x_t + self.b_h
            h_t = np.tanh(z_t)               # (hidden_size,)
            y_t = self.W_hy @ h_t + self.b_y  # (output_size,)

            hs[t + 1] = h_t
            ys[t] = y_t

        # Store cache for backward
        self.cache = {
            'X': X,
            'hs': hs,
            'ys': ys,
            'T': T,
        }
        return ys

    def backward(self, dY, clip_value=5.0):
        """
        Full Backpropagation Through Time (BPTT).

        Parameters
        ----------
        dY : np.ndarray, shape (T, output_size)
        clip_value : float
            Gradient clipping threshold (by norm).

        Returns
        -------
        dict of gradients
        """
        X = self.cache['X']
        hs = self.cache['hs']
        T = self.cache['T']

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)
        dW_hy = np.zeros_like(self.W_hy)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros(self.hidden_size)
        self.grad_norms = []

        for t in reversed(range(T)):
            dy_t = dY[t]                          # (output_size,)
            h_t = hs[t + 1]                       # (hidden_size,)
            h_prev = hs[t]                        # (hidden_size,)

            # Gradients from output layer
            dW_hy += np.outer(dy_t, h_t)
            db_y += dy_t

            # Gradient flowing back into hidden state from output + next timestep
            dh = self.W_hy.T @ dy_t + dh_next    # (hidden_size,)

            # Record gradient norm at this timestep
            self.grad_norms.insert(0, float(np.linalg.norm(dh)))

            # tanh backward: d/dz tanh(z) = 1 - tanh^2(z)
            dtanh = (1.0 - h_t ** 2) * dh        # (hidden_size,)

            dW_xh += np.outer(dtanh, X[t])
            dW_hh += np.outer(dtanh, h_prev)
            db_h += dtanh

            dh_next = self.W_hh.T @ dtanh

        grads = {
            'dW_xh': dW_xh,
            'dW_hh': dW_hh,
            'db_h': db_h,
            'dW_hy': dW_hy,
            'db_y': db_y,
        }

        # Gradient clipping by global norm
        total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        if total_norm > clip_value:
            scale = clip_value / (total_norm + 1e-8)
            grads = {k: v * scale for k, v in grads.items()}

        self.last_grads = grads
        return grads

    def train_step(self, X, Y, lr=0.01):
        """
        One forward + backward + weight update step.

        Parameters
        ----------
        X : np.ndarray, shape (T, input_size)
        Y : np.ndarray, shape (T, output_size)
        lr : float

        Returns
        -------
        loss : float  (MSE)
        """
        ys = self.forward(X)

        # MSE loss
        diff = ys - Y
        loss = float(np.mean(diff ** 2))

        # Gradient of MSE w.r.t. predictions
        dY = 2.0 * diff / Y.shape[0]

        grads = self.backward(dY)

        # SGD update
        self.W_xh -= lr * grads['dW_xh']
        self.W_hh -= lr * grads['dW_hh']
        self.b_h -= lr * grads['db_h']
        self.W_hy -= lr * grads['dW_hy']
        self.b_y -= lr * grads['db_y']

        return loss

    def get_gradient_norms(self):
        """Return the list of gradient norms from the last backward pass."""
        return self.grad_norms
