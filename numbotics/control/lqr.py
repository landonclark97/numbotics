from typing import Callable

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are

from .differentiation import make_linearizer


class LQR:

    def __init__(self, A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, discrete: bool = False):
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        Q = np.asarray(Q, dtype=float)
        R = np.asarray(R, dtype=float)

        if discrete:
            P = solve_discrete_are(A, B, Q, R)
            self._K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        else:
            P = solve_continuous_are(A, B, Q, R)
            self._K = np.linalg.solve(R, B.T @ P)

    @property
    def gain(self) -> np.ndarray:
        return self._K

    def compute(self, state: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
        if reference is None:
            reference = np.zeros_like(state)
        return -self._K @ (state - reference)

    @classmethod
    def from_linearization(
        cls,
        f: Callable,
        x0: np.ndarray,
        u0: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        dt: float | None = None,
        jac: str = 'numerical',
    ) -> 'LQR':
        x0 = np.asarray(x0, dtype=float)
        u0 = np.asarray(u0, dtype=float)
        n = x0.shape[0]

        linearize = make_linearizer(f, jac=jac)
        A, B = linearize(x0, u0)

        discrete = dt is not None
        if not discrete:
            A = A - np.eye(n)

        return cls(A, B, Q, R, discrete=discrete)


class iLQR:

    def __init__(
        self,
        f: Callable,
        n: int,
        m: int,
        Q: np.ndarray,
        R: np.ndarray,
        N: int,
        Q_f: np.ndarray | None = None,
        max_iters: int = 50,
        tol: float = 1e-6,
        mu: float = 1e-6,
        jac: str = 'numerical',
    ):
        self._f = f
        self._n = n
        self._m = m
        self._N = N
        self._Q = np.asarray(Q, dtype=float)
        self._R = np.asarray(R, dtype=float)
        self._Q_f = np.asarray(Q_f, dtype=float) if Q_f is not None else self._Q.copy()
        self._R_inv = np.linalg.inv(self._R)
        self._max_iters = max_iters
        self._tol = tol
        self._mu = mu
        self._linearize = make_linearizer(f, jac=jac)
        self._prev_u = None
        self._prev_x = None

    def _rollout(self, x0, U):
        N = self._N
        X = np.zeros((N + 1, self._n))
        X[0] = x0
        for k in range(N):
            X[k + 1] = self._f(X[k], U[k])
        return X

    def _cost(self, X, U, ref):
        cost = 0.0
        for k in range(self._N):
            dx = X[k] - ref[k]
            cost += dx @ self._Q @ dx + U[k] @ self._R @ U[k]
        dx_N = X[self._N] - ref[self._N]
        cost += dx_N @ self._Q_f @ dx_N
        return cost

    def compute(self, state: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
        N, n, m = self._N, self._n, self._m

        if reference is None:
            ref = np.zeros((N + 1, n))
        elif reference.ndim == 1:
            ref = np.tile(reference, (N + 1, 1))
        else:
            ref = reference

        if self._prev_u is not None:
            U = np.vstack([self._prev_u[1:], self._prev_u[-1:]])
        else:
            U = np.zeros((N, m))

        X = self._rollout(state, U)
        J_prev = self._cost(X, U, ref)

        for iteration in range(self._max_iters):
            K_gains = np.zeros((N, m, n))
            k_gains = np.zeros((N, m))

            Vx = 2.0 * self._Q_f @ (X[N] - ref[N])
            Vxx = 2.0 * self._Q_f

            for t in range(N - 1, -1, -1):
                A, B = self._linearize(X[t], U[t])
                dx = X[t] - ref[t]

                Qx = 2.0 * self._Q @ dx + A.T @ Vx
                Qu = 2.0 * self._R @ U[t] + B.T @ Vx
                Qxx = 2.0 * self._Q + A.T @ Vxx @ A
                Quu = 2.0 * self._R + B.T @ Vxx @ B
                Qux = B.T @ Vxx @ A

                Quu_reg = Quu + self._mu * np.eye(m)
                Quu_inv = np.linalg.solve(Quu_reg, np.eye(m))

                K_gains[t] = -Quu_inv @ Qux
                k_gains[t] = -Quu_inv @ Qu

                Vx = Qx + K_gains[t].T @ Quu @ k_gains[t] + K_gains[t].T @ Qu + Qux.T @ k_gains[t]
                Vxx = Qxx + K_gains[t].T @ Quu @ K_gains[t] + K_gains[t].T @ Qux + Qux.T @ K_gains[t]
                Vxx = 0.5 * (Vxx + Vxx.T)

            alpha = 1.0
            for _ in range(10):
                X_new = np.zeros((N + 1, n))
                U_new = np.zeros((N, m))
                X_new[0] = state

                for t in range(N):
                    U_new[t] = U[t] + alpha * k_gains[t] + K_gains[t] @ (X_new[t] - X[t])
                    X_new[t + 1] = self._f(X_new[t], U_new[t])

                J_new = self._cost(X_new, U_new, ref)
                if J_new < J_prev:
                    break
                alpha *= 0.5

            if abs(J_prev - J_new) < self._tol:
                X, U = X_new, U_new
                break

            X, U, J_prev = X_new, U_new, J_new

        self._prev_x = X
        self._prev_u = U
        return U[0]

    @property
    def predicted_trajectory(self) -> np.ndarray:
        return self._prev_x

    @property
    def planned_inputs(self) -> np.ndarray:
        return self._prev_u
