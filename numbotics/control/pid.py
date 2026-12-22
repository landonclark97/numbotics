import numpy as np


def _to_matrix(gain: np.ndarray) -> np.ndarray:
    if gain.ndim == 1:
        return np.diag(gain)
    return gain


class PID:

    def __init__(self, kp: np.ndarray, kd: np.ndarray, ki: np.ndarray, integral_limit: float | None = None):
        self._kp = _to_matrix(np.asarray(kp, dtype=float))
        self._kd = _to_matrix(np.asarray(kd, dtype=float))
        self._ki = _to_matrix(np.asarray(ki, dtype=float))
        self._integral_limit = integral_limit
        self._integral = np.zeros(self._kp.shape[0])
        self._prev_error = None

    def compute(self, error: np.ndarray, dt: float) -> np.ndarray:
        self._integral += error * dt
        if self._integral_limit is not None:
            np.clip(self._integral, -self._integral_limit, self._integral_limit, out=self._integral)

        if self._prev_error is None:
            error_dot = np.zeros_like(error)
        else:
            error_dot = (error - self._prev_error) / dt
        self._prev_error = error.copy()

        return self._kp @ error + self._kd @ error_dot + self._ki @ self._integral

    def reset(self):
        self._integral = np.zeros(self._kp.shape[0])
        self._prev_error = None


class StablePD:

    def __init__(self, kp: np.ndarray, kd: np.ndarray):
        self._kp = _to_matrix(np.asarray(kp, dtype=float))
        self._kd = _to_matrix(np.asarray(kd, dtype=float))

    def compute(
        self,
        q_error: np.ndarray,
        qd_error: np.ndarray,
        M: np.ndarray,
        noninertial: np.ndarray,
        damping_force: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        p_term = self._kp @ q_error
        d_term = self._kd @ qd_error
        qddot = np.linalg.solve(M + self._kd * dt, -noninertial - damping_force + p_term + d_term)
        return p_term + d_term - (self._kd @ qddot) * dt
