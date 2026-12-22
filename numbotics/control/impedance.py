import numpy as np


class Impedance:

    def __init__(self, M_d: np.ndarray, D_d: np.ndarray, K_d: np.ndarray):
        self._M_d = np.asarray(M_d, dtype=float)
        self._D_d = np.asarray(D_d, dtype=float)
        self._K_d = np.asarray(K_d, dtype=float)

    def compute(
        self,
        x_error: np.ndarray,
        xd_error: np.ndarray,
        M: np.ndarray,
        noninertial: np.ndarray,
        xdd_ref: np.ndarray | None = None,
    ) -> np.ndarray:
        u = self._K_d @ x_error + self._D_d @ xd_error + noninertial
        if xdd_ref is not None:
            u += M @ xdd_ref
        return u
