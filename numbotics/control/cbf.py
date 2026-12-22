from typing import Callable

import numpy as np
import cvxpy as cp

from numbotics.math.optimization import DEFAULT_SOLVER
from .differentiation import gradient


class CLFCBF:

    def __init__(
        self,
        f: Callable,
        g: Callable,
        n: int,
        m: int,
        clf: Callable | None = None,
        clf_grad: str | Callable = 'numerical',
        cbfs: list[Callable] | None = None,
        cbf_grads: str | list[str | Callable] = 'numerical',
        cbf_relative_degrees: list[int] | None = None,
        cbf_gains: list[list[float]] | None = None,
        clf_gain: float = 1.0,
        clf_relax: float = 1000.0,
        cbf_relax: float = 0.0,
        u_nom: Callable | None = None,
        u_min: np.ndarray | None = None,
        u_max: np.ndarray | None = None,
        R: np.ndarray | None = None,
    ):
        self._f = f
        self._g = g
        self._n = n
        self._m = m
        self._clf = clf
        self._clf_grad = clf_grad
        self._cbfs = cbfs or []
        self._clf_gain = clf_gain
        self._clf_relax = clf_relax
        self._cbf_relax = cbf_relax
        self._u_nom = u_nom
        self._u_min = np.asarray(u_min, dtype=float) if u_min is not None else None
        self._u_max = np.asarray(u_max, dtype=float) if u_max is not None else None
        self._R = np.asarray(R, dtype=float) if R is not None else np.eye(m)
        self._last_qp_data = None

        if isinstance(cbf_grads, str):
            self._cbf_grads = [cbf_grads] * len(self._cbfs)
        else:
            self._cbf_grads = list(cbf_grads)
        if len(self._cbf_grads) != len(self._cbfs):
            raise ValueError("cbf_grads must have one entry per CBF.")

        if cbf_relative_degrees is None:
            self._cbf_rds = [1] * len(self._cbfs)
        else:
            self._cbf_rds = list(cbf_relative_degrees)
        if len(self._cbf_rds) != len(self._cbfs):
            raise ValueError("cbf_relative_degrees must have one entry per CBF.")
        if any(rd < 1 for rd in self._cbf_rds):
            raise ValueError("CBF relative degrees must be at least 1.")

        if cbf_gains is None:
            self._cbf_gains = [[1.0] * rd for rd in self._cbf_rds]
        else:
            self._cbf_gains = [list(gains) for gains in cbf_gains]
        if len(self._cbf_gains) != len(self._cbfs):
            raise ValueError("cbf_gains must have one entry per CBF.")
        for rd, gains in zip(self._cbf_rds, self._cbf_gains):
            if len(gains) != rd:
                raise ValueError("Each CBF gain list must match its relative degree.")

    def _scalar(self, phi, x):
        value = np.asarray(phi(x), dtype=float)
        if value.size != 1:
            raise ValueError("CLF and CBF functions must return scalar values.")
        return float(value.reshape(()))

    def _grad(self, phi, x, jac):
        grad = np.asarray(gradient(phi, x, jac=jac), dtype=float)
        if grad.shape == (1, self._n):
            grad = grad.reshape(self._n)
        if grad.ndim != 1 or grad.size != self._n:
            raise ValueError(f"Expected scalar gradient with shape ({self._n},), got {grad.shape}.")
        return grad

    def _f_vec(self, x):
        f_x = np.asarray(self._f(x), dtype=float).reshape(-1)
        if f_x.size != self._n:
            raise ValueError(f"Expected f(x) with shape ({self._n},), got {f_x.shape}.")
        return f_x

    def _g_mat(self, x):
        g_x = np.asarray(self._g(x), dtype=float)
        if g_x.ndim == 1 and self._m == 1:
            g_x = g_x.reshape(self._n, 1)
        if g_x.shape != (self._n, self._m):
            raise ValueError(f"Expected g(x) with shape ({self._n}, {self._m}), got {g_x.shape}.")
        return g_x

    def _lie_f(self, phi, x, jac):
        return float(self._grad(phi, x, jac) @ self._f_vec(x))

    def _lie_g(self, phi, x, jac):
        return np.asarray(self._grad(phi, x, jac) @ self._g_mat(x), dtype=float).reshape(self._m)

    def _build_hocbf(self, h, r, gains, base_jac):
        psi = h
        psi_jac = base_jac
        for i in range(r - 1):
            k = gains[i]
            prev = psi
            prev_jac = psi_jac

            def psi_next(x, _prev=prev, _k=k, _jac=prev_jac):
                return self._lie_f(_prev, x, _jac) + _k * self._scalar(_prev, x)

            psi = psi_next
            psi_jac = 'numerical'
        return psi, psi_jac

    def _cbf_constraint(self, x, h, r, gains, base_jac):
        psi, psi_jac = self._build_hocbf(h, r, gains, base_jac)
        k_final = gains[-1]
        A = self._lie_g(psi, x, psi_jac)
        b = self._lie_f(psi, x, psi_jac) + k_final * self._scalar(psi, x)
        if not np.all(np.isfinite(A)) or not np.isfinite(b):
            raise ValueError(f"CBF produced non-finite QP row: A={A}, b={b}.")
        return A, b

    def _row_scale(self, A, b):
        return max(float(np.linalg.norm(A)), abs(float(b)), 1.0)

    def _input_bounds_satisfied(self, u_value, tol=1e-5):
        if u_value is None or not np.all(np.isfinite(u_value)):
            return False
        if self._u_min is not None and np.any(u_value < self._u_min - tol):
            return False
        if self._u_max is not None and np.any(u_value > self._u_max + tol):
            return False
        return True

    def _solve_qp(self, prob, u):
        solvers = [DEFAULT_SOLVER, cp.CLARABEL, cp.OSQP, cp.HIGHS, cp.SCS]
        installed = set(cp.installed_solvers())
        seen = set()
        errors = []

        for solver in solvers:
            if solver in seen:
                continue
            seen.add(solver)
            if solver is not None and solver not in installed:
                continue

            kwargs = {'warm_start': True}
            if solver == cp.OSQP:
                kwargs.update(eps_abs=1e-7, eps_rel=1e-7, max_iter=20000)
            elif solver == cp.SCS:
                kwargs.update(eps=1e-5, max_iters=20000)

            try:
                prob.solve(solver=solver, **kwargs)
            except cp.error.SolverError as exc:
                errors.append(f"{solver}: {exc}")
                continue

            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and self._input_bounds_satisfied(u.value):
                return

            errors.append(f"{solver}: {prob.status}")

        row_summary = []
        if self._last_qp_data is not None:
            for row in self._last_qp_data['cbf_rows']:
                row_summary.append(
                    f"cbf[{row['index']}]: scale={row['scale']:.3g}, "
                    f"A={row['A']}, b={row['b']:.3g}"
                )
        detail = "; ".join(errors + row_summary)
        raise RuntimeError(f"CLF-CBF QP failed: {prob.status}. {detail}")

    def compute(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=float)

        u = cp.Variable(self._m)
        delta = cp.Variable(nonneg=True) if self._clf is not None else None

        u_ref = self._u_nom(x) if self._u_nom is not None else np.zeros(self._m)
        u_ref = np.asarray(u_ref, dtype=float).reshape(-1)
        if u_ref.size != self._m:
            raise ValueError(f"Expected nominal input with shape ({self._m},), got {u_ref.shape}.")
        cost = 0.5 * cp.quad_form(u - u_ref, self._R)
        if delta is not None:
            cost += self._clf_relax * cp.square(delta)

        constraints = []

        if self._u_min is not None:
            constraints.append(u >= self._u_min)
        if self._u_max is not None:
            constraints.append(u <= self._u_max)

        cbf_slack = None
        if self._cbf_relax > 0 and len(self._cbfs) > 0:
            cbf_slack = cp.Variable(len(self._cbfs), nonneg=True)
            cost += self._cbf_relax * cp.sum_squares(cbf_slack)

        cbf_rows = []
        for idx, (h, rd, gains, jac) in enumerate(zip(self._cbfs, self._cbf_rds, self._cbf_gains, self._cbf_grads)):
            A_cbf, b_cbf = self._cbf_constraint(x, h, rd, gains, jac)
            scale = self._row_scale(A_cbf, b_cbf)
            A_scaled = A_cbf / scale
            b_scaled = b_cbf / scale
            cbf_rows.append({'index': idx, 'A': A_cbf, 'b': b_cbf, 'scale': scale})
            if cbf_slack is not None:
                constraints.append(A_scaled @ u + b_scaled >= -cbf_slack[idx])
            else:
                constraints.append(A_scaled @ u + b_scaled >= 0.0)

        if self._clf is not None:
            A_clf = self._lie_g(self._clf, x, self._clf_grad)
            b_clf = self._lie_f(self._clf, x, self._clf_grad) + self._clf_gain * self._scalar(self._clf, x)
            scale = max(np.linalg.norm(A_clf), abs(b_clf), 1.0)
            constraints.append((A_clf / scale) @ u + (b_clf / scale) <= delta)

        self._last_qp_data = {'u_ref': u_ref.copy(), 'cbf_rows': cbf_rows}

        prob = cp.Problem(cp.Minimize(cost), constraints)
        self._solve_qp(prob, u)

        u_value = np.asarray(u.value, dtype=float).reshape(self._m)
        if self._u_min is not None:
            u_value = np.maximum(u_value, self._u_min)
        if self._u_max is not None:
            u_value = np.minimum(u_value, self._u_max)
        return u_value
