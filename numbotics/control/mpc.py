from typing import Callable

import numpy as np
import cvxpy as cp
import nvxpy as nvx

from numbotics.math.optimization import DEFAULT_SOLVER


class LinearMPC:

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        N: int,
        Q_f: np.ndarray | None = None,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
        u_min: np.ndarray | None = None,
        u_max: np.ndarray | None = None,
    ):
        self._A = np.asarray(A, dtype=float)
        self._B = np.asarray(B, dtype=float)
        self._N = N
        n, m = self._A.shape[0], self._B.shape[1]

        if Q_f is None:
            Q_f = Q

        self._x = cp.Variable((N + 1, n))
        self._u = cp.Variable((N, m))
        self._x0 = cp.Parameter(n)
        self._ref = cp.Parameter((N + 1, n))

        cost = 0
        constraints = [self._x[0] == self._x0]

        for k in range(N):
            dx = self._x[k] - self._ref[k]
            cost += cp.quad_form(dx, Q) + cp.quad_form(self._u[k], R)
            constraints.append(self._x[k + 1] == self._A @ self._x[k] + self._B @ self._u[k])

            if x_min is not None:
                constraints.append(self._x[k] >= x_min)
            if x_max is not None:
                constraints.append(self._x[k] <= x_max)
            if u_min is not None:
                constraints.append(self._u[k] >= u_min)
            if u_max is not None:
                constraints.append(self._u[k] <= u_max)

        dx_N = self._x[N] - self._ref[N]
        cost += cp.quad_form(dx_N, Q_f)

        self._problem = cp.Problem(cp.Minimize(cost), constraints)

    def compute(self, state: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
        n = self._A.shape[0]
        self._x0.value = state

        if reference is None:
            self._ref.value = np.zeros((self._N + 1, n))
        elif reference.ndim == 1:
            self._ref.value = np.tile(reference, (self._N + 1, 1))
        else:
            self._ref.value = reference

        self._problem.solve(solver=DEFAULT_SOLVER, warm_start=True)
        if self._problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"MPC solve failed: {self._problem.status}")

        return self._u.value[0]

    @property
    def predicted_trajectory(self) -> np.ndarray:
        return self._x.value

    @property
    def planned_inputs(self) -> np.ndarray:
        return self._u.value


class NonlinearMPC:

    def __init__(
        self,
        f: Callable,
        n: int,
        m: int,
        Q: np.ndarray,
        R: np.ndarray,
        N: int,
        Q_f: np.ndarray | None = None,
        x_min: np.ndarray | None = None,
        x_max: np.ndarray | None = None,
        u_min: np.ndarray | None = None,
        u_max: np.ndarray | None = None,
        solver: str | None = None,
    ):
        self._f = f
        self._n = n
        self._m = m
        self._N = N
        self._Q = np.asarray(Q, dtype=float)
        self._R = np.asarray(R, dtype=float)
        self._Q_f = np.asarray(Q_f, dtype=float) if Q_f is not None else self._Q.copy()
        self._x_min = np.array(x_min, dtype=float) if x_min is not None else None
        self._x_max = np.array(x_max, dtype=float) if x_max is not None else None
        self._u_min = np.array(u_min, dtype=float) if u_min is not None else None
        self._u_max = np.array(u_max, dtype=float) if u_max is not None else None
        self._solver = solver or nvx.SLSQP
        self._prev_x = None
        self._prev_u = None

    def compute(self, state: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
        N, n, m = self._N, self._n, self._m

        if reference is None:
            ref = np.zeros((N + 1, n))
        elif reference.ndim == 1:
            ref = np.tile(reference, (N + 1, 1))
        else:
            ref = reference

        x_var = nvx.Variable((N + 1, n))
        u_var = nvx.Variable((N, m))

        if self._prev_x is not None:
            x_var.value = np.vstack([self._prev_x[1:], self._prev_x[-1:]])
            u_var.value = np.vstack([self._prev_u[1:], self._prev_u[-1:]])
        else:
            x_var.value = np.tile(state, (N + 1, 1))
            u_var.value = np.zeros((N, m))

        f_wrapped = nvx.function(jac="autograd")(self._f)

        cost = 0
        constraints = [x_var[0] == state]

        for k in range(N):
            dx = x_var[k] - ref[k]
            cost += dx @ self._Q @ dx + u_var[k] @ self._R @ u_var[k]
            constraints.append(x_var[k + 1] == f_wrapped(x_var[k], u_var[k]))

            if self._x_min is not None:
                constraints.append(x_var[k] >= self._x_min)
            if self._x_max is not None:
                constraints.append(x_var[k] <= self._x_max)
            if self._u_min is not None:
                constraints.append(u_var[k] >= self._u_min)
            if self._u_max is not None:
                constraints.append(u_var[k] <= self._u_max)

        dx_N = x_var[N] - ref[N]
        cost += dx_N @ self._Q_f @ dx_N

        prob = nvx.Problem(nvx.Minimize(cost), constraints)
        prob.solve(solver=self._solver)

        self._prev_x = x_var.value.copy()
        self._prev_u = u_var.value.copy()

        return u_var.value[0]

    @property
    def predicted_trajectory(self) -> np.ndarray:
        return self._prev_x

    @property
    def planned_inputs(self) -> np.ndarray:
        return self._prev_u


class NonlinearMPCSingleShoot:

    def __init__(
        self,
        f: Callable,
        n: int,
        m: int,
        Q: np.ndarray,
        R: np.ndarray,
        N: int,
        Q_f: np.ndarray | None = None,
        u_min: np.ndarray | None = None,
        u_max: np.ndarray | None = None,
        solver: str | None = None,
    ):
        self._f = nvx.function(jac="autograd")(f)
        self._f_np = f
        self._n = n
        self._m = m
        self._N = N
        self._Q = np.asarray(Q, dtype=float)
        self._R = np.asarray(R, dtype=float)
        self._Q_f = np.asarray(Q_f, dtype=float) if Q_f is not None else self._Q.copy()
        self._u_min = np.array(u_min, dtype=float) if u_min is not None else None
        self._u_max = np.array(u_max, dtype=float) if u_max is not None else None
        self._solver = solver or nvx.LBFGSB
        self._prev_u = None
        self._prev_x = None

    def compute(self, state: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
        N, n, m = self._N, self._n, self._m

        if reference is None:
            ref = np.zeros((N + 1, n))
        elif reference.ndim == 1:
            ref = np.tile(reference, (N + 1, 1))
        else:
            ref = reference

        u_var = nvx.Variable((N, m))
        if self._prev_u is not None:
            u_var.value = np.vstack([self._prev_u[1:], self._prev_u[-1:]])
        else:
            u_var.value = np.zeros((N, m))

        x = state
        cost = 0
        for k in range(N):
            dx = x - ref[k]
            cost += dx @ self._Q @ dx + u_var[k] @ self._R @ u_var[k]
            x = self._f(x, u_var[k])

        dx_N = x - ref[N]
        cost += dx_N @ self._Q_f @ dx_N

        constraints = []
        if self._u_min is not None:
            constraints.append(u_var >= np.tile(self._u_min, (N, 1)))
        if self._u_max is not None:
            constraints.append(u_var <= np.tile(self._u_max, (N, 1)))

        prob = nvx.Problem(nvx.Minimize(cost), constraints, compile=True)
        prob.solve(solver=self._solver)

        self._prev_u = u_var.value.copy()

        x_traj = [state]
        x = state
        for k in range(N):
            x = self._f_np(x, u_var.value[k])
            x_traj.append(x)
        self._prev_x = np.array(x_traj)

        return u_var.value[0]

    @property
    def predicted_trajectory(self) -> np.ndarray:
        return self._prev_x

    @property
    def planned_inputs(self) -> np.ndarray:
        return self._prev_u
