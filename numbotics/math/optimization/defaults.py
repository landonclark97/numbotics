"""Default solver selection with runtime verification.

This module tests solvers at import time to ensure they actually work,
not just that they're installed. For example, MOSEK may be installed but
have an expired license.
"""

import warnings
import cvxpy as cp


def _test_solver(solver, problem_type='general'):
    """Test if a solver actually works by solving a tiny problem.

    Args:
        solver: cvxpy solver constant (e.g., cp.MOSEK)
        problem_type: 'general' for standard convex, 'sdp' for semidefinite

    Returns:
        True if solver works, False otherwise
    """
    try:
        if problem_type == 'sdp':
            # Simple SDP: minimize trace(X) subject to X >= I (X is PSD)
            import numpy as np
            X = cp.Variable((2, 2), PSD=True)
            I = np.eye(2)
            constraints = [X >> I]  # X >= I
            objective = cp.Minimize(cp.trace(X))
        else:
            # Simple LP: minimize x subject to x >= 1
            x = cp.Variable()
            constraints = [x >= 1]
            objective = cp.Minimize(x)

        problem = cp.Problem(objective, constraints)
        problem.solve(solver=solver, verbose=False)

        # Check if solve succeeded
        return problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]
    except Exception:
        # Any error means solver doesn't work
        return False


def _select_solver(solver_priority, problem_type='general'):
    """Select first working solver from priority list.

    Args:
        solver_priority: List of (solver, name) tuples in priority order
        problem_type: 'general' or 'sdp'

    Returns:
        First working solver or None
    """
    for solver, name in solver_priority:
        if solver not in cp.installed_solvers():
            continue

        if _test_solver(solver, problem_type):
            return solver

    # No solver worked
    solver_names = [name for _, name in solver_priority]
    warnings.warn(
        f"No working {problem_type} solver found. "
        f"Tried: {', '.join(solver_names)}. "
        f"cvxpy will attempt to select a solver automatically.",
        RuntimeWarning
    )
    return None


# General convex optimization solver (for GCS planning, etc.)
# Priority: MOSEK > CLARABEL > ECOS > SCS
_GENERAL_PRIORITY = [
    (cp.MOSEK, 'MOSEK'),
    (cp.CLARABEL, 'CLARABEL'),
    (cp.ECOS, 'ECOS'),
    (cp.SCS, 'SCS'),
]

DEFAULT_SOLVER = _select_solver(_GENERAL_PRIORITY, problem_type='general')


# Semidefinite programming solver (for IRIS, ellipse fitting, etc.)
# Priority: MOSEK > CLARABEL > CVXOPT > SCS
_SDP_PRIORITY = [
    (cp.MOSEK, 'MOSEK'),
    (cp.CLARABEL, 'CLARABEL'),
    (cp.CVXOPT, 'CVXOPT'),
    (cp.SCS, 'SCS'),
]

SDP_SOLVER = _select_solver(_SDP_PRIORITY, problem_type='sdp')
