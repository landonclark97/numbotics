from typing import Callable

import numpy as np
from scipy.differentiate import jacobian as scipy_jacobian


def _vectorize(f):
    def wrapped(x):
        batch_shape = x.shape[1:]
        if not batch_shape:
            return f(x)
        flat_size = int(np.prod(batch_shape))
        results = []
        for i in range(flat_size):
            idx = np.unravel_index(i, batch_shape)
            results.append(f(x[(slice(None), *idx)]))
        return np.stack(results, axis=-1).reshape(results[0].shape + batch_shape)
    return wrapped


def _scipy_jacobian(f, x, u):
    n = x.shape[0]
    xu = np.concatenate([x, u])
    def f_xu(xu_):
        return f(xu_[:n], xu_[n:])
    J = scipy_jacobian(_vectorize(f_xu), xu).df
    return J[:, :n], J[:, n:]


def _autograd_jacobian(f, x, u):
    import autograd
    jac_x = autograd.jacobian(f, argnum=0)
    jac_u = autograd.jacobian(f, argnum=1)
    return np.asarray(jac_x(x, u)), np.asarray(jac_u(x, u))


def make_linearizer(f: Callable, jac='numerical') -> Callable:
    if jac == 'numerical':
        return lambda x, u: _scipy_jacobian(f, x, u)
    elif jac == 'autograd':
        return lambda x, u: _autograd_jacobian(f, x, u)
    elif callable(jac):
        return jac
    else:
        raise ValueError(f"Unknown jac option: {jac}. Use 'numerical', 'autograd', or a callable.")


def gradient(f: Callable, x: np.ndarray, jac='numerical') -> np.ndarray:
    if jac == 'numerical':
        def f_vec(x_):
            return np.atleast_1d(f(x_))
        J = scipy_jacobian(_vectorize(f_vec), x).df
        J = np.asarray(J)
        if J.shape[0] != 1:
            return J
        return np.atleast_1d(J[0])
    elif jac == 'autograd':
        import autograd
        return np.atleast_1d(np.asarray(autograd.grad(f)(x)))
    elif callable(jac):
        return np.atleast_1d(jac(x))
    else:
        raise ValueError(f"Unknown jac option: {jac}. Use 'numerical', 'autograd', or a callable.")
