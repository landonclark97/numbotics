import numpy as np
import pytest

from numbotics.control import CLFCBF
from numbotics.control.differentiation import gradient


def test_gradient_keeps_one_dimensional_shape():
    grad = gradient(lambda x: x[0] ** 2, np.array([3.0]))

    assert grad.shape == (1,)
    np.testing.assert_allclose(grad, np.array([6.0]))


def test_first_order_cbf_handles_one_dimensional_system():
    controller = CLFCBF(
        f=lambda x: np.array([0.0]),
        g=lambda x: np.array([[1.0]]),
        n=1,
        m=1,
        cbfs=[lambda x: x[0]],
        cbf_gains=[[1.0]],
        u_min=np.array([-10.0]),
        u_max=np.array([10.0]),
    )

    u = controller.compute(np.array([-2.0]))

    np.testing.assert_allclose(u, np.array([2.0]), atol=1e-5)


def test_second_order_cbf_double_integrator_constraint():
    controller = CLFCBF(
        f=lambda x: np.array([x[1], 0.0]),
        g=lambda x: np.array([[0.0], [1.0]]),
        n=2,
        m=1,
        cbfs=[lambda x: x[0]],
        cbf_relative_degrees=[2],
        cbf_gains=[[1.0, 1.0]],
        u_min=np.array([-10.0]),
        u_max=np.array([10.0]),
    )

    u = controller.compute(np.array([-1.0, 0.0]))

    np.testing.assert_allclose(u, np.array([1.0]), atol=1e-5)


def test_relaxed_cbf_handles_large_negative_row():
    controller = CLFCBF(
        f=lambda x: np.array([0.0]),
        g=lambda x: np.array([[0.0]]),
        n=1,
        m=1,
        cbfs=[lambda x: -1.0e6],
        cbf_gains=[[1.0]],
        cbf_relax=1.0,
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )

    u = controller.compute(np.array([0.0]))

    assert np.isfinite(u).all()
    assert -2.0 <= u[0] <= 2.0
    np.testing.assert_allclose(u, np.array([0.0]), atol=1e-5)


def test_cbf_metadata_mismatches_are_rejected():
    with pytest.raises(ValueError, match="cbf_relative_degrees"):
        CLFCBF(
            f=lambda x: np.array([0.0]),
            g=lambda x: np.array([[1.0]]),
            n=1,
            m=1,
            cbfs=[lambda x: x[0]],
            cbf_relative_degrees=[],
        )

    with pytest.raises(ValueError, match="gain list"):
        CLFCBF(
            f=lambda x: np.array([0.0]),
            g=lambda x: np.array([[1.0]]),
            n=1,
            m=1,
            cbfs=[lambda x: x[0]],
            cbf_relative_degrees=[2],
            cbf_gains=[[1.0]],
        )
