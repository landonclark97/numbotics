"""Time parameterization for Bezier curves.

This module provides time reparameterization functionality for converting
geometric curves r(s) into time-parameterized trajectories r(φ(t)).
"""

from typing import Optional
import numpy as np
from scipy.optimize import brentq

from .bezier import BezierCurve


class TimeParameterization:
    """Time reparameterization φ(t) for a spatial curve.

    Transforms a spatial curve r(s) where s ∈ [0,1] (geometric parameter)
    into a time-parameterized curve r(φ(t)) where t is physical time.

    The mapping φ: [0, T] → [0, 1] should be:
    - Monotonically increasing: φ'(t) ≥ 0
    - Boundary conditions: φ(0) = 0, φ(T) = 1

    This allows us to use the chain rule for dynamics:
    - Position: r(φ(t))
    - Velocity: dr/ds * dφ/dt
    - Acceleration: d²r/ds² * (dφ/dt)² + dr/ds * d²φ/dt²

    Attributes:
        phi: BezierCurve representing s = φ(t) mapping
        duration: Total time duration T
    """

    def __init__(self, phi: BezierCurve, duration: float):
        """Initialize time parameterization.

        Args:
            phi: Bezier curve representing s = φ(t) where s ∈ [0,1]
                Should satisfy φ(0)=0 and φ(T)=1 for monotonicity
            duration: Total time duration T

        Raises:
            ValueError: If duration <= 0 or phi doesn't satisfy boundary conditions
        """
        if duration <= 0:
            raise ValueError(f"Duration must be positive, got {duration}")

        if phi.dimension != 1:
            raise ValueError(f"Time parameterization must be 1D, got {phi.dimension}D")

        # Check boundary conditions (with tolerance)
        start_val = phi(0.0)[0]
        end_val = phi(1.0)[0]

        if not np.isclose(start_val, 0.0, atol=1e-6):
            raise ValueError(f"φ(0) should be 0, got {start_val}")
        if not np.isclose(end_val, 1.0, atol=1e-6):
            raise ValueError(f"φ(T) should be 1, got {end_val}")

        self.phi = phi
        self.duration = duration

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate φ(t) to get geometric parameter.

        Args:
            t: Physical time in [0, T]

        Returns:
            Geometric parameter s ∈ [0, 1]
        """
        # Normalize time to [0, 1] for the Bezier curve
        t_normalized = np.asarray(t) / self.duration
        t_normalized = np.clip(t_normalized, 0.0, 1.0)

        result = self.phi(t_normalized)
        # Phi is 1D, so extract scalar/array
        if result.ndim == 1:
            return result[0]
        return result[:, 0]

    def velocity(self, t: float | np.ndarray) -> np.ndarray:
        """Compute dφ/dt (rate of progression along curve).

        Args:
            t: Physical time in [0, T]

        Returns:
            Time derivative dφ/dt
        """
        # Chain rule: dφ/dt = dφ/d(t_norm) * d(t_norm)/dt
        #                   = φ'(t_norm) * (1/T)
        t_normalized = np.asarray(t) / self.duration
        t_normalized = np.clip(t_normalized, 0.0, 1.0)

        dphi_dt_norm = self.phi.derivative(order=1)(t_normalized)
        dphi_dt = dphi_dt_norm / self.duration

        if dphi_dt.ndim == 1:
            return dphi_dt[0]
        return dphi_dt[:, 0]

    def acceleration(self, t: float | np.ndarray) -> np.ndarray:
        """Compute d²φ/dt² (acceleration of progression).

        Args:
            t: Physical time in [0, T]

        Returns:
            Second time derivative d²φ/dt²
        """
        # Chain rule: d²φ/dt² = d²φ/d(t_norm)² * (1/T)²
        t_normalized = np.asarray(t) / self.duration
        t_normalized = np.clip(t_normalized, 0.0, 1.0)

        d2phi_dt_norm2 = self.phi.derivative(order=2)(t_normalized)
        d2phi_dt2 = d2phi_dt_norm2 / (self.duration ** 2)

        if d2phi_dt2.ndim == 1:
            return d2phi_dt2[0]
        return d2phi_dt2[:, 0]

    @classmethod
    def from_constant_speed(cls, duration: float) -> 'TimeParameterization':
        """Create constant-speed (arc-length) parameterization.

        This gives φ(t) = t/T, which means the curve is traversed
        at constant speed in parameter space.

        Args:
            duration: Total time duration T

        Returns:
            TimeParameterization with linear φ(t)
        """
        # Linear Bezier: φ(t) = t/T maps [0,T] → [0,1]
        # We parameterize over [0,1] so the curve is just [0] -> [1]
        phi_curve = BezierCurve(np.array([[0.0], [1.0]]))
        return cls(phi_curve, duration)

    @classmethod
    def from_velocity_profile(cls, velocity_profile: BezierCurve,
                             duration: float) -> 'TimeParameterization':
        """Create time parameterization from a velocity profile.

        Given v(t) = dφ/dt, integrates to get φ(t).

        Args:
            velocity_profile: Bezier curve representing dφ/dt
            duration: Total time duration T

        Returns:
            TimeParameterization constructed by integrating velocity

        Note:
            This is approximate - integrates numerically then fits Bezier
        """
        from scipy.integrate import cumulative_trapezoid

        # Sample velocity profile
        t_samples = np.linspace(0, 1, 100)
        v_samples = velocity_profile(t_samples)
        if v_samples.ndim > 1:
            v_samples = v_samples[:, 0]

        # Integrate to get φ (cumulative distance)
        phi_samples = np.concatenate([[0.0], cumulative_trapezoid(v_samples, t_samples)])

        # Normalize to [0, 1]
        if phi_samples[-1] > 0:
            phi_samples = phi_samples / phi_samples[-1]

        # Fit Bezier curve to integrated result
        # For now, use linear interpolation (degree 1)
        # Could use higher degree fitting here
        control_points = np.column_stack([phi_samples])

        # Create Bezier from samples (simplified - just use endpoints for linear)
        phi_curve = BezierCurve(np.array([[phi_samples[0]], [phi_samples[-1]]]))

        return cls(phi_curve, duration)

    def is_monotonic(self, num_samples: int = 100) -> bool:
        """Check if φ(t) is monotonically increasing.

        Args:
            num_samples: Number of samples to check

        Returns:
            True if φ'(t) ≥ 0 for all sampled t
        """
        t_samples = np.linspace(0, self.duration, num_samples)
        velocities = self.velocity(t_samples)
        return np.all(velocities >= -1e-10)  # Allow small numerical errors

    def __repr__(self) -> str:
        return f"TimeParameterization(degree={self.phi.degree}, duration={self.duration})"

    def __str__(self) -> str:
        return f"Time parameterization with φ(t) of degree {self.phi.degree} over t ∈ [0, {self.duration}]"


class InverseTimeParameterization:
    """Inverse of a monotone Bezier time map h(s).

    This represents s = h^{-1}(t), where h maps geometric parameter s in [0, 1]
    to normalized time in [0, 1]. It provides the same interface as
    TimeParameterization for use by Trajectory.
    """

    def __init__(self, h: BezierCurve, duration: float):
        if duration <= 0:
            raise ValueError(f"Duration must be positive, got {duration}")
        if h.dimension != 1:
            raise ValueError(f"Inverse time map must be 1D, got {h.dimension}D")

        start_val = h(0.0)[0]
        end_val = h(1.0)[0]
        if not np.isclose(start_val, 0.0, atol=1e-6):
            raise ValueError(f"h(0) should be 0, got {start_val}")
        if not np.isclose(end_val, 1.0, atol=1e-6):
            raise ValueError(f"h(1) should be 1, got {end_val}")

        self.h = h
        self.duration = duration
        self._dh = h.derivative(order=1)
        self._d2h = h.derivative(order=2) if h.degree >= 2 else None

    def _inverse_scalar(self, t: float) -> float:
        tau = float(np.clip(t / self.duration, 0.0, 1.0))
        if tau <= 0.0:
            return 0.0
        if tau >= 1.0:
            return 1.0
        return float(brentq(lambda s: self.h(s)[0] - tau, 0.0, 1.0))

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        scalar_input = t_arr.ndim == 0
        values = np.atleast_1d(t_arr)
        result = np.array([self._inverse_scalar(t_i) for t_i in values])
        return result[0] if scalar_input else result.reshape(t_arr.shape)

    def velocity(self, t: float | np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        scalar_input = t_arr.ndim == 0
        s_vals = np.atleast_1d(self(t_arr))
        dh_ds = np.array([self._dh(s)[0] for s in s_vals])
        result = 1.0 / (self.duration * dh_ds)
        return result[0] if scalar_input else result.reshape(t_arr.shape)

    def acceleration(self, t: float | np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=float)
        scalar_input = t_arr.ndim == 0
        s_vals = np.atleast_1d(self(t_arr))
        dh_ds = np.array([self._dh(s)[0] for s in s_vals])
        if self._d2h is None:
            d2h_ds2 = np.zeros_like(dh_ds)
        else:
            d2h_ds2 = np.array([self._d2h(s)[0] for s in s_vals])
        result = -d2h_ds2 / ((self.duration ** 2) * (dh_ds ** 3))
        return result[0] if scalar_input else result.reshape(t_arr.shape)

    def is_monotonic(self, num_samples: int = 100) -> bool:
        t_samples = np.linspace(0, self.duration, num_samples)
        velocities = self.velocity(t_samples)
        return np.all(velocities >= -1e-10)

    @property
    def phi(self) -> BezierCurve:
        return self.h
