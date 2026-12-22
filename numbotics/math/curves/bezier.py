"""Bezier curve implementation for trajectory representation.

This module provides a general Bezier curve class that supports arbitrary degree
curves, including linear (degree 1), quadratic (degree 2), and cubic (degree 3).
"""

from typing import Optional
import numpy as np
import scipy.special


class BezierCurve:
    """Bezier curve of arbitrary degree.

    A Bezier curve of degree n is defined by n+1 control points and is
    parameterized by t ∈ [0, 1]. Special cases:
    - Degree 0: Single point (1 control point)
    - Degree 1: Line segment (2 control points)
    - Degree 2: Quadratic Bezier (3 control points)
    - Degree 3: Cubic Bezier (4 control points)

    The curve is computed using the Bernstein basis:
        B(t) = Σᵢ bᵢ,ₙ(t) * Pᵢ
    where bᵢ,ₙ(t) = C(n,i) * t^i * (1-t)^(n-i) are Bernstein polynomials.

    Attributes:
        control_points: (n+1, dim) array of control points
        degree: Degree of the curve (n)
        dimension: Configuration space dimension (dim)
    """

    def __init__(self, control_points: np.ndarray):
        """Initialize Bezier curve from control points.

        Args:
            control_points: (n+1, dim) array of control points where n is the degree
                           Can also be 1D array for scalar curves

        Raises:
            ValueError: If control_points is empty or has invalid shape
        """
        self.control_points = np.atleast_2d(control_points)

        if self.control_points.shape[0] == 0:
            raise ValueError("Must have at least one control point")

        self.degree = self.control_points.shape[0] - 1
        self.dimension = self.control_points.shape[1]

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate curve at parameter t ∈ [0, 1].

        Uses de Casteljau's algorithm for numerical stability.

        Args:
            t: Parameter value(s) in [0, 1]. Can be scalar or array.

        Returns:
            Point(s) on curve. If t is scalar, returns (dimension,) array.
            If t is array of shape (k,), returns (k, dimension) array.
        """
        t = np.atleast_1d(t)
        scalar_input = t.shape == (1,)

        # Evaluate using de Casteljau's algorithm for each t value
        result = np.zeros((len(t), self.dimension))
        for i, t_val in enumerate(t):
            result[i] = self._de_casteljau(t_val)

        if scalar_input:
            return result[0]
        return result

    def _de_casteljau(self, t: float) -> np.ndarray:
        """Evaluate curve at single parameter using de Casteljau's algorithm.

        This algorithm is numerically stable and geometric in nature.

        Args:
            t: Parameter value in [0, 1]

        Returns:
            Point on curve (dimension,) array
        """
        # Create temporary array for computation
        points = np.copy(self.control_points)

        # De Casteljau's algorithm: repeatedly interpolate
        for r in range(1, self.degree + 1):
            for i in range(self.degree - r + 1):
                points[i] = (1 - t) * points[i] + t * points[i + 1]

        return points[0]

    def _bernstein_basis(self, t: float | np.ndarray) -> np.ndarray:
        """Compute Bernstein basis polynomials.

        Args:
            t: Parameter value(s) in [0, 1]

        Returns:
            Array of shape (degree+1,) if t is scalar, or (len(t), degree+1) if array
        """
        t = np.atleast_1d(t)
        n = self.degree

        # Binomial coefficients
        binom_coeffs = scipy.special.comb(n, np.arange(n + 1))

        # Compute Bernstein basis: C(n,i) * t^i * (1-t)^(n-i)
        basis = np.zeros((len(t), n + 1))
        for i in range(n + 1):
            basis[:, i] = binom_coeffs[i] * (t ** i) * ((1 - t) ** (n - i))

        return basis.squeeze()

    def derivative(self, order: int = 1) -> 'BezierCurve':
        """Compute derivative of the Bezier curve.

        The derivative of a degree-n Bezier curve is a degree-(n-order) curve.
        For a first derivative, the new control points are:
            Q_i = n * (P_{i+1} - P_i)

        Args:
            order: Order of derivative (1 for velocity, 2 for acceleration, etc.)

        Returns:
            BezierCurve representing the derivative

        Raises:
            ValueError: If order > degree (derivative would be zero)
        """
        if order == 0:
            return BezierCurve(self.control_points)

        if order > self.degree:
            raise ValueError(f"Cannot take derivative of order {order} for degree {self.degree} curve")

        # Compute first derivative control points
        P = self.control_points
        n = self.degree
        Q = n * (P[1:] - P[:-1])

        # Create derivative curve
        deriv_curve = BezierCurve(Q)

        # Recursively compute higher-order derivatives
        if order > 1:
            return deriv_curve.derivative(order - 1)

        return deriv_curve

    def arc_length(self, method: str = 'adaptive', tol: float = 1e-6) -> float:
        """Compute arc length of the curve.

        Args:
            method: Integration method ('adaptive' or 'gauss')
            tol: Tolerance for adaptive quadrature

        Returns:
            Arc length of the curve
        """
        if self.degree == 1:
            # Exact for line segments
            return np.linalg.norm(self.control_points[1] - self.control_points[0])

        # Numerical integration of ||dB/dt||
        if method == 'adaptive':
            from scipy.integrate import quad_vec
            deriv = self.derivative()

            def integrand(t):
                vel = deriv(t)
                return np.linalg.norm(vel)

            length, _ = quad_vec(integrand, 0, 1, epsabs=tol, epsrel=tol)
            return float(length)

        elif method == 'gauss':
            # Gauss-Legendre quadrature
            from scipy.integrate import fixed_quad
            deriv = self.derivative()

            def integrand(t):
                vel = deriv(t)
                return np.linalg.norm(vel)

            length, _ = fixed_quad(integrand, 0, 1, n=20)
            return float(length)

        else:
            raise ValueError(f"Unknown integration method: {method}")

    def elevate_degree(self) -> 'BezierCurve':
        """Increase curve degree by 1 without changing the curve shape.

        This is useful for degree matching when composing curves.

        Returns:
            BezierCurve of degree (n+1) representing the same curve
        """
        n = self.degree
        P = self.control_points

        # New control points for degree n+1
        Q = np.zeros((n + 2, self.dimension))
        Q[0] = P[0]
        Q[n + 1] = P[n]

        for i in range(1, n + 1):
            alpha = i / (n + 1)
            Q[i] = (1 - alpha) * P[i - 1] + alpha * P[i]

        return BezierCurve(Q)

    def split(self, t: float) -> tuple['BezierCurve', 'BezierCurve']:
        """Split curve at parameter t into two curves.

        Uses de Casteljau's algorithm to find the control points
        of the two subcurves.

        Args:
            t: Parameter value in [0, 1] at which to split

        Returns:
            Tuple of (left_curve, right_curve) where:
            - left_curve: BezierCurve from 0 to t
            - right_curve: BezierCurve from t to 1
        """
        if not 0 <= t <= 1:
            raise ValueError(f"Split parameter t={t} must be in [0, 1]")

        # De Casteljau's algorithm gives us the control points
        n = self.degree
        points = [self.control_points.copy()]

        for r in range(1, n + 1):
            new_points = np.zeros((n - r + 1, self.dimension))
            for i in range(n - r + 1):
                new_points[i] = (1 - t) * points[r - 1][i] + t * points[r - 1][i + 1]
            points.append(new_points)

        # Left curve control points: first column of the de Casteljau table
        left_ctrl = np.array([points[i][0] for i in range(n + 1)])

        # Right curve control points: diagonal of the de Casteljau table
        right_ctrl = np.array([points[n - i][i] for i in range(n + 1)])

        return BezierCurve(left_ctrl), BezierCurve(right_ctrl)

    def sample(self, num_points: int, include_endpoints: bool = True) -> np.ndarray:
        """Sample points uniformly in parameter space.

        Args:
            num_points: Number of points to sample
            include_endpoints: If True, include t=0 and t=1

        Returns:
            Array of shape (num_points, dimension)
        """
        if include_endpoints:
            t_vals = np.linspace(0, 1, num_points)
        else:
            t_vals = np.linspace(0, 1, num_points + 2)[1:-1]

        return self(t_vals)

    def closest_point(self, point: np.ndarray, num_samples: int = 100) -> tuple[np.ndarray, float]:
        """Find the closest point on the curve to a given point.

        This uses sampling followed by local optimization.

        Args:
            point: Query point of shape (dimension,)
            num_samples: Number of samples for initial search

        Returns:
            Tuple of (closest_point, t_value) where:
            - closest_point: Point on curve (dimension,) array
            - t_value: Parameter value in [0, 1]
        """
        from scipy.optimize import minimize_scalar

        def distance_sq(t):
            p = self(t)
            return np.sum((p - point) ** 2)

        # Sample to find good initial guess
        t_samples = np.linspace(0, 1, num_samples)
        distances = np.array([distance_sq(t) for t in t_samples])
        t_init = t_samples[np.argmin(distances)]

        # Local optimization
        result = minimize_scalar(distance_sq, bounds=(0, 1), method='bounded')
        t_opt = result.x

        return self(t_opt), t_opt

    def __repr__(self) -> str:
        return f"BezierCurve(degree={self.degree}, dimension={self.dimension})"

    def __str__(self) -> str:
        return f"Bezier curve of degree {self.degree} in {self.dimension}D space"
