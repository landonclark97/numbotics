"""Trajectory representation as piecewise Bezier curves with time parameterization.

This module provides a unified trajectory interface that combines spatial paths
(piecewise Bezier curves) with time parameterization for handling dynamics.
"""

from typing import Optional, Literal
import numpy as np

from ..math.curves.bezier import BezierCurve
from ..math.curves.parameterization import TimeParameterization


class Trajectory:
    """Piecewise Bezier curve trajectory with time parameterization.

    A trajectory consists of:
    - Spatial path: sequence of Bezier curve segments r_i(s) where s ∈ [0,1]
    - Time mapping: φ_i(t) for each segment mapping time to curve parameter

    The full trajectory is r(φ(t)) where the chain rule gives:
    - Velocity: v(t) = dr/ds * dφ/dt
    - Acceleration: a(t) = d²r/ds² * (dφ/dt)² + dr/ds * d²φ/dt²

    Attributes:
        segments: List of BezierCurve segments (spatial path)
        time_params: List of TimeParameterization for each segment
        segment_times: Cumulative time at start of each segment
        total_duration: Total trajectory duration
    """

    def __init__(self, segments: list[BezierCurve],
                 time_params: Optional[list[TimeParameterization]] = None,
                 durations: Optional[list[float]] = None):
        """Initialize trajectory from Bezier segments.

        Args:
            segments: List of BezierCurve segments
            time_params: Optional list of TimeParameterization (one per segment)
                        If None, uses constant-speed parameterization
            durations: Optional segment durations. If time_params is None,
                      uses these to create constant-speed parameterizations.
                      If both are None, uses unit duration per segment.

        Raises:
            ValueError: If segments is empty or dimensions don't match
        """
        if not segments:
            raise ValueError("Must have at least one segment")

        # Check all segments have same dimension
        dimension = segments[0].dimension
        if not all(seg.dimension == dimension for seg in segments):
            raise ValueError("All segments must have the same dimension")

        self.segments = segments
        self.dimension = dimension

        # Set up time parameterization
        if time_params is not None:
            if len(time_params) != len(segments):
                raise ValueError(f"Number of time_params ({len(time_params)}) must match segments ({len(segments)})")
            self.time_params = time_params
        else:
            # Create constant-speed parameterizations
            if durations is None:
                # Default: unit duration per segment
                durations = [1.0] * len(segments)
            elif len(durations) != len(segments):
                raise ValueError(f"Number of durations ({len(durations)}) must match segments ({len(segments)})")

            self.time_params = [
                TimeParameterization.from_constant_speed(dur)
                for dur in durations
            ]

        # Compute cumulative segment start times
        self.segment_times = np.zeros(len(segments) + 1)
        for i in range(len(segments)):
            self.segment_times[i + 1] = self.segment_times[i] + self.time_params[i].duration

        self.total_duration = self.segment_times[-1]

    def _find_segment(self, t: float) -> tuple[int, float]:
        """Find which segment contains time t and compute local time.

        Args:
            t: Global time

        Returns:
            Tuple of (segment_index, local_time) where local_time is
            time within that segment's duration
        """
        t = np.clip(t, 0.0, self.total_duration)

        # Binary search for segment
        seg_idx = np.searchsorted(self.segment_times[1:], t, side='right')
        seg_idx = min(seg_idx, len(self.segments) - 1)

        local_t = t - self.segment_times[seg_idx]
        return seg_idx, local_t

    def __call__(self, t: float | np.ndarray) -> np.ndarray:
        """Evaluate trajectory position at time t: r(φ(t)).

        Args:
            t: Time value(s). Can be scalar or array.

        Returns:
            Position(s) on trajectory. Shape (dimension,) if t is scalar,
            (len(t), dimension) if t is array.
        """
        t = np.atleast_1d(t)
        scalar_input = t.shape == (1,)

        positions = np.zeros((len(t), self.dimension))
        for i, t_val in enumerate(t):
            seg_idx, local_t = self._find_segment(t_val)
            s = self.time_params[seg_idx](local_t)  # φ(t) -> curve parameter
            positions[i] = self.segments[seg_idx](s)

        if scalar_input:
            return positions[0]
        return positions

    def position(self, t: float) -> np.ndarray:
        """Get position at time t (alias for __call__).

        Args:
            t: Time value

        Returns:
            Position vector (dimension,)
        """
        return self(t)

    def velocity(self, t: float) -> np.ndarray:
        """Compute velocity at time t using chain rule: dr/ds * dφ/dt.

        Args:
            t: Time value

        Returns:
            Velocity vector (dimension,)
        """
        seg_idx, local_t = self._find_segment(t)

        # Get curve parameter and its derivative
        s = self.time_params[seg_idx](local_t)  # φ(t)
        ds_dt = self.time_params[seg_idx].velocity(local_t)  # dφ/dt

        # Get spatial derivative at s
        dr_ds_curve = self.segments[seg_idx].derivative(order=1)
        dr_ds = dr_ds_curve(s)

        # Chain rule: dr/dt = dr/ds * ds/dt
        return dr_ds * ds_dt

    def acceleration(self, t: float) -> np.ndarray:
        """Compute acceleration at time t using product rule.

        a(t) = d²r/ds² * (dφ/dt)² + dr/ds * d²φ/dt²

        Args:
            t: Time value

        Returns:
            Acceleration vector (dimension,)
        """
        seg_idx, local_t = self._find_segment(t)

        # Get curve parameter and derivatives
        s = self.time_params[seg_idx](local_t)  # φ(t)
        ds_dt = self.time_params[seg_idx].velocity(local_t)  # dφ/dt
        d2s_dt2 = self.time_params[seg_idx].acceleration(local_t)  # d²φ/dt²

        # Get spatial derivatives
        dr_ds_curve = self.segments[seg_idx].derivative(order=1)
        d2r_ds2_curve = self.segments[seg_idx].derivative(order=2)

        dr_ds = dr_ds_curve(s)
        d2r_ds2 = d2r_ds2_curve(s)

        # Product rule: a = d²r/ds² * (ds/dt)² + dr/ds * d²s/dt²
        return d2r_ds2 * (ds_dt ** 2) + dr_ds * d2s_dt2

    def sample(self, num_points: int, mode: Literal['time', 'arc'] = 'time') -> np.ndarray:
        """Sample points from trajectory.

        Args:
            num_points: Number of points to sample
            mode: Sampling mode:
                - 'time': Uniform in time
                - 'arc': Approximately uniform in arc length

        Returns:
            Array of shape (num_points, dimension)
        """
        if mode == 'time':
            t_samples = np.linspace(0, self.total_duration, num_points)
            return self(t_samples)
        elif mode == 'arc':
            # Sample more densely, then subsample uniformly by arc length
            # This is approximate
            dense_samples = self(np.linspace(0, self.total_duration, num_points * 10))
            # Compute cumulative arc length
            arc_lengths = np.zeros(len(dense_samples))
            for i in range(1, len(dense_samples)):
                arc_lengths[i] = arc_lengths[i-1] + np.linalg.norm(dense_samples[i] - dense_samples[i-1])

            # Interpolate to get uniform arc length samples
            uniform_arc = np.linspace(0, arc_lengths[-1], num_points)
            samples = np.zeros((num_points, self.dimension))
            for i, arc in enumerate(uniform_arc):
                idx = np.searchsorted(arc_lengths, arc)
                if idx >= len(dense_samples):
                    samples[i] = dense_samples[-1]
                else:
                    samples[i] = dense_samples[idx]
            return samples
        else:
            raise ValueError(f"Unknown sampling mode: {mode}")

    def arc_length(self) -> float:
        """Compute total arc length of trajectory.

        Returns:
            Total arc length
        """
        return sum(seg.arc_length() for seg in self.segments)

    @classmethod
    def from_waypoints(cls, waypoints: np.ndarray, degree: int = 1,
                      durations: Optional[list[float]] = None) -> 'Trajectory':
        """Create trajectory from waypoints.

        Args:
            waypoints: Array of shape (num_points, dimension)
            degree: Bezier degree for each segment (1=linear, 3=cubic)
            durations: Optional duration for each segment

        Returns:
            Trajectory connecting the waypoints
        """
        if waypoints.shape[0] < 2:
            raise ValueError("Need at least 2 waypoints")

        if degree == 1:
            # Linear segments: each consecutive pair
            segments = [
                BezierCurve(np.array([waypoints[i], waypoints[i+1]]))
                for i in range(len(waypoints) - 1)
            ]
        else:
            # Higher degree: fit curves between waypoints
            # For now, just use simple approach: elevate linear to desired degree
            segments = []
            for i in range(len(waypoints) - 1):
                seg = BezierCurve(np.array([waypoints[i], waypoints[i+1]]))
                # Elevate to desired degree
                while seg.degree < degree:
                    seg = seg.elevate_degree()
                segments.append(seg)

        return cls(segments, durations=durations)

    def to_waypoints(self, samples_per_segment: int = 10) -> np.ndarray:
        """Convert trajectory to dense waypoint representation.

        Args:
            samples_per_segment: Number of samples per segment

        Returns:
            Array of shape (total_samples, dimension)
        """
        all_samples = []
        for i, seg in enumerate(self.segments):
            # Sample segment (exclude endpoint except for last segment)
            include_end = (i == len(self.segments) - 1)
            if include_end:
                samples = seg.sample(samples_per_segment, include_endpoints=True)
            else:
                samples = seg.sample(samples_per_segment, include_endpoints=True)[:-1]
            all_samples.append(samples)

        return np.vstack(all_samples)

    def reparameterize_time(self, new_time_params: list[TimeParameterization]) -> 'Trajectory':
        """Create new trajectory with different time parameterization.

        Args:
            new_time_params: New time parameterizations for each segment

        Returns:
            New Trajectory with same spatial path but different timing
        """
        return Trajectory(self.segments, time_params=new_time_params)

    def reverse(self) -> 'Trajectory':
        """Create reversed trajectory (swap start and end).

        Returns:
            New Trajectory traversed in opposite direction
        """
        # Reverse segment order and flip each segment's control points
        reversed_segments = [
            BezierCurve(seg.control_points[::-1])
            for seg in reversed(self.segments)
        ]

        # Keep same time parameterizations but reversed
        reversed_time_params = list(reversed(self.time_params))

        return Trajectory(reversed_segments, time_params=reversed_time_params)

    def __repr__(self) -> str:
        return f"Trajectory({len(self.segments)} segments, duration={self.total_duration:.3f})"

    def __str__(self) -> str:
        return (f"Trajectory with {len(self.segments)} Bezier segments "
                f"in {self.dimension}D space, total duration {self.total_duration:.3f}s")


# Backwards compatibility: keep unit_bspline for existing code
def unit_bspline(control_points: np.ndarray, degree: int = 1):
    """Legacy B-spline function for backwards compatibility.

    Note: Consider using Trajectory.from_waypoints() for new code.

    Args:
        control_points: Array of shape (B, n) where B is number of control points
        degree: Degree of the B-spline

    Returns:
        scipy.interpolate.BSpline object
    """
    from scipy.interpolate import BSpline

    control_points = np.asarray(control_points)
    if control_points.ndim != 2:
        raise ValueError("control_points must be a 2D array (B x n)")

    B, _ = control_points.shape
    if degree >= B:
        raise ValueError("Degree must be less than the number of control points")

    knots = np.concatenate((
        np.zeros(degree),
        np.linspace(0, 1, B - degree + 1),
        np.ones(degree)
    ))
    return BSpline(knots, control_points, degree)
