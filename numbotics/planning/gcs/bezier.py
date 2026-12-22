"""Bezier curve GCS motion planner."""

from typing import Literal, Optional
from dataclasses import dataclass

import numpy as np
import cvxpy as cp

from .base import GCSPlannerBase
from .roadmap import GCSRoadmap
from ...math.curves.bezier import BezierCurve
from ...math.curves.parameterization import InverseTimeParameterization, TimeParameterization
from ..trajectories import Trajectory


@dataclass
class BezierPlannerParams:
    """Parameters for Bezier GCS trajectory optimization.

    Attributes:
        degree: Degree of Bezier curves (2 = quadratic, 3 = cubic, etc.)
        h_min: Minimum time derivative for monotonicity
        T_min: Minimum total trajectory duration
        T_max: Maximum total trajectory duration
        v_min: Minimum velocity bounds (None = no limit)
               Can be scalar or array of shape (dimension,)
        v_max: Maximum velocity bounds (None = no limit)
               Can be scalar or array of shape (dimension,)
        start_velocity: Start velocity (None = free)
        goal_velocity: Goal velocity (None = free)
        cost_weights: Tuple (a, b, c) for time/length/energy costs
        continuity: Inter-segment continuity constraint. None = no continuity,
                    "C0" = position/time continuity, "C1" = C0 plus tangent
                    continuity in position and time.
        deriv_order: Order of derivative for regularization (2 = acceleration, 3 = jerk, etc.)
                     None = no derivative regularization
        r_deriv_weight: Weight for spatial derivative regularization (None = 0.0)
        h_deriv_weight: Weight for time derivative regularization (None = 0.0)

    Note:
        C0 and C1 continuity constraints are both linear in the Bezier control
        points and time control points. C1 continuity matches endpoint
        derivatives with respect to the curve parameter and time parameter.

        Derivative regularization adds quadratic costs on higher-order derivatives
        to promote smooth trajectories. This is separate from the energy cost.
    """
    degree: int = 3
    h_min: float = 0.01
    T_min: float = 0.0
    T_max: float = 10.0
    v_min: Optional[np.ndarray | float] = None
    v_max: Optional[np.ndarray | float] = None
    start_velocity: Optional[np.ndarray] = None
    goal_velocity: Optional[np.ndarray] = None
    cost_weights: tuple[float, float, float] = (1.0, 0.0, 0.0)  # (time, length, energy)
    continuity: Optional[Literal["C0", "C1"]] = "C0"
    deriv_order: Optional[int] = None
    r_deriv_weight: Optional[float] = None
    h_deriv_weight: Optional[float] = None

    def __post_init__(self):
        """Validate parameters."""
        if self.degree < 2:
            raise ValueError("Bezier degree must be at least 2")
        if self.h_min <= 0:
            raise ValueError("h_min must be positive")
        if self.T_min < 0:
            raise ValueError("T_min must be non-negative")
        if self.T_max <= 0:
            raise ValueError("T_max must be positive")
        if self.T_min > self.T_max:
            raise ValueError("T_min must be <= T_max")

        # Convert velocity bounds to arrays if scalar
        if self.v_min is not None:
            self.v_min = np.atleast_1d(self.v_min)
        if self.v_max is not None:
            self.v_max = np.atleast_1d(self.v_max)

        # Convert velocities to arrays if needed
        if self.start_velocity is not None:
            self.start_velocity = np.atleast_1d(self.start_velocity)
        if self.goal_velocity is not None:
            self.goal_velocity = np.atleast_1d(self.goal_velocity)

        # Validate cost weights
        if len(self.cost_weights) != 3:
            raise ValueError("cost_weights must be tuple of 3 values (a, b, c)")
        if self.continuity not in (None, "C0", "C1"):
            raise ValueError('continuity must be one of None, "C0", or "C1"')

        # Validate derivative regularization parameters
        if self.deriv_order is not None:
            if not isinstance(self.deriv_order, int) or self.deriv_order < 2:
                raise ValueError("deriv_order must be an integer >= 2")
            if self.deriv_order > self.degree:
                raise ValueError(f"deriv_order ({self.deriv_order}) cannot exceed degree ({self.degree})")

        # Set default weights if not specified
        if self.r_deriv_weight is None:
            self.r_deriv_weight = 0.0
        if self.h_deriv_weight is None:
            self.h_deriv_weight = 0.0


class GCSBezierPlanner(GCSPlannerBase):
    """GCS planner for Bezier curve trajectories.

    Uses Bezier curves with time parameterization for smooth trajectories.
    Implements the formulation from Marcucci et al. (Science Robotics 2023).

    Attributes:
        params: BezierPlannerParams for optimization
        r: Dictionary of spatial control points for each edge
        h: Dictionary of time control points for each edge
        ell: Dictionary of edge costs
    """

    def __init__(self, roadmap: GCSRoadmap, params: BezierPlannerParams,
                 relax_binary: bool = False):
        """Initialize Bezier GCS planner.

        Args:
            roadmap: GCSRoadmap containing collision-free regions
            params: BezierPlannerParams for optimization
            relax_binary: If True, use continuous relaxation for binary variables
        """
        super().__init__(roadmap, relax_binary)

        self.params = params
        self.num_ctrl = params.degree + 1

        # Bezier planner decision variables
        self.r = {}  # Spatial control points
        self.h = {}  # Time control points
        self.ell = {}  # Edge costs

        # Create variables for all line graph edges
        for edge in self.roadmap.line_graph.edges():
            self._create_edge_variables(edge)

        # Build base constraints (roadmap edges only)
        self.base_constraints = self._build_base_constraints()

    def _create_edge_variables(self, edge) -> None:
        """Create decision variables for a single edge."""
        # Spatial control points (dimension-dimensional)
        self.r[edge] = [cp.Variable((self.dimension,)) for _ in range(self.num_ctrl)]

        # Time control points (1-dimensional, non-negative)
        self.h[edge] = [cp.Variable(nonneg=True) for _ in range(self.num_ctrl)]

        # Flow variable
        if self.relax_binary:
            self.phi[edge] = cp.Variable(nonneg=True)
        else:
            self.phi[edge] = cp.Variable(boolean=True)

        # Edge cost
        self.ell[edge] = cp.Variable(nonneg=True)

    def _delete_edge_variables(self, edge) -> None:
        """Delete decision variables for a single edge."""
        if edge in self.r:
            del self.r[edge]
        if edge in self.h:
            del self.h[edge]
        if edge in self.ell:
            del self.ell[edge]
        if edge in self.phi:
            del self.phi[edge]

    def _sum_vectors(self, vectors):
        """Sum a non-empty list of vector expressions without flattening them."""
        total = vectors[0]
        for vec in vectors[1:]:
            total = total + vec
        return total

    def _uses_c0_continuity(self) -> bool:
        return self.params.continuity in ("C0", "C1")

    def _uses_c1_continuity(self) -> bool:
        return self.params.continuity == "C1"

    def _shared_region_for_edge(self, edge):
        """Return the convex set used for a planner edge."""
        if edge[0] == self.start_node and edge[1] == self.goal_node:
            common = set(self.start_original_regions or []) & set(self.goal_original_regions or [])
            if not common:
                raise ValueError("Direct start-goal edge does not share an original region")
            return self.roadmap.regions[min(common)]

        if edge[0] == self.start_node:
            line_node = edge[1]
            common = set(line_node) & set(self.start_original_regions or [])
            if not common:
                raise ValueError(f"Start edge {edge} does not share an original region")
            return self.roadmap.regions[min(common)]

        if edge[1] == self.goal_node:
            line_node = edge[0]
            common = set(line_node) & set(self.goal_original_regions or [])
            if not common:
                raise ValueError(f"Goal edge {edge} does not share an original region")
            return self.roadmap.regions[min(common)]

        return self.roadmap.line_graph.edges[edge]['region']

    @staticmethod
    def _region_rhs(region, phi=None):
        if phi is None:
            return region.b
        return region.b * phi

    def _add_region_membership(self, constraints, region, point, phi=None) -> None:
        constraints.append(region.A @ point <= self._region_rhs(region, phi))

    def _add_edge_region_constraints(self, constraints, edge, r_ctrl, phi=None) -> None:
        """Constrain Bezier control points to the regions attached to an edge."""
        d = self.params.degree

        if edge[0] == self.start_node and edge[1] == self.goal_node:
            shared_region = self._shared_region_for_edge(edge)
            for k in range(1, d):
                self._add_region_membership(constraints, shared_region, r_ctrl[k], phi)
            return

        if edge[0] == self.start_node:
            shared_region = self._shared_region_for_edge(edge)
            target_region = self.roadmap.line_graph.nodes[edge[1]]['region']
            for k in range(1, d):
                self._add_region_membership(constraints, shared_region, r_ctrl[k], phi)
            self._add_region_membership(constraints, target_region, r_ctrl[d], phi)
            return

        if edge[1] == self.goal_node:
            source_region = self.roadmap.line_graph.nodes[edge[0]]['region']
            shared_region = self._shared_region_for_edge(edge)
            self._add_region_membership(constraints, source_region, r_ctrl[0], phi)
            for k in range(1, d):
                self._add_region_membership(constraints, shared_region, r_ctrl[k], phi)
            return

        source_region = self.roadmap.line_graph.nodes[edge[0]]['region']
        target_region = self.roadmap.line_graph.nodes[edge[1]]['region']
        shared_region = self._shared_region_for_edge(edge)
        self._add_region_membership(constraints, source_region, r_ctrl[0], phi)
        for k in range(1, d):
            self._add_region_membership(constraints, shared_region, r_ctrl[k], phi)
        self._add_region_membership(constraints, target_region, r_ctrl[d], phi)

    @staticmethod
    def _component_bound(bound, dim: int) -> float:
        if bound.size == 1:
            return bound[0]
        return bound[dim]

    def _add_velocity_bounds(self, constraints, r_ctrl, h_ctrl) -> None:
        if self.params.v_min is None and self.params.v_max is None:
            return

        d = self.params.degree
        for k in range(d):
            dr = r_ctrl[k + 1] - r_ctrl[k]
            dh = h_ctrl[k + 1] - h_ctrl[k]

            if self.params.v_min is not None:
                for dim in range(self.dimension):
                    constraints.append(
                        dr[dim] >= self._component_bound(self.params.v_min, dim) * dh
                    )

            if self.params.v_max is not None:
                for dim in range(self.dimension):
                    constraints.append(
                        dr[dim] <= self._component_bound(self.params.v_max, dim) * dh
                    )

    def _edge_cost_terms(self, r_ctrl, h_ctrl) -> list:
        d = self.params.degree
        a, b, c = self.params.cost_weights
        cost_terms = []

        if a > 0:
            cost_terms.append(a * (h_ctrl[d] - h_ctrl[0]))

        if b > 0:
            for k in range(d):
                cost_terms.append(b * cp.norm(r_ctrl[k + 1] - r_ctrl[k]))

        if c > 0:
            for k in range(d):
                dr = r_ctrl[k + 1] - r_ctrl[k]
                dh = h_ctrl[k + 1] - h_ctrl[k]
                cost_terms.append(c * cp.quad_over_lin(dr, dh))

        if self.params.deriv_order is not None:
            A_deriv = self._bezier_derivative_matrix(self.params.degree, self.params.deriv_order)
            scale = 2.0 / (1 + self.params.degree - self.params.deriv_order)

            if self.params.r_deriv_weight > 0:
                for dim in range(self.dimension):
                    r_dim_ctrl = cp.vstack([r_ctrl[k][dim] for k in range(self.num_ctrl)])
                    r_deriv_ctrl = A_deriv @ r_dim_ctrl
                    cost_terms.append(
                        self.params.r_deriv_weight * scale * cp.sum_squares(r_deriv_ctrl)
                    )

            if self.params.h_deriv_weight > 0:
                h_ctrl_vec = cp.vstack([h_ctrl[k] for k in range(self.num_ctrl)])
                h_deriv_ctrl = A_deriv @ h_ctrl_vec
                cost_terms.append(
                    self.params.h_deriv_weight * scale * cp.sum_squares(h_deriv_ctrl)
                )

        return cost_terms

    @staticmethod
    def _bezier_derivative_matrix(degree: int, deriv_order: int) -> np.ndarray:
        """Compute matrix mapping Bezier control points to derivative control points.

        For a Bezier curve of degree n with control points c_0, ..., c_n,
        the k-th derivative is a Bezier curve of degree (n-k) with control points
        that are linear combinations of the original control points.

        Args:
            degree: Degree of the Bezier curve
            deriv_order: Order of the derivative (1, 2, 3, ...)

        Returns:
            Matrix A of shape (n-k+1, n+1) such that deriv_control = A @ control
        """
        if deriv_order == 0:
            return np.eye(degree + 1)

        # Compute derivative matrix recursively
        # d^k/ds^k B(s) has control points: n!/(n-k)! * Δ^k c
        # where Δ is the forward difference operator
        A = np.eye(degree + 1)

        for k in range(deriv_order):
            n = degree - k  # Current degree
            # Forward difference matrix: (c_1 - c_0, c_2 - c_1, ..., c_n - c_{n-1})
            D = np.zeros((n, n + 1))
            for i in range(n):
                D[i, i] = -1
                D[i, i + 1] = 1

            # Multiply by binomial coefficient n!/(n-k)! = n*(n-1)*...*(n-k+1)
            coeff = n
            A = coeff * (D @ A)

        return A

    def _build_base_constraints(self) -> list:
        """Build constraints for roadmap edges (line graph).

        Implements the formulation from Marcucci et al. (Science Robotics 2023):
        - Constraint (7a): Spatial control points in regions (perspective form)
        - Constraint (7b): Time monotonicity h_{k+1} - h_k >= h_min
        - Constraint (7c): Velocity bounds (perspective form)
        Returns:
            List of cvxpy constraints
        """
        constraints = []
        d = self.params.degree

        for edge in self.roadmap.line_graph.edges():
            if edge not in self.phi:
                continue

            constraints.append(self.phi[edge] <= 1.0)

            # (7a) Spatial control points in regions: segment endpoints lie in
            # the source/target node regions, while interior control points can
            # use the shared bridge region between them.
            self._add_edge_region_constraints(constraints, edge, self.r[edge], self.phi[edge])

            # (7b) Monotonicity: h_{i,k+1} - h_{i,k} >= h_min * phi[edge]
            for k in range(d):
                h_deriv = self.h[edge][k + 1] - self.h[edge][k]
                constraints.append(h_deriv >= self.params.h_min * self.phi[edge])

            # (7c) Velocity limits: v_min * dh <= dr <= v_max * dh
            self._add_velocity_bounds(constraints, self.r[edge], self.h[edge])

        # Flow conservation is built after start/goal are added because it
        # depends on the full planning graph, not only the roadmap line graph.

        return constraints

    def _build_flow_conservation_constraints(self) -> list:
        """Build flow conservation and optional continuity constraints.

        Must be called after start/goal are added since it operates on self.graph.

        Returns:
            List of cvxpy constraints
        """
        constraints = []
        d = self.params.degree

        # Flow conservation and continuity for line graph nodes
        for node in self.roadmap.line_graph.nodes():
            in_edges = [e for e in self.graph.in_edges(node) if e in self.phi]
            out_edges = [e for e in self.graph.out_edges(node) if e in self.phi]

            if len(in_edges) > 0 and len(out_edges) > 0:
                # Flow conservation
                in_flow = cp.sum([self.phi[e] for e in in_edges])
                out_flow = cp.sum([self.phi[e] for e in out_edges])
                constraints.append(in_flow == out_flow)
                constraints.append(out_flow <= 1.0)

                if self._uses_c0_continuity():
                    # C0 spatial continuity: Σ r_in[d] = Σ r_out[0]
                    in_spatial = self._sum_vectors([self.r[e][d] for e in in_edges])
                    out_spatial = self._sum_vectors([self.r[e][0] for e in out_edges])
                    constraints.append(in_spatial == out_spatial)

                    # C0 time continuity: Σ h_in[d] = Σ h_out[0]
                    in_time = cp.sum([self.h[e][d] for e in in_edges])
                    out_time = cp.sum([self.h[e][0] for e in out_edges])
                    constraints.append(in_time == out_time)

                if self._uses_c1_continuity():
                    # C1 continuity: match endpoint derivatives. The degree
                    # factor cancels because all segments share the same degree.
                    in_dr = self._sum_vectors([self.r[e][d] - self.r[e][d - 1] for e in in_edges])
                    out_dr = self._sum_vectors([self.r[e][1] - self.r[e][0] for e in out_edges])
                    constraints.append(in_dr == out_dr)

                    in_dh = cp.sum([self.h[e][d] - self.h[e][d - 1] for e in in_edges])
                    out_dh = cp.sum([self.h[e][1] - self.h[e][0] for e in out_edges])
                    constraints.append(in_dh == out_dh)

        return constraints

    def _build_start_constraints(self) -> list:
        """Build constraints for start node.

        Implements Section 5.3 boundary conditions from the paper.

        Returns:
            List of cvxpy constraints
        """
        if self.start_node is None:
            return []

        constraints = []
        d = self.params.degree

        for edge in self.graph.out_edges(self.start_node):
            if edge not in self.phi:
                continue

            constraints.append(self.phi[edge] <= 1.0)

            # r_{i,0} = q_0 (first control point at start)
            constraints.append(self.r[edge][0] == self.start_point * self.phi[edge])

            # h_{i,0} = 0 (time starts at 0)
            constraints.append(self.h[edge][0] == 0)

            # Start velocity constraint: ṙ_{i,0} = ḣ_{i,0} * q̇_0
            if self.params.start_velocity is not None:
                dr_i0 = d * (self.r[edge][1] - self.r[edge][0])
                dh_i0 = d * (self.h[edge][1] - self.h[edge][0])
                for dim in range(self.dimension):
                    constraints.append(
                        dr_i0[dim] == dh_i0 * self.params.start_velocity[dim]
                    )

            if edge[1] == self.goal_node:
                # Last control point at goal
                constraints.append(self.r[edge][d] == self.goal_point * self.phi[edge])
            self._add_edge_region_constraints(constraints, edge, self.r[edge], self.phi[edge])

            # Monotonicity constraints
            for k in range(d):
                h_deriv = self.h[edge][k + 1] - self.h[edge][k]
                constraints.append(h_deriv >= self.params.h_min * self.phi[edge])

            # Velocity constraints
            self._add_velocity_bounds(constraints, self.r[edge], self.h[edge])

            # Time bounds (h[0] >= 0 is implied by nonneg=True in variable definition)
            constraints.append(self.h[edge][d] <= self.params.T_max * self.phi[edge])

        # Flow conservation: exactly one outgoing edge
        out_edges = list(self.graph.out_edges(self.start_node))
        constraints.append(cp.sum([self.phi[e] for e in out_edges]) == 1.0)
        in_edges = list(self.graph.in_edges(self.start_node))
        constraints.append(cp.sum([self.phi[e] for e in in_edges]) == 0.0)

        return constraints

    def _build_goal_constraints(self) -> list:
        """Build constraints for goal node.

        Implements Section 5.3 boundary conditions from the paper.

        Returns:
            List of cvxpy constraints
        """
        if self.goal_node is None:
            return []

        constraints = []
        d = self.params.degree

        for edge in self.graph.in_edges(self.goal_node):
            if edge not in self.phi:
                continue

            constraints.append(self.phi[edge] <= 1.0)

            # r_{i,d} = q_T (last control point at goal)
            constraints.append(self.r[edge][d] == self.goal_point * self.phi[edge])

            # h_{i,d} ∈ [T_min, T_max]
            constraints.append(self.h[edge][d] >= self.params.T_min * self.phi[edge])
            constraints.append(self.h[edge][d] <= self.params.T_max * self.phi[edge])

            # Goal velocity constraint: ṙ_{i,d-1} = ḣ_{i,d-1} * q̇_T
            if self.params.goal_velocity is not None:
                dr_id_minus_1 = d * (self.r[edge][d] - self.r[edge][d-1])
                dh_id_minus_1 = d * (self.h[edge][d] - self.h[edge][d-1])
                for dim in range(self.dimension):
                    constraints.append(
                        dr_id_minus_1[dim] == dh_id_minus_1 * self.params.goal_velocity[dim]
                    )

            if edge[0] == self.start_node:
                # First control point at start
                constraints.append(self.r[edge][0] == self.start_point * self.phi[edge])
            self._add_edge_region_constraints(constraints, edge, self.r[edge], self.phi[edge])

            # Monotonicity constraints
            for k in range(d):
                h_deriv = self.h[edge][k + 1] - self.h[edge][k]
                constraints.append(h_deriv >= self.params.h_min * self.phi[edge])

            # Velocity constraints
            self._add_velocity_bounds(constraints, self.r[edge], self.h[edge])

            # Time bounds (h[0] >= 0 is implied by nonneg=True in variable definition)
            constraints.append(self.h[edge][d] <= self.params.T_max * self.phi[edge])

        # Flow conservation: exactly one incoming edge
        out_edges = list(self.graph.out_edges(self.goal_node))
        constraints.append(cp.sum([self.phi[e] for e in out_edges]) == 0.0)
        in_edges = list(self.graph.in_edges(self.goal_node))
        constraints.append(cp.sum([self.phi[e] for e in in_edges]) == 1.0)

        return constraints

    def _build_objective(self) -> tuple[cp.Expression, list]:
        """Build optimization objective (minimize sum of edge costs).

        Cost constraints are built here for all edge types:
        - Line graph edges: Full cost (time + length + energy + regularization)
        - Start edges: Full cost
        - Goal edges: Full cost
        - Direct start->goal: Full cost

        Returns:
            Tuple of (objective expression, list of cost constraints)
        """
        if len(self.ell) == 0:
            raise ValueError("No edges in graph - cannot construct objective")

        cost_constraints = []
        active_edges = []

        for edge in self.graph.edges():
            if edge not in self.phi:
                continue

            active_edges.append(edge)
            cost_terms = self._edge_cost_terms(self.r[edge], self.h[edge])

            if cost_terms:
                cost_constraints.append(self.ell[edge] >= cp.sum(cost_terms))
            else:
                cost_constraints.append(self.ell[edge] == 0)

        objective = cp.sum(cp.hstack([self.ell[e] for e in active_edges]))
        return objective, cost_constraints

    def _optimize_fixed_path(self, path_edges: list, verbose: bool = False, solver=None) -> tuple:
        """Optimize Bezier control points along a fixed path (no perspective formulation).

        Given a fixed topology (sequence of edges), solve for optimal Bezier control points
        without binary variables or perspective constraints.

        Args:
            path_edges: Ordered list of edges from start to goal
            verbose: If True, print solve details
            solver: Solver to use (None = use default)

        Returns:
            Tuple (cost, trajectory) or (inf, None) if infeasible
        """
        from .base import DEFAULT_SOLVER

        d = self.params.degree

        # Create decision variables for control points along path
        r_vars = {}  # Spatial control points for each edge
        h_vars = {}  # Time control points for each edge
        ell_vars = {}  # Edge costs

        for edge in path_edges:
            r_vars[edge] = [cp.Variable((self.dimension,)) for _ in range(self.num_ctrl)]
            h_vars[edge] = [cp.Variable(nonneg=True) for _ in range(self.num_ctrl)]
            ell_vars[edge] = cp.Variable(nonneg=True)

        constraints = []

        # For each edge in the path
        for edge in path_edges:
            self._add_edge_region_constraints(constraints, edge, r_vars[edge])

            # (7b) Time monotonicity: h_{k+1} - h_k >= h_min
            for k in range(d):
                h_deriv = h_vars[edge][k + 1] - h_vars[edge][k]
                constraints.append(h_deriv >= self.params.h_min)

            # (7c) Velocity limits
            self._add_velocity_bounds(constraints, r_vars[edge], h_vars[edge])

            # Edge cost constraints (Eq 9 & 10)
            cost_terms = self._edge_cost_terms(r_vars[edge], h_vars[edge])

            if cost_terms:
                constraints.append(ell_vars[edge] >= cp.sum(cost_terms))
            else:
                constraints.append(ell_vars[edge] == 0)

        # Boundary conditions: start
        first_edge = path_edges[0]
        constraints.append(r_vars[first_edge][0] == self.start_point)
        constraints.append(h_vars[first_edge][0] == 0)

        # Start velocity constraint
        if self.params.start_velocity is not None:
            dr_i0 = d * (r_vars[first_edge][1] - r_vars[first_edge][0])
            dh_i0 = d * (h_vars[first_edge][1] - h_vars[first_edge][0])
            for dim in range(self.dimension):
                constraints.append(dr_i0[dim] == dh_i0 * self.params.start_velocity[dim])

        # Boundary conditions: goal
        last_edge = path_edges[-1]
        constraints.append(r_vars[last_edge][d] == self.goal_point)
        constraints.append(h_vars[last_edge][d] >= self.params.T_min)
        constraints.append(h_vars[last_edge][d] <= self.params.T_max)

        # Goal velocity constraint
        if self.params.goal_velocity is not None:
            dr_id = d * (r_vars[last_edge][d] - r_vars[last_edge][d-1])
            dh_id = d * (h_vars[last_edge][d] - h_vars[last_edge][d-1])
            for dim in range(self.dimension):
                constraints.append(dr_id[dim] == dh_id * self.params.goal_velocity[dim])

        # Continuity at interior nodes
        for i in range(len(path_edges) - 1):
            edge_in = path_edges[i]
            edge_out = path_edges[i + 1]

            if self._uses_c0_continuity():
                # Spatial continuity: r_in[d] = r_out[0]
                constraints.append(r_vars[edge_in][d] == r_vars[edge_out][0])

                # Time continuity: h_in[d] = h_out[0]
                constraints.append(h_vars[edge_in][d] == h_vars[edge_out][0])

            if self._uses_c1_continuity():
                # Match endpoint derivatives. The degree factor cancels because
                # every segment uses the same Bezier degree.
                constraints.append(
                    r_vars[edge_in][d] - r_vars[edge_in][d - 1]
                    == r_vars[edge_out][1] - r_vars[edge_out][0]
                )
                constraints.append(
                    h_vars[edge_in][d] - h_vars[edge_in][d - 1]
                    == h_vars[edge_out][1] - h_vars[edge_out][0]
                )

        # Objective: minimize total path cost
        objective = cp.sum(cp.hstack([ell_vars[e] for e in path_edges]))

        # Solve
        if solver is None:
            solver = DEFAULT_SOLVER

        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver=solver, verbose=False)

        if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            if verbose:
                print(f'  Path optimization failed: {problem.status}')
            return np.inf, None

        # Extract trajectory
        segments = []
        time_params = []

        for edge in path_edges:
            # Get spatial control points
            control_points = np.array([r_vars[edge][k].value for k in range(self.num_ctrl)])
            segments.append(BezierCurve(control_points))

            # Get time control points
            h_ctrl = np.array([h_vars[edge][k].value for k in range(self.num_ctrl)])
            duration = h_ctrl[-1] - h_ctrl[0]

            if duration < 1e-10:
                # Degenerate case: near-zero duration
                time_params.append(TimeParameterization.from_constant_speed(1e-6))
            else:
                # Normalize h to create φ(t) that maps [0, duration] → [0, 1]
                h_normalized = (h_ctrl - h_ctrl[0]) / duration
                h_curve = BezierCurve(h_normalized.reshape(-1, 1))
                time_params.append(InverseTimeParameterization(h_curve, duration))

        trajectory = Trajectory(segments, time_params=time_params)
        cost = problem.value

        return cost, trajectory

    def _extract_solution(
        self,
        verbose: bool = False,
        rounding_strategy: str = 'mip',
        max_trials: int = 100,
        max_paths: int = 10,
        solver=None
    ) -> Trajectory:
        """Extract Bezier trajectory from solved optimization.

        Args:
            verbose: If True, print extraction details
            rounding_strategy: Path extraction strategy
            max_trials: Maximum trials for random strategies
            max_paths: Maximum paths to extract
            solver: Solver to use for re-optimization (None = use default)

        Returns:
            Trajectory object with Bezier segments and time parameterizations
        """
        # Extract candidate paths using rounding module
        paths = self._extract_paths_from_flows(
            rounding_strategy=rounding_strategy,
            max_trials=max_trials,
            max_paths=max_paths,
            verbose=verbose
        )

        if len(paths) == 0:
            if verbose:
                print('No valid paths found')
            return None

        # For binary mode (MIP) or single path, optimize the path
        if not self.relax_binary or len(paths) == 1:
            path_edges = paths[0]

            # Re-optimize the fixed path
            cost, trajectory = self._optimize_fixed_path(path_edges, verbose=verbose, solver=solver)

            if trajectory is None:
                if verbose:
                    print('Path optimization failed')
                return None

            if verbose:
                print(f'Trajectory cost: {cost:.4f}')
                print(f'Trajectory duration: {trajectory.total_duration:.4f}s')
                print(f'Trajectory has {len(trajectory.segments)} Bezier segments')

            return trajectory

        # For relaxed mode with multiple paths: re-optimize each and return best
        best_cost = np.inf
        best_trajectory = None

        for path_edges in paths:
            # Re-optimize this path (no perspective formulation)
            cost, trajectory = self._optimize_fixed_path(path_edges, verbose=False, solver=solver)

            if trajectory is not None and cost < best_cost:
                best_cost = cost
                best_trajectory = trajectory

        if verbose and best_trajectory is not None:
            print(f'Evaluated {len(paths)} paths')
            print(f'Best trajectory cost: {best_cost:.4f}')
            print(f'Best trajectory duration: {best_trajectory.total_duration:.4f}s')
            print(f'Best trajectory has {len(best_trajectory.segments)} Bezier segments')

        return best_trajectory
