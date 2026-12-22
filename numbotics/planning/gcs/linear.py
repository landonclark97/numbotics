"""Linear (straight-line) GCS motion planner."""

import numpy as np
import cvxpy as cp

from .base import GCSPlannerBase
from .roadmap import GCSRoadmap


class GCSLinearPlanner(GCSPlannerBase):
    """GCS planner for straight-line trajectories.

    Uses point-to-point straight line segments between regions.
    Minimizes total path length.

    Attributes:
        z: Dictionary of edge start points
        zp: Dictionary of edge end points
        l: Dictionary of edge lengths (costs)
    """

    def __init__(self, roadmap: GCSRoadmap, relax_binary: bool = False):
        """Initialize linear GCS planner.

        Args:
            roadmap: GCSRoadmap containing collision-free regions
            relax_binary: If True, use continuous relaxation for binary variables
        """
        super().__init__(roadmap, relax_binary)

        # Linear planner decision variables
        self.z = {}  # Edge start points
        self.zp = {}  # Edge end points
        self.l = {}  # Edge lengths

        # Create variables for all line graph edges
        for edge in self.roadmap.line_graph.edges():
            self._create_edge_variables(edge)

        # Build base constraints (roadmap edges only)
        self.base_constraints = self._build_base_constraints()

    def _create_edge_variables(self, edge) -> None:
        """Create decision variables for a single edge."""
        # Edge endpoints
        self.z[edge] = cp.Variable((self.dimension,))
        self.zp[edge] = cp.Variable((self.dimension,))

        # Flow variable
        if self.relax_binary:
            self.phi[edge] = cp.Variable(nonneg=True)
        else:
            self.phi[edge] = cp.Variable(boolean=True)

        # Length variable
        self.l[edge] = cp.Variable(nonneg=True)

    def _delete_edge_variables(self, edge) -> None:
        """Delete decision variables for a single edge."""
        if edge in self.z:
            del self.z[edge]
        if edge in self.zp:
            del self.zp[edge]
        if edge in self.l:
            del self.l[edge]
        if edge in self.phi:
            del self.phi[edge]

    def _build_base_constraints(self) -> list:
        """Build constraints for roadmap edges (line graph).

        Returns:
            List of cvxpy constraints
        """
        constraints = []

        for edge in self.roadmap.line_graph.edges():
            if edge not in self.phi:
                continue

            constraints.append(self.phi[edge] <= 1.0)

            # Get regions for this edge
            node1, node2 = edge
            region_start = self.roadmap.line_graph.nodes[node1]['region']
            region_end = self.roadmap.line_graph.nodes[node2]['region']

            # Perspective form: points must be in regions when edge is active
            constraints.append(region_start.A @ self.z[edge] <= region_start.b * self.phi[edge])
            constraints.append(region_end.A @ self.zp[edge] <= region_end.b * self.phi[edge])

        # NOTE: Edge length constraints are set in _build_objective() for all edge types
        # NOTE: Flow conservation for line graph nodes is handled dynamically
        # when start/goal are added, since edges may be added to self.graph later.
        # These constraints are therefore NOT included in base_constraints.

        return constraints

    def _build_flow_conservation_constraints(self) -> list:
        """Build flow conservation constraints for all line graph nodes.

        Must be called after start/goal are added since it operates on self.graph.

        Returns:
            List of cvxpy constraints
        """
        constraints = []

        # Flow conservation at line graph nodes
        for node in self.roadmap.line_graph.nodes():
            in_edges = [e for e in self.graph.in_edges(node) if e in self.phi]
            out_edges = [e for e in self.graph.out_edges(node) if e in self.phi]

            if len(in_edges) > 0 and len(out_edges) > 0:
                # Flow conservation: in_flow == out_flow
                in_flow = cp.sum([self.phi[e] for e in in_edges])
                out_flow = cp.sum([self.phi[e] for e in out_edges])
                constraints.append(in_flow == out_flow)
                constraints.append(out_flow <= 1.0)

                # Spatial continuity: Σ zp_in = Σ z_out
                in_points = cp.sum(cp.hstack([self.zp[e] for e in in_edges]), axis=0)
                out_points = cp.sum(cp.hstack([self.z[e] for e in out_edges]), axis=0)
                constraints.append(in_points == out_points)

        return constraints

    def _build_start_constraints(self) -> list:
        """Build constraints for start node.

        Returns:
            List of cvxpy constraints
        """
        if self.start_node is None:
            return []

        constraints = []

        for edge in self.graph.out_edges(self.start_node):
            if edge not in self.phi:
                continue

            constraints.append(self.phi[edge] <= 1.0)

            # Start point constraint: z = start
            constraints.append(self.z[edge] == self.start_point * self.phi[edge])

            # Check if this is direct start->goal edge
            if edge[1] == self.goal_node:
                # Direct edge: endpoint is goal
                constraints.append(self.zp[edge] == self.goal_point * self.phi[edge])
            else:
                # Regular edge: endpoint must be in target region
                region_end = self.roadmap.line_graph.nodes[edge[1]]['region']
                constraints.append(region_end.A @ self.zp[edge] <= region_end.b * self.phi[edge])

        # Flow conservation: exactly one outgoing edge
        out_edges = list(self.graph.out_edges(self.start_node))
        constraints.append(cp.sum([self.phi[e] for e in out_edges]) == 1.0)
        in_edges = list(self.graph.in_edges(self.start_node))
        constraints.append(cp.sum([self.phi[e] for e in in_edges]) == 0.0)

        return constraints

    def _build_goal_constraints(self) -> list:
        """Build constraints for goal node.

        Returns:
            List of cvxpy constraints
        """
        if self.goal_node is None:
            return []

        constraints = []

        for edge in self.graph.in_edges(self.goal_node):
            if edge not in self.phi:
                continue

            constraints.append(self.phi[edge] <= 1.0)

            # Goal point constraint: zp = goal
            constraints.append(self.zp[edge] == self.goal_point * self.phi[edge])

            # Check if this is direct start->goal edge
            if edge[0] == self.start_node:
                # Direct edge: start point is start
                constraints.append(self.z[edge] == self.start_point * self.phi[edge])
            else:
                # Regular edge: start must be in source region
                region_start = self.roadmap.line_graph.nodes[edge[0]]['region']
                constraints.append(region_start.A @ self.z[edge] <= region_start.b * self.phi[edge])

        # Flow conservation: exactly one incoming edge
        out_edges = list(self.graph.out_edges(self.goal_node))
        constraints.append(cp.sum([self.phi[e] for e in out_edges]) == 0.0)
        in_edges = list(self.graph.in_edges(self.goal_node))
        constraints.append(cp.sum([self.phi[e] for e in in_edges]) == 1.0)

        return constraints

    def _build_objective(self) -> tuple[cp.Expression, list]:
        """Build optimization objective (minimize total path length).

        Length constraints are built here for all edge types.

        Returns:
            Tuple of (objective expression, list of length constraints)
        """
        if len(self.l) == 0:
            raise ValueError("No edges in graph - cannot construct objective")

        length_constraints = []

        # Add length constraints for all edges
        for edge in self.graph.edges():
            if edge not in self.phi:
                continue
            length_constraints.append(self.l[edge] >= cp.norm(self.z[edge] - self.zp[edge]))

        objective = cp.sum(cp.hstack([self.l[e] for e in self.graph.edges()]))
        return objective, length_constraints

    def _optimize_fixed_path(self, path_edges: list, verbose: bool = False, solver=None) -> tuple:
        """Optimize waypoints along a fixed path (no perspective formulation).

        Given a fixed topology (sequence of edges), solve for optimal waypoints
        without binary variables or perspective constraints.

        Args:
            path_edges: Ordered list of edges from start to goal
            verbose: If True, print solve details
            solver: Solver to use (None = use default)

        Returns:
            Tuple (cost, waypoints) or (inf, None) if infeasible
        """
        from .base import DEFAULT_SOLVER

        # Create decision variables for waypoints along path
        waypoint_vars = [cp.Variable((self.dimension,)) for _ in range(len(path_edges) + 1)]
        length_vars = [cp.Variable(nonneg=True) for _ in range(len(path_edges))]

        constraints = []

        # Fix start and goal
        constraints.append(waypoint_vars[0] == self.start_point)
        constraints.append(waypoint_vars[-1] == self.goal_point)

        # For each edge in the path
        for i, edge in enumerate(path_edges):
            # Get regions for this edge
            if edge[0] == self.start_node:
                # Start edge: start is fixed, end must be in target region
                region_end = self.roadmap.line_graph.nodes[edge[1]]['region']
                constraints.append(region_end.A @ waypoint_vars[i + 1] <= region_end.b)
            elif edge[1] == self.goal_node:
                # Goal edge: end is fixed, start must be in source region
                region_start = self.roadmap.line_graph.nodes[edge[0]]['region']
                constraints.append(region_start.A @ waypoint_vars[i] <= region_start.b)
            else:
                # Regular line graph edge: both waypoints in respective regions
                node_start, node_end = edge
                region_start = self.roadmap.line_graph.nodes[node_start]['region']
                region_end = self.roadmap.line_graph.nodes[node_end]['region']
                constraints.append(region_start.A @ waypoint_vars[i] <= region_start.b)
                constraints.append(region_end.A @ waypoint_vars[i + 1] <= region_end.b)

            # Edge length constraint
            constraints.append(length_vars[i] >= cp.norm(waypoint_vars[i + 1] - waypoint_vars[i]))

        # Objective: minimize total path length
        objective = cp.sum(cp.hstack(length_vars))

        # Solve
        if solver is None:
            solver = DEFAULT_SOLVER

        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver=solver, verbose=False)

        if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            if verbose:
                print(f'  Path optimization failed: {problem.status}')
            return np.inf, None

        # Extract waypoints
        waypoints = np.array([var.value for var in waypoint_vars])
        cost = problem.value

        return cost, waypoints

    def _extract_solution(
        self,
        verbose: bool = False,
        rounding_strategy: str = 'mip',
        max_trials: int = 100,
        max_paths: int = 10,
        solver=None,
    ):
        """Extract solution from solved optimization.

        Args:
            verbose: If True, print extraction details
            rounding_strategy: Path extraction strategy
            max_trials: Maximum trials for random strategies
            max_paths: Maximum paths to extract
            solver: Solver to use for re-optimization (None = use default)

        Returns:
            Waypoints as numpy array of shape (num_waypoints, dimension)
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
            cost, waypoints = self._optimize_fixed_path(path_edges, verbose=verbose, solver=solver)

            if waypoints is None:
                if verbose:
                    print('Path optimization failed')
                return None

            if verbose:
                print(f'Path cost: {cost:.4f}')
                print(f'Path has {len(waypoints)} waypoints')

            return waypoints

        # For relaxed mode with multiple paths: re-optimize each and return best
        best_cost = np.inf
        best_waypoints = None

        for i, path_edges in enumerate(paths):
            # Re-optimize this path (no perspective formulation)
            cost, waypoints = self._optimize_fixed_path(path_edges, verbose=False, solver=solver)

            if waypoints is not None and cost < best_cost:
                best_cost = cost
                best_waypoints = waypoints

        if verbose and best_waypoints is not None:
            print(f'Evaluated {len(paths)} paths')
            print(f'Best path cost: {best_cost:.4f}')
            print(f'Best path has {len(best_waypoints)} waypoints')

        return best_waypoints
