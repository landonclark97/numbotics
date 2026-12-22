"""Base class for GCS motion planners."""

from typing import Optional
from abc import ABC, abstractmethod

import numpy as np
import cvxpy as cp
import networkx as nx

from numbotics.math.optimization import DEFAULT_SOLVER
from .roadmap import GCSRoadmap
from . import rounding


class GCSPlannerBase(ABC):
    """Base class for Graph of Convex Sets motion planners.

    The GCS planner formulates motion planning as a mixed-integer convex optimization
    problem over a graph where nodes represent convex regions and edges represent
    transitions between regions.

    Attributes:
        roadmap: GCSRoadmap containing region and line graphs
        graph: NetworkX graph used for planning (includes line graph + start/goal)
        dimension: Configuration space dimension
        relax_binary: If True, use continuous relaxation instead of binary constraints
    """

    def __init__(self, roadmap: GCSRoadmap, relax_binary: bool = False):
        """Initialize GCS planner.

        Args:
            roadmap: GCSRoadmap containing collision-free regions
            relax_binary: If True, use continuous relaxation for binary variables
        """
        self.roadmap = roadmap
        self.dimension = roadmap.dimension
        self.relax_binary = relax_binary

        # Planning graph starts as copy of line graph
        self.graph = roadmap.line_graph.copy()

        # Start/goal tracking
        self.start_node = None
        self.goal_node = None
        self.start_point = None
        self.goal_point = None
        self.start_original_regions = None
        self.goal_original_regions = None

        # Decision variables (to be initialized by subclasses)
        self.phi = {}  # Edge flow variables (common to all planners)

        # Constraint tracking
        self.base_constraints = []  # Constraints on roadmap edges (never change)
        self.start_constraints = []  # Constraints for start node
        self.goal_constraints = []  # Constraints for goal node

    @abstractmethod
    def _create_edge_variables(self, edge) -> None:
        """Create decision variables for a single edge.

        Args:
            edge: Edge tuple (node1, node2)
        """
        pass

    @abstractmethod
    def _delete_edge_variables(self, edge) -> None:
        """Delete decision variables for a single edge.

        Args:
            edge: Edge tuple (node1, node2)
        """
        pass

    @abstractmethod
    def _build_base_constraints(self) -> list:
        """Build constraints for roadmap edges (line graph).

        Returns:
            List of cvxpy constraints
        """
        pass

    @abstractmethod
    def _build_start_constraints(self) -> list:
        """Build constraints for start node.

        Returns:
            List of cvxpy constraints
        """
        pass

    @abstractmethod
    def _build_goal_constraints(self) -> list:
        """Build constraints for goal node.

        Returns:
            List of cvxpy constraints
        """
        pass

    @abstractmethod
    def _build_objective(self) -> tuple[cp.Expression, list] | cp.Expression:
        """Build optimization objective and associated constraints.

        Returns:
            Either:
            - Tuple of (objective expression, list of objective-related constraints)
            - Just objective expression (for backward compatibility)
        """
        pass

    @abstractmethod
    def _build_flow_conservation_constraints(self) -> list:
        """Build flow constraints

        Returns:
            List of cvxpy constraints
        """
        pass

    @abstractmethod
    def _extract_solution(
        self,
        verbose: bool = False,
        rounding_strategy: str = 'mip',
        max_trials: int = 100,
        max_paths: int = 10,
        solver=None
    ):
        """Extract solution from solved optimization.

        Args:
            verbose: If True, print extraction details
            rounding_strategy: Path extraction strategy
            max_trials: Maximum trials for random strategies
            max_paths: Maximum paths to extract
            solver: Solver to use for re-optimization (None = use default)

        Returns:
            Solution (format depends on subclass)
        """
        pass

    def add_start(self, start: np.ndarray):
        """Add start configuration to the planning problem.

        Args:
            start: Start configuration (numpy array of shape (dimension,))

        Raises:
            ValueError: If start dimension doesn't match or start already exists
        """
        if self.start_node is not None:
            raise ValueError("Start configuration already exists. Call clear_start() first.")

        if start.shape[0] != self.dimension:
            raise ValueError(f"Start dimension {start.shape[0]} doesn't match problem dimension {self.dimension}")

        self.start_point = start

        # Find which original regions contain the start point
        start_original_regions = []
        for i, region in enumerate(self.roadmap.regions):
            if region.contains(start):
                start_original_regions.append(i)

        if len(start_original_regions) == 0:
            raise ValueError("Start point is not contained in any original region")

        # Add start node to graph
        self.start_node = 'start'
        self.graph.add_node(self.start_node)

        # Connect start to line graph nodes that involve any start regions
        for line_node in self.roadmap.line_graph.nodes():
            if line_node[0] in start_original_regions or line_node[1] in start_original_regions:
                edge = (self.start_node, line_node)
                self.graph.add_edge(*edge)
                self._create_edge_variables(edge)

        # Store start regions
        self.start_original_regions = start_original_regions

        # Check if we can add direct start->goal edge
        if self.goal_node is not None and self.goal_original_regions is not None:
            self._add_direct_start_goal_edge()

        # Rebuild start constraints
        self.start_constraints = self._build_start_constraints()

    def add_goal(self, goal: np.ndarray):
        """Add goal configuration to the planning problem.

        Args:
            goal: Goal configuration (numpy array of shape (dimension,))

        Raises:
            ValueError: If goal dimension doesn't match or goal already exists
        """
        if self.goal_node is not None:
            raise ValueError("Goal configuration already exists. Call clear_goal() first.")

        if goal.shape[0] != self.dimension:
            raise ValueError(f"Goal dimension {goal.shape[0]} doesn't match problem dimension {self.dimension}")

        self.goal_point = goal

        # Find which original regions contain the goal point
        goal_original_regions = []
        for i, region in enumerate(self.roadmap.regions):
            if region.contains(goal):
                goal_original_regions.append(i)

        if len(goal_original_regions) == 0:
            raise ValueError("Goal point is not contained in any original region")

        # Add goal node to graph
        self.goal_node = 'goal'
        self.graph.add_node(self.goal_node)

        # Connect goal to line graph nodes that involve any goal regions
        for line_node in self.roadmap.line_graph.nodes():
            if line_node[0] in goal_original_regions or line_node[1] in goal_original_regions:
                edge = (line_node, self.goal_node)
                self.graph.add_edge(*edge)
                self._create_edge_variables(edge)

        # Store goal regions
        self.goal_original_regions = goal_original_regions

        # Check if we can add direct start->goal edge
        if self.start_node is not None and self.start_original_regions is not None:
            self._add_direct_start_goal_edge()

        # Rebuild goal constraints
        self.goal_constraints = self._build_goal_constraints()

    def _add_direct_start_goal_edge(self):
        """Add direct edge from start to goal if they share a common region."""
        if self.start_original_regions is None or self.goal_original_regions is None:
            return

        common_regions = set(self.start_original_regions) & set(self.goal_original_regions)
        if not common_regions:
            return

        # Check if edge already exists
        edge = (self.start_node, self.goal_node)
        if self.graph.has_edge(*edge):
            return

        # Add direct edge
        self.graph.add_edge(*edge)
        self._create_edge_variables(edge)

        # Rebuild constraints since we added a new edge
        self.start_constraints = self._build_start_constraints()
        self.goal_constraints = self._build_goal_constraints()

    def clear_start(self):
        """Remove start node and all associated edges and variables."""
        if self.start_node is None:
            return

        # Get all edges involving start
        start_edges = list(self.graph.out_edges(self.start_node)) + \
                     list(self.graph.in_edges(self.start_node))

        # Remove variables for these edges
        for edge in start_edges:
            self._delete_edge_variables(edge)

        # Remove the node from graph
        self.graph.remove_node(self.start_node)

        # Reset start tracking
        self.start_node = None
        self.start_point = None
        self.start_original_regions = None
        self.start_constraints = []

    def clear_goal(self):
        """Remove goal node and all associated edges and variables."""
        if self.goal_node is None:
            return

        # Get all edges involving goal
        goal_edges = list(self.graph.out_edges(self.goal_node)) + \
                    list(self.graph.in_edges(self.goal_node))

        # Remove variables for these edges
        for edge in goal_edges:
            self._delete_edge_variables(edge)

        # Remove the node from graph
        self.graph.remove_node(self.goal_node)

        # Reset goal tracking
        self.goal_node = None
        self.goal_point = None
        self.goal_original_regions = None
        self.goal_constraints = []

    def solve(self, validate: bool = True, verbose: bool = False,
             rounding_strategy: Optional[str] = None, max_trials: int = 100,
             max_paths: int = 10, solver=None):
        """Solve the GCS planning problem.

        Args:
            validate: If True, check for path existence before solving
            verbose: If True, print solver statistics
            rounding_strategy: Path extraction strategy (None = auto-select based on relax_binary)
                              Options: 'greedy_forward', 'greedy_backward', 'random_forward',
                                       'random_backward', 'mip'
            max_trials: Maximum rounding trials for random strategies (relaxed mode only)
            max_paths: Maximum unique paths to extract and optimize (relaxed mode only)
            solver: CVXPY solver to use (None = use default)

        Returns:
            Solution (format depends on subclass), or None if infeasible
        """
        if self.start_node is None:
            raise ValueError("Must call add_start() before solving")
        if self.goal_node is None:
            raise ValueError("Must call add_goal() before solving")

        # Validate connectivity if requested
        if validate:
            try:
                nx.shortest_path(self.graph, self.start_node, self.goal_node)
            except nx.NetworkXNoPath:
                if verbose:
                    print('No path exists from start to goal in roadmap graph')
                return None

        # Build complete constraint list
        flow_conservation = self._build_flow_conservation_constraints()
        constraints = self.base_constraints + self.start_constraints + self.goal_constraints + flow_conservation

        # Build objective (returns tuple of objective and objective-related constraints)
        objective, objective_constraints = self._build_objective()
        constraints += objective_constraints

        # Solve
        problem = cp.Problem(cp.Minimize(objective), constraints)

        if solver is None:
            solver = DEFAULT_SOLVER

        problem.solve(solver=solver, verbose=verbose)

        if verbose:
            print(f'GCS solve time: {problem.solver_stats.solve_time:.4f}s')
            print(f'Relaxation cost: {problem.value}')

        if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            if verbose:
                print(f'Problem is {problem.status}')
            return None

        # Auto-select rounding strategy if not specified
        if rounding_strategy is None:
            rounding_strategy = 'mip' if not self.relax_binary else 'random_forward'

        # Extract solution using rounding module
        return self._extract_solution(
            verbose=verbose,
            rounding_strategy=rounding_strategy,
            max_trials=max_trials,
            max_paths=max_paths,
            solver=solver
        )

    def _extract_paths_from_flows(
        self,
        rounding_strategy: str,
        max_trials: int,
        max_paths: int,
        verbose: bool = False
    ) -> list:
        """Extract candidate paths from phi flows using rounding module.

        Args:
            rounding_strategy: Rounding strategy name
            max_trials: Maximum trials for random strategies
            max_paths: Maximum paths to extract
            verbose: If True, print extraction details

        Returns:
            List of paths (each path is a list of edges)
        """
        paths = rounding.extract_paths(
            graph=self.graph,
            phi_dict=self.phi,
            source=self.start_node,
            target=self.goal_node,
            strategy=rounding_strategy,
            max_trials=max_trials,
            max_paths=max_paths
        )

        if verbose and len(paths) > 0:
            print(f'Extracted {len(paths)} candidate path(s) using {rounding_strategy} strategy')

        return paths
