"""Path extraction (rounding) strategies for GCS planners.

This module implements various strategies for extracting paths from the relaxed
GCS optimization solution. The relaxation solves for fractional edge flows (phi),
and rounding extracts discrete paths from these flows.

Based on the implementation in Marcucci et al. (Science Robotics 2023).
"""

from typing import Optional, Callable
import numpy as np
import networkx as nx


def extract_edge_flows(graph: nx.DiGraph, phi_dict: dict, flow_tol: float = 1e-6) -> dict:
    """Extract edge flows from phi variables.

    Args:
        graph: Planning graph with edges
        phi_dict: Dictionary mapping edges to phi variables
        flow_tol: Minimum flow threshold

    Returns:
        Dictionary mapping edges to flow values
    """
    flows = {}
    for edge in graph.edges():
        if edge in phi_dict and phi_dict[edge].value is not None:
            flow_val = phi_dict[edge].value
            if flow_val > flow_tol:
                flows[edge] = float(flow_val)
    return flows


def outgoing_edges_dict(graph: nx.DiGraph) -> dict:
    """Build dictionary of outgoing edges for each node.

    Args:
        graph: Planning graph

    Returns:
        Dictionary mapping nodes to lists of outgoing edges
    """
    outgoing = {node: [] for node in graph.nodes()}
    for edge in graph.edges():
        outgoing[edge[0]].append(edge)
    return outgoing


def incoming_edges_dict(graph: nx.DiGraph) -> dict:
    """Build dictionary of incoming edges for each node.

    Args:
        graph: Planning graph

    Returns:
        Dictionary mapping nodes to lists of incoming edges
    """
    incoming = {node: [] for node in graph.nodes()}
    for edge in graph.edges():
        incoming[edge[1]].append(edge)
    return incoming


def depth_first_search(
    source,
    target,
    get_candidate_edges_fn: Callable,
    edge_selector_fn: Callable
) -> list:
    """Depth-first search for path from source to target.

    Args:
        source: Source node
        target: Target node
        get_candidate_edges_fn: Function(current_node, visited_nodes) -> list of candidate edges
        edge_selector_fn: Function(candidate_edges) -> (selected_edge, next_node)

    Returns:
        List of edges forming path from source to target
    """
    visited_vertices = set(source)
    path_vertices = [source]
    path_edges = []

    while path_vertices[-1] != target:
        candidate_edges = get_candidate_edges_fn(path_vertices[-1], visited_vertices)

        if len(candidate_edges) == 0:
            # Dead end - fail this trial (no backtracking in random search)
            return []
        else:
            next_edge, next_vertex = edge_selector_fn(candidate_edges)
            visited_vertices.add(next_vertex)
            path_vertices.append(next_vertex)
            path_edges.append(next_edge)

    return path_edges


def greedy_edge_selector(candidate_edges: list, flows: dict) -> tuple:
    """Select edge with highest flow value.

    Args:
        candidate_edges: List of candidate edges
        flows: Dictionary mapping edges to flow values

    Returns:
        Tuple (selected_edge, next_vertex)
    """
    candidate_flows = [flows.get(e, 0.0) for e in candidate_edges]
    best_idx = np.argmax(candidate_flows)
    best_edge = candidate_edges[best_idx]
    return best_edge, best_edge[1]


def random_edge_selector(candidate_edges: list, flows: dict) -> tuple:
    """Select edge randomly with probability proportional to flow.

    Args:
        candidate_edges: List of candidate edges
        flows: Dictionary mapping edges to flow values

    Returns:
        Tuple (selected_edge, next_vertex)
    """
    candidate_flows = np.array([flows.get(e, 0.0) for e in candidate_edges])
    probabilities = candidate_flows / candidate_flows.sum()
    selected_idx = np.random.choice(len(candidate_edges), p=probabilities)
    selected_edge = candidate_edges[selected_idx]
    return selected_edge, selected_edge[1]


def run_trials(
    source,
    target,
    get_candidate_edges_fn: Callable,
    edge_selector_fn: Callable,
    max_paths: int = 10,
    max_trials: int = 1000
) -> list:
    """Run multiple trials to find unique paths.

    Args:
        source: Source node
        target: Target node
        get_candidate_edges_fn: Function to get candidate edges
        edge_selector_fn: Function to select edge
        max_paths: Maximum number of unique paths to find
        max_trials: Maximum number of trials to run

    Returns:
        List of unique paths (each path is a list of edges)
    """
    paths = []
    trials = 0

    while len(paths) < max_paths and trials < max_trials:
        trials += 1
        path = depth_first_search(source, target, get_candidate_edges_fn, edge_selector_fn)

        if len(path) > 0 and path not in paths:
            paths.append(path)

    return paths


def greedy_forward_path_search(
    graph: nx.DiGraph,
    phi_dict: dict,
    source,
    target,
    flow_tol: float = 1e-6
) -> list:
    """Greedy forward path extraction (selects highest flow edges).

    Args:
        graph: Planning graph
        phi_dict: Dictionary mapping edges to phi variables
        source: Source node
        target: Target node
        flow_tol: Minimum flow threshold

    Returns:
        List containing single path (list of edges)
    """
    outgoing = outgoing_edges_dict(graph)
    flows = extract_edge_flows(graph, phi_dict, flow_tol)

    def get_candidate_edges_fn(current_vertex, visited_vertices):
        keep_edge = lambda e: e[1] not in visited_vertices and e in flows
        return [e for e in outgoing[current_vertex] if keep_edge(e)]

    def edge_selector_fn(candidate_edges):
        return greedy_edge_selector(candidate_edges, flows)

    path = depth_first_search(source, target, get_candidate_edges_fn, edge_selector_fn)
    return [path] if len(path) > 0 else []


def random_forward_path_search(
    graph: nx.DiGraph,
    phi_dict: dict,
    source,
    target,
    max_paths: int = 10,
    max_trials: int = 100,
    seed: Optional[int] = None,
    flow_tol: float = 1e-6
) -> list:
    """Random forward path extraction (samples proportional to flow).

    Args:
        graph: Planning graph
        phi_dict: Dictionary mapping edges to phi variables
        source: Source node
        target: Target node
        max_paths: Maximum number of unique paths to find
        max_trials: Maximum number of trials to run
        seed: Random seed (None = no seed)
        flow_tol: Minimum flow threshold

    Returns:
        List of unique paths (each path is a list of edges)
    """
    if seed is not None:
        np.random.seed(seed)

    outgoing = outgoing_edges_dict(graph)
    flows = extract_edge_flows(graph, phi_dict, flow_tol)

    def get_candidate_edges_fn(current_vertex, visited_vertices):
        keep_edge = lambda e: e[1] not in visited_vertices and e in flows
        return [e for e in outgoing[current_vertex] if keep_edge(e)]

    def edge_selector_fn(candidate_edges):
        return random_edge_selector(candidate_edges, flows)

    return run_trials(source, target, get_candidate_edges_fn, edge_selector_fn, max_paths, max_trials)


def greedy_backward_path_search(
    graph: nx.DiGraph,
    phi_dict: dict,
    source,
    target,
    flow_tol: float = 1e-6
) -> list:
    """Greedy backward path extraction (searches from target to source).

    Args:
        graph: Planning graph
        phi_dict: Dictionary mapping edges to phi variables
        source: Source node
        target: Target node
        flow_tol: Minimum flow threshold

    Returns:
        List containing single path (list of edges)
    """
    incoming = incoming_edges_dict(graph)
    flows = extract_edge_flows(graph, phi_dict, flow_tol)

    def get_candidate_edges_fn(current_vertex, visited_vertices):
        keep_edge = lambda e: e[0] not in visited_vertices and e in flows
        return [e for e in incoming[current_vertex] if keep_edge(e)]

    def edge_selector_fn(candidate_edges):
        # Select edge with highest flow, return edge and source vertex
        best_edge, _ = greedy_edge_selector(candidate_edges, flows)
        return best_edge, best_edge[0]

    path = depth_first_search(target, source, get_candidate_edges_fn, edge_selector_fn)
    return [path[::-1]] if len(path) > 0 else []  # Reverse to get source->target


def random_backward_path_search(
    graph: nx.DiGraph,
    phi_dict: dict,
    source,
    target,
    max_paths: int = 10,
    max_trials: int = 100,
    seed: Optional[int] = None,
    flow_tol: float = 1e-6
) -> list:
    """Random backward path extraction (searches from target to source).

    Args:
        graph: Planning graph
        phi_dict: Dictionary mapping edges to phi variables
        source: Source node
        target: Target node
        max_paths: Maximum number of unique paths to find
        max_trials: Maximum number of trials to run
        seed: Random seed (None = no seed)
        flow_tol: Minimum flow threshold

    Returns:
        List of unique paths (each path is a list of edges)
    """
    if seed is not None:
        np.random.seed(seed)

    incoming = incoming_edges_dict(graph)
    flows = extract_edge_flows(graph, phi_dict, flow_tol)

    def get_candidate_edges_fn(current_vertex, visited_vertices):
        keep_edge = lambda e: e[0] not in visited_vertices and e in flows
        return [e for e in incoming[current_vertex] if keep_edge(e)]

    def edge_selector_fn(candidate_edges):
        # Select edge randomly, return edge and source vertex
        selected_edge, _ = random_edge_selector(candidate_edges, flows)
        return selected_edge, selected_edge[0]

    paths = run_trials(target, source, get_candidate_edges_fn, edge_selector_fn, max_paths, max_trials)
    return [path[::-1] for path in paths]  # Reverse to get source->target


def mip_path_extraction(
    graph: nx.DiGraph,
    phi_dict: dict,
    source,
    target,
    **kwargs
) -> list:
    """Extract path from MIP solution (binary phi values).

    This is equivalent to greedy forward search when phi values are binary.

    Args:
        graph: Planning graph
        phi_dict: Dictionary mapping edges to phi variables
        source: Source node
        target: Target node
        **kwargs: Additional arguments (flow_tol, etc.)

    Returns:
        List containing single path (list of edges)
    """
    return greedy_forward_path_search(graph, phi_dict, source, target, **kwargs)


# Dictionary mapping strategy names to functions
ROUNDING_STRATEGIES = {
    'greedy_forward': greedy_forward_path_search,
    'greedy_backward': greedy_backward_path_search,
    'random_forward': random_forward_path_search,
    'random_backward': random_backward_path_search,
    'mip': mip_path_extraction,
}


def extract_paths(
    graph: nx.DiGraph,
    phi_dict: dict,
    source,
    target,
    strategy: str = 'greedy_forward',
    **kwargs
) -> list:
    """Extract paths from relaxed GCS solution.

    Args:
        graph: Planning graph
        phi_dict: Dictionary mapping edges to phi variables
        source: Source node
        target: Target node
        strategy: Rounding strategy name ('greedy_forward', 'random_forward', etc.)
        **kwargs: Additional arguments passed to rounding strategy

    Returns:
        List of paths (each path is a list of edges)

    Raises:
        ValueError: If strategy name is invalid
    """
    if strategy not in ROUNDING_STRATEGIES:
        raise ValueError(f"Unknown rounding strategy: {strategy}. "
                        f"Available strategies: {list(ROUNDING_STRATEGIES.keys())}")

    return ROUNDING_STRATEGIES[strategy](graph, phi_dict, source, target, **kwargs)
