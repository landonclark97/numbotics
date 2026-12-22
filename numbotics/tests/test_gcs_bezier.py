from types import SimpleNamespace

import cvxpy as cp
import networkx as nx
import numpy as np

from numbotics.math.geometry import Polytope
from numbotics.planning.gcs import BezierPlannerParams, GCSBezierPlanner


BOX_CENTERS = {
    'A': (0.0, 0.0),
    'B': (1.0, 0.7),
    'C': (1.0, -0.7),
    'D': (2.0, 0.7),
    'E': (2.0, -0.7),
    'F': (3.0, 0.0),
}

BOX_EDGES = [
    ('A', 'B'),
    ('A', 'C'),
    ('B', 'C'),
    ('C', 'D'),
    ('B', 'D'),
    ('B', 'E'),
    ('E', 'D'),
    ('C', 'E'),
    ('E', 'F'),
    ('D', 'F'),
]


def _box_vertices(center, half_width=0.25):
    center = np.asarray(center, dtype=float)
    offsets = np.array([
        [-half_width, -half_width],
        [half_width, -half_width],
        [half_width, half_width],
        [-half_width, half_width],
    ])
    return center + offsets


def build_disconnected_box_roadmap():
    labels = list(BOX_CENTERS)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    vertices = []
    regions = []
    for label in labels:
        box_vertices = _box_vertices(BOX_CENTERS[label])
        vertices.append(box_vertices)
        regions.append(Polytope.from_vertices(box_vertices))

    line_graph = nx.DiGraph()
    for idx, region in enumerate(regions):
        line_graph.add_node((idx, idx), region=region)

    for start_label, goal_label in BOX_EDGES:
        start_idx = label_to_idx[start_label]
        goal_idx = label_to_idx[goal_label]
        bridge_region = Polytope.from_vertices(np.vstack([vertices[start_idx], vertices[goal_idx]]))
        start_node = (start_idx, start_idx)
        goal_node = (goal_idx, goal_idx)
        line_graph.add_edge(start_node, goal_node, region=bridge_region)
        line_graph.add_edge(goal_node, start_node, region=bridge_region)

    roadmap = SimpleNamespace(
        regions=regions,
        dimension=2,
        line_graph=line_graph,
        labels=labels,
        vertices=vertices,
        label_to_idx=label_to_idx,
    )
    return roadmap


def _point_in_any_box(point, roadmap, atol=1e-5):
    point = np.asarray(point)
    return any(np.all(region.A @ point <= region.b + atol) for region in roadmap.regions)


def test_bezier_plans_through_disconnected_box_graph():
    roadmap = build_disconnected_box_roadmap()
    params = BezierPlannerParams(
        degree=3,
        h_min=0.01,
        T_max=20.0,
        v_min=-4.0,
        v_max=4.0,
        start_velocity=np.zeros(2),
        goal_velocity=np.zeros(2),
        cost_weights=(0.0, 0.0, 1.0),
        continuity="C1",
        deriv_order=2,
        r_deriv_weight=1e-2,
    )

    planner = GCSBezierPlanner(roadmap, params, relax_binary=True)
    planner.add_start(np.array(BOX_CENTERS['A']))
    planner.add_goal(np.array(BOX_CENTERS['F']))

    trajectory = planner.solve(
        rounding_strategy='random_forward',
        max_trials=500,
        max_paths=20,
        solver=cp.CLARABEL,
    )

    assert trajectory is not None
    np.testing.assert_allclose(trajectory(0.0), np.array(BOX_CENTERS['A']), atol=1e-5)
    np.testing.assert_allclose(
        trajectory(trajectory.total_duration),
        np.array(BOX_CENTERS['F']),
        atol=1e-5,
    )
    np.testing.assert_allclose(trajectory.velocity(0.0), np.zeros(2), atol=1e-5)
    np.testing.assert_allclose(trajectory.velocity(trajectory.total_duration), np.zeros(2), atol=1e-5)
    assert trajectory.total_duration > 0.0

    for segment in trajectory.segments:
        assert _point_in_any_box(segment.control_points[0], roadmap)
        assert _point_in_any_box(segment.control_points[-1], roadmap)

    for left, right in zip(trajectory.segments[:-1], trajectory.segments[1:]):
        left_points = left.control_points
        right_points = right.control_points
        np.testing.assert_allclose(left_points[-1], right_points[0], atol=1e-5)
        np.testing.assert_allclose(
            left_points[-1] - left_points[-2],
            right_points[1] - right_points[0],
            atol=1e-5,
        )
