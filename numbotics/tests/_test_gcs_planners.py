"""Test GCS motion planners with a 3R planar manipulator.

This is not a unit test - it's an interactive visualization test.
Run with --vis flag to visualize the robot and planned trajectories.
"""

import argparse
import time
import pickle
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import numbotics.physics as phys
from numbotics.math.geometry import Polytope
from numbotics.planning import IrisSolver, IrisParams
from numbotics.planning.gcs import (
    GCSRoadmap,
    GCSLinearPlanner,
    GCSBezierPlanner,
    BezierPlannerParams,
)
from numbotics.robots import Arm


def create_planar_3r_robot(world: phys.World) -> phys.GraphChain:
    """Create a 3R planar manipulator from URDF.

    Each link is 1m long with cylinder visual and collision geometry.
    The robot operates in the XY plane (Z is vertical).

    Args:
        world: Physics world to add the robot to

    Returns:
        GraphChain representing the 3R robot
    """
    # Load robot from URDF file
    urdf_path = './numbotics/tests/models/planar_3r.urdf'
    chain = phys.GraphChain.from_urdf(urdf_path)

    return chain


def create_obstacles(world: phys.World) -> list:
    """Create square obstacles in the robot's workspace.

    Args:
        world: Physics world to add obstacles to

    Returns:
        List of obstacle objects
    """
    obstacles = []

    # Obstacle 1: Square at roughly 2m from origin
    obs1 = phys.Cube(half_extent=0.2, mass=1.0, static=True)
    obs1.position = np.array([1.5, 1.5, 0.0])
    obstacles.append(obs1)

    # Obstacle 2: Square at different position
    obs2 = phys.Cube(half_extent=0.2, mass=1.0, static=True)
    obs2.position = np.array([-1.5, 1.5, 0.0])
    obstacles.append(obs2)

    return obstacles


def compute_safe_sets(arm: Arm, num_sets: int = 5, cache_file: str = None, force_recompute: bool = False) -> list[Polytope]:
    """Compute safe sets (collision-free regions) using IRIS.

    Args:
        arm: Robot arm to compute safe sets for
        num_sets: Number of safe sets to compute
        cache_file: Path to cache file for saving/loading safe sets
        force_recompute: If True, ignore cached data and recompute

    Returns:
        List of Polytope safe sets
    """
    # Try to load from cache if available
    if cache_file is not None and not force_recompute:
        cache_path = pathlib.Path(cache_file)
        if cache_path.exists():
            print(f"\nLoading safe sets from cache: {cache_file}")
            try:
                with open(cache_path, 'rb') as f:
                    safe_sets = pickle.load(f)
                print(f"   Loaded {len(safe_sets)} safe sets from cache")
                for i, P in enumerate(safe_sets):
                    print(f"   Safe set {i+1}: Volume = {P.volume():.4f}")
                return safe_sets
            except Exception as e:
                print(f"   Warning: Failed to load cache ({e}), recomputing...")

    print(f"\nComputing {num_sets} safe sets using IRIS...")

    # Get joint limits
    joint_limits = arm._chain.joint_limits
    P_base = Polytope.from_aabb(joint_limits)

    safe_sets = []

    # Create IRIS solver
    iris = IrisSolver(
        subject=arm,
        params=IrisParams(
            tau=0.93,
            hyperplane_method='zoh',
            admissible_collisions=1e-3,
        ),
    )

    # Compute safe sets at random seeds
    for i in range(num_sets):
        # Sample a collision-free seed point
        max_attempts = 1000
        seed = None
        for attempt in range(max_attempts):
            test_seed = np.random.uniform(joint_limits[:, 0], joint_limits[:, 1])

            # Check if seed is collision-free
            arm._chain.configuration = test_seed
            collisions = arm.collisions(test_seed)

            # Consider it collision-free if either no collisions or all distances are positive
            if not collisions:
                seed = test_seed
                break

            # Check if all collision distances are positive (not in collision)
            min_dist = min(p.distance for p in collisions)
            if min_dist > 1e-3:  # Small tolerance for numerical issues
                seed = test_seed
                break

        if seed is None:
            print(f"  Warning: Could not find collision-free seed for set {i+1} after {max_attempts} attempts")
            continue

        print(f"  Computing safe set {i+1}/{num_sets} at seed {seed}...")
        try:
            P = iris.solve(seed=seed, P_base=P_base)
            if P is not None:
                safe_sets.append(P)
                print(f"    ✓ Volume: {P.volume():.4f}")
            else:
                print(f"    ✗ Failed to compute safe set {i+1}")
        except ValueError as e:
            print(f"    ✗ Error computing safe set {i+1}: {e}")

    print(f"\nSuccessfully computed {len(safe_sets)} safe sets")

    # Save to cache if specified
    if cache_file is not None and safe_sets:
        cache_path = pathlib.Path(cache_file)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(safe_sets, f)
            print(f"   Saved safe sets to cache: {cache_file}")
        except Exception as e:
            print(f"   Warning: Failed to save cache ({e})")

    return safe_sets


def visualize_trajectory(waypoints, title="Trajectory"):
    """Visualize a trajectory in configuration space.

    Args:
        waypoints: Nx3 array of waypoints in joint space
        title: Title for the plot
    """
    fig = plt.figure(figsize=(12, 4))

    # Plot each joint angle over waypoints
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.plot(waypoints[:, i], 'o-', linewidth=2, markersize=8)
        plt.xlabel('Waypoint Index')
        plt.ylabel(f'Joint {i+1} (rad)')
        plt.grid(True, alpha=0.3)
        plt.title(f'{title} - Joint {i+1}')

    plt.tight_layout()
    plt.show()


def animate_trajectory(chain: phys.GraphChain, world: phys.World,
                       waypoints, title="Trajectory", pause_time=0.5,
                       interpolate=True, num_interp_points=50):
    """Animate a trajectory in the physics simulation.

    Args:
        chain: Robot chain to animate
        world: Physics world
        waypoints: Nx3 array of waypoints in joint space
        title: Title to print
        pause_time: Time to pause at each waypoint (seconds)
        interpolate: If True, linearly interpolate between waypoints for smooth visualization
        num_interp_points: Number of interpolation points between each waypoint pair
    """
    print(f"\n{title}")
    print("=" * 60)

    while True:
        if interpolate and len(waypoints) > 1:
            print(f"Interpolating trajectory with {num_interp_points} points per segment...")

            # Generate interpolated trajectory
            interp_configs = []
            for i in range(len(waypoints) - 1):
                start = waypoints[i]
                end = waypoints[i + 1]

                # Linear interpolation (include endpoint only on last segment)
                for t in np.linspace(0, 1, num_interp_points, endpoint=(i == len(waypoints) - 2)):
                    config = (1 - t) * start + t * end
                    interp_configs.append(config)

            # Animate interpolated trajectory
            for i, config in enumerate(interp_configs):
                chain.configuration = config
                world.step()
                time.sleep(pause_time / num_interp_points)  # Adjust sleep time for smooth animation

            print(f"Animated {len(interp_configs)} interpolated configurations")
        else:
            # Original behavior - just show waypoints
            for i, waypoint in enumerate(waypoints):
                print(f"Waypoint {i+1}/{len(waypoints)}: {waypoint}")
                chain.configuration = waypoint
                world.step()
                time.sleep(pause_time)

        print()
        print("Press ENTER to continue...")
        quit = input('end animation?[y/N]')
        if quit == 'y':
            break


def main():
    """Main test function."""
    parser = argparse.ArgumentParser(description='Test GCS planners with 3R planar robot')
    parser.add_argument('--vis', action='store_true', help='Enable visualization')
    parser.add_argument('--num-sets', type=int, default=5, help='Number of safe sets to compute')
    parser.add_argument('--cache-file', type=str, default='./numbotics/tests/.cache/safe_sets.pkl',
                        help='Cache file for safe sets')
    parser.add_argument('--force-recompute', action='store_true',
                        help='Force recomputation of safe sets (ignore cache)')
    args = parser.parse_args()

    print("=" * 60)
    print("GCS Motion Planning Test - 3R Planar Manipulator")
    print("=" * 60)

    # Create world
    print("\n1. Creating physics world...")
    world = phys.World(visualize=args.vis)
    world.gravity = np.array([0.0, 0.0, 0.0])

    # Create robot
    print("2. Creating 3R planar robot...")
    chain = create_planar_3r_robot(world)
    arm = Arm(chain)
    print(f"   Robot has {chain.dof} DOF")
    print(f"   Joint limits: {chain.joint_limits}")

    # Create obstacles
    print("3. Creating obstacles...")
    obstacles = create_obstacles(world)
    print(f"   Created {len(obstacles)} obstacles")
    for i, obs in enumerate(obstacles):
        print(f"     Obstacle {i+1}: {obs.name} at {obs.position}")

    # Configure collision pairs - disable adjacent link collisions
    print("4. Configuring collision pairs...")
    # Disable self-collisions between adjacent links
    arm.remove_collision_pair('base_link', 'link1')
    arm.remove_collision_pair('link1', 'link2')
    arm.remove_collision_pair('link2', 'link3')
    arm.remove_collision_pair('link3', 'end_effector')
    print("   Disabled adjacent link collisions")

    # Move to initial configuration
    initial_config = np.array([0.0, 0.0, 0.0])
    chain.configuration = initial_config
    world.step()

    # Test collision detection
    print("\n5. Testing collision detection...")

    # First, check end-effector positions to verify robot geometry
    print("   Robot end-effector positions:")
    test_configs = [
        (np.array([0.0, 0.0, 0.0]), "straight out"),
        (np.array([np.pi/2, 0.0, 0.0]), "rotated 90°"),
        (np.array([np.pi/4, np.pi/4, 0.0]), "folded"),
    ]
    for config, desc in test_configs:
        chain.configuration = config
        world.step()
        # Get the end effector position (tip of link3)
        ee_transform = chain.forward_kinematics()
        ee_pos = ee_transform[:3, 3]
        print(f"      {desc}: EE at {ee_pos}")

    # Now test collisions
    print("\n   Collision detection:")
    test_configs_collision = [
        (np.array([0.0, 0.0, 0.0]), "straight out"),
        (np.array([np.pi/2, 0.0, 0.0]), "rotated 90°"),
        (np.array([np.pi/4, np.pi/4, 0.0]), "folded"),
    ]
    for i, (config, desc) in enumerate(test_configs_collision):
        chain.configuration = config
        world.step()
        collisions = arm.collisions(config)
        if collisions:
            distances = [p.distance for p in collisions]
            min_dist = min(distances)
            max_dist = max(distances)
            # Get unique collision partners
            targets = set([p.target.name if hasattr(p.target, 'name') else str(p.target) for p in collisions])
            print(f"   Config {i+1} ({desc}): {len(collisions)} pairs, dist range [{min_dist:.4f}, {max_dist:.4f}]")
            print(f"      Colliding with: {targets}")
        else:
            print(f"   Config {i+1} ({desc}): No collisions detected")

    # Reset to initial
    chain.configuration = initial_config
    world.step()

    if args.vis:
        print("\n   Visualization ready. Press Enter to continue...")
        input()

    # Compute safe sets (with caching)
    safe_sets = compute_safe_sets(
        arm,
        num_sets=args.num_sets,
        cache_file=args.cache_file,
        force_recompute=args.force_recompute
    )

    if len(safe_sets) < 2:
        print("\nError: Need at least 2 safe sets to plan. Exiting.")
        return

    # Create GCS roadmap
    print("\n6. Creating GCS roadmap...")
    roadmap = GCSRoadmap(safe_sets, remove_redundant=True)
    print(f"   Region graph: {roadmap.region_graph.number_of_nodes()} nodes, "
          f"{roadmap.region_graph.number_of_edges()} edges")
    print(f"   Line graph: {roadmap.line_graph.number_of_nodes()} nodes, "
          f"{roadmap.line_graph.number_of_edges()} edges")

    # Diagnostics: Check connectivity
    print("\n   Roadmap diagnostics:")
    import networkx as nx

    # Check if region graph is connected (treating as undirected for connectivity check)
    undirected_region_graph = roadmap.region_graph.to_undirected()
    num_components = nx.number_connected_components(undirected_region_graph)
    print(f"   - Region graph has {num_components} connected component(s)")

    if num_components > 1:
        components = list(nx.connected_components(undirected_region_graph))
        print(f"   - Component sizes: {[len(c) for c in components]}")
        for i, comp in enumerate(components):
            print(f"     Component {i}: regions {sorted(comp)}")

    # Show region overlap information
    print(f"\n   Region overlaps:")
    for i, j in roadmap.region_graph.edges():
        if i < j:  # Only print once per undirected pair
            # The overlap polytope is stored as a node in the line graph
            if (i, j) in roadmap.line_graph.nodes:
                overlap_volume = roadmap.line_graph.nodes[(i, j)]['region'].volume()
            elif (j, i) in roadmap.line_graph.nodes:
                overlap_volume = roadmap.line_graph.nodes[(j, i)]['region'].volume()
            else:
                overlap_volume = 0.0
            print(f"     Region {i} ↔ Region {j}: overlap volume = {overlap_volume:.6f}")

    # Define start and goal configurations
    # Find safe sets that are furthest apart (measure by distance between centroids)
    print("\n7. Selecting start and goal configurations...")

    # Compute centroids for all safe sets
    centroids = [P.cheby_center() for P in safe_sets]

    # If multiple components, find the largest one and select from it
    if num_components > 1:
        largest_component = max(components, key=len)
        print(f"   Multiple components detected. Selecting from largest component with {len(largest_component)} regions")
        candidate_indices = list(largest_component)
    else:
        candidate_indices = list(range(len(safe_sets)))

    # Find pair with maximum distance within candidate indices
    max_dist = 0
    start_idx, goal_idx = candidate_indices[0], candidate_indices[-1]
    for i in candidate_indices:
        for j in candidate_indices:
            if i < j:
                dist = np.linalg.norm(centroids[i] - centroids[j])
                if dist > max_dist:
                    max_dist = dist
                    start_idx, goal_idx = i, j

    # Sample from the selected safe sets
    start_config = safe_sets[start_idx].sample(samples=1)[0]
    goal_config = safe_sets[goal_idx].sample(samples=1)[0]

    print(f"   Selected safe set {start_idx} for start and safe set {goal_idx} for goal")
    print(f"   Centroid distance: {max_dist:.4f}")
    print(f"   Start: {start_config}")
    print(f"   Goal:  {goal_config}")

    # Verify start and goal are in their respective sets
    print(f"\n   Verification:")
    start_in_set = safe_sets[start_idx].contains(start_config)
    goal_in_set = safe_sets[goal_idx].contains(goal_config)
    print(f"   - Start config in safe set {start_idx}: {start_in_set}")
    print(f"   - Goal config in safe set {goal_idx}: {goal_in_set}")

    # Check if path exists in region graph
    if num_components == 1:
        try:
            path = nx.shortest_path(undirected_region_graph, start_idx, goal_idx)
            print(f"   - Path exists in region graph: {start_idx} → {' → '.join(map(str, path[1:-1]))} → {goal_idx}")
            print(f"   - Path length: {len(path)} regions")
        except nx.NetworkXNoPath:
            print(f"   - WARNING: No path found between region {start_idx} and region {goal_idx}!")
    else:
        # Check if start and goal are in same component
        start_component = None
        goal_component = None
        for i, comp in enumerate(components):
            if start_idx in comp:
                start_component = i
            if goal_idx in comp:
                goal_component = i

        print(f"   - Start region {start_idx} in component {start_component}")
        print(f"   - Goal region {goal_idx} in component {goal_component}")

        if start_component != goal_component:
            print(f"   - WARNING: Start and goal are in different disconnected components!")
        else:
            try:
                path = nx.shortest_path(undirected_region_graph, start_idx, goal_idx)
                print(f"   - Path exists: {start_idx} → {' → '.join(map(str, path[1:-1]))} → {goal_idx}")
            except nx.NetworkXNoPath:
                print(f"   - WARNING: No path found (this shouldn't happen in same component)!")

    # Test Linear GCS Planner
    print("\n8. Testing Linear GCS Planner...")
    print("-" * 60)
    linear_planner = GCSLinearPlanner(roadmap, relax_binary=True)
    linear_planner.add_start(start_config)
    linear_planner.add_goal(goal_config)

    linear_waypoints = linear_planner.solve(verbose=True)

    if linear_waypoints is not None:
        print(f"\n   Linear planner SUCCESS!")
        print(f"   Path has {len(linear_waypoints)} waypoints")

        if args.vis:
            animate_trajectory(chain, world, linear_waypoints,
                             title="Linear GCS Trajectory", pause_time=0.5)

        # Visualize in configuration space
        visualize_trajectory(linear_waypoints, title="Linear GCS")
    else:
        print("\n   Linear planner FAILED")

    # Test Bezier GCS Planner
    print("\n9. Testing Bezier GCS Planner...")
    print("-" * 60)

    # Configure Bezier planner parameters
    bezier_params = BezierPlannerParams(
        degree=2,
        h_min=1e-3,
        T_min=0.0,
        T_max=10.0,
        cost_weights=(1.0, 0.0, 0.0),  # Minimize time
        # deriv_order=2,  # Smooth acceleration
        # r_deriv_weight=0.01,
        # h_deriv_weight=0.001
    )

    bezier_planner = GCSBezierPlanner(roadmap, bezier_params, relax_binary=True)
    bezier_planner.add_start(start_config)
    bezier_planner.add_goal(goal_config)

    bezier_trajectory = bezier_planner.solve(verbose=True)

    if bezier_trajectory is not None:
        print(f"\n   Bezier planner SUCCESS!")
        print(f"   Trajectory duration: {bezier_trajectory.total_duration:.4f}s")
        print(f"   Trajectory has {len(bezier_trajectory.segments)} segments")

        # Sample waypoints from trajectory for visualization
        num_samples = 20
        t_samples = np.linspace(0, bezier_trajectory.total_duration, num_samples)
        bezier_waypoints = np.array([bezier_trajectory.eval(t) for t in t_samples])

        if args.vis:
            animate_trajectory(chain, world, bezier_waypoints,
                             title="Bezier GCS Trajectory", pause_time=0.3)

        # Visualize in configuration space
        visualize_trajectory(bezier_waypoints, title="Bezier GCS")
    else:
        print("\n   Bezier planner FAILED")

    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)

    if args.vis:
        print("\nVisualization active. Press Enter to exit...")
        input()


if __name__ == "__main__":
    main()
