import argparse
import os

import numpy as np

import numbotics.physics as phys
import numbotics.robots as robots
from numbotics.math import trans_mat
from numbotics.math.geometry import PointCloudData


def look_at_pose(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])):
    x_axis = target - eye
    x_axis = x_axis / np.linalg.norm(x_axis)

    y_axis = np.cross(up, x_axis)
    if np.linalg.norm(y_axis) < 1e-9:
        raise ValueError("Camera up vector cannot be parallel to the view direction")
    y_axis = y_axis / np.linalg.norm(y_axis)

    z_axis = np.cross(x_axis, y_axis)

    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    pose[:3, 3] = eye
    return pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--height", type=int, default=36)
    parser.add_argument("--point-radius", type=float, default=0.012)
    args = parser.parse_args()

    world = phys.World(visualize=True, grid=True)
    world.gravity = np.zeros(3)

    plane = phys.Plane(
        0.0,
        np.array([0.0, 0.0, 1.0]),
        static=True,
        name="ground",
        world_name=world.name,
    )
    block = phys.Cube(
        0.0,
        0.25,
        static=True,
        name="translucent_block",
        color=np.array([0.05, 0.35, 1.0, 0.1]),
        world_name=world.name,
    )
    block.position = np.array([0.8, 0.0, 0.25])

    world.update_visualizer()

    camera_pose = look_at_pose(
        eye=np.array([-1.2, -0.7, 0.8]),
        target=block.position,
    )
    image = world.image(
        args.width,
        args.height,
        camera_pose,
        near=0.01,
        far=4.0,
        fov=55.0,
        rgb=True,
        depth=True,
        segmentation=True,
    )
    pointcloud_data = PointCloudData.from_image(image)
    pointcloud = phys.PointCloud(
        pointcloud_data,
        radius=args.point_radius,
        name="camera_pointcloud",
        world_name=world.name,
    )

    urdf_path = os.path.join(os.path.dirname(__file__), "models", "2r_pendulum.urdf")
    chain = phys.GraphChain.from_urdf(urdf_path)
    chain.base_pose = trans_mat(pos=np.array([0.0, 0.0, 0.1]))
    chain.configuration = np.array([np.pi, 0.0])
    arm = robots.Arm(chain)

    closest = arm.closest_to(chain.configuration, pointcloud)

    world.update_visualizer()

    segment_count = 0
    if pointcloud_data.segmentation is not None:
        segment_count = len(np.unique(pointcloud_data.segmentation))

    print(f"MeshCat: {world.visualizer_url}")
    print(f"Captured image: {args.width} x {args.height}")
    print(f"Point cloud: {pointcloud.points.shape[0]} points, {segment_count} segments")
    print(f"Arm configuration: {chain.configuration}")
    print(f"Closest arm-to-pointcloud distance: {closest.distance:.6f}")
    print(f"  arm link: {closest.subject.name}")
    print(f"  point: {closest.target.name}")
    print("Press Enter to close...")
    try:
        input()
    except EOFError:
        pass

    del pointcloud
    del arm
    del chain
    del block
    del plane


if __name__ == "__main__":
    main()
