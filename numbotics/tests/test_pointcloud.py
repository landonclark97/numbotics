import numpy as np
import pytest

import numbotics.physics as phys
from numbotics.math.geometry import PointCloudData
from numbotics.utils import Image, Shape


def _fixed_two_link_chain(world: phys.World) -> phys.SerialChain:
    joint_offset = np.eye(4)
    joint_offset[:3, 3] = np.array([0.4, 0.0, 0.0])

    return phys.SerialChain(
        links=[
            phys.BasicLink(1.0, np.eye(4), Shape.SPHERE, radius=0.1),
            phys.BasicLink(1.0, np.eye(4), Shape.SPHERE, radius=0.1),
        ],
        joints=[
            phys.Joint(
                offset=joint_offset,
                axis=np.zeros(3),
                type=phys.Constraint.FIXED,
            )
        ],
        static_base=True,
        world_name=world.name,
    )


def _closest(proximities):
    return min(proximities, key=lambda proximity: proximity.distance)


def _assert_pointcloud_point(entity):
    assert isinstance(entity, phys.PointCloudPoint)
    assert entity.position.shape == (3,)


def test_pointcloud_from_image_uses_camera_frame_convention():
    depth = np.ones((3, 3))
    rgb = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
    segmentation = np.arange(9).reshape(3, 3)

    image = Image(
        rgb=rgb,
        depth=depth,
        segmentation=segmentation,
        camera_pose=np.eye(4),
        fov=90.0,
        near=0.01,
        far=10.0,
    )

    pointcloud = PointCloudData.from_image(image)

    assert pointcloud.points.shape == (9, 3)
    assert pointcloud.colors.shape == (9, 3)
    assert pointcloud.segmentation.shape == (9,)
    np.testing.assert_allclose(pointcloud.points[4], np.array([1.0, 0.0, 0.0]))
    np.testing.assert_array_equal(pointcloud.colors[4], rgb[1, 1])
    assert pointcloud.segmentation[4] == segmentation[1, 1]


def test_pointcloud_from_image_requires_depth():
    image = Image(
        rgb=np.zeros((2, 2, 3), dtype=np.uint8),
        depth=None,
        segmentation=None,
        camera_pose=np.eye(4),
        fov=60.0,
        near=0.01,
        far=10.0,
    )

    with pytest.raises(ValueError, match="depth"):
        PointCloudData.from_image(image)


def test_physics_pointcloud_creates_point_bodies_and_collides():
    world = phys.World()
    data = PointCloudData(points=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    pointcloud = phys.PointCloud(data, radius=0.1, world_name=world.name)
    sphere = phys.Sphere(1.0, 0.1, world_name=world.name)
    sphere.position = np.array([0.15, 0.0, 0.0])

    assert len(pointcloud._pyb_ids) == 2
    assert all(world._pyb_client.getNumJoints(pyb_id) == 0 for pyb_id in pointcloud._pyb_ids)
    np.testing.assert_allclose(
        [pointcloud._links_from_indices[i].position for i in range(2)],
        data.points,
        atol=1e-12,
    )
    distances = pointcloud.distance_to(sphere, max_distance=1.0)

    assert len(distances) > 0
    assert min(distance.distance for distance in distances) < 0.0
    _assert_pointcloud_point(_closest(distances).subject)

    reverse_distances = sphere.distance_to(pointcloud, max_distance=1.0)
    assert len(reverse_distances) > 0
    assert min(distance.distance for distance in reverse_distances) < 0.0
    assert reverse_distances[0].subject is sphere
    _assert_pointcloud_point(_closest(reverse_distances).target)

    point_target = _closest(reverse_distances).target
    point_distances = sphere.distance_to(point_target, max_distance=1.0)
    assert len(point_distances) > 0
    assert all(distance.target is point_target for distance in point_distances)

    world.step_collision_detection()
    pointcloud_contacts = pointcloud.contacts
    sphere_contacts = sphere.contacts

    assert len(pointcloud_contacts) > 0
    assert any(
        isinstance(contact.subject, phys.PointCloudPoint) and contact.target is sphere
        for contact in pointcloud_contacts
    )

    assert len(sphere_contacts) > 0
    assert any(
        contact.subject is sphere and isinstance(contact.target, phys.PointCloudPoint)
        for contact in sphere_contacts
    )


def test_pointcloud_distance_to_returns_specific_points_for_object_link_chain_and_cloud():
    world = phys.World(name="pointcloud_distance_matrix")
    cloud = phys.PointCloud(
        PointCloudData(points=np.array([[0.15, 0.0, 0.0], [0.55, 0.0, 0.0]])),
        radius=0.1,
        world_name=world.name,
    )
    other_cloud = phys.PointCloud(
        PointCloudData(points=np.array([[0.3, 0.0, 0.0]])),
        radius=0.1,
        world_name=world.name,
    )
    sphere = phys.Sphere(1.0, 0.1, world_name=world.name)
    chain = _fixed_two_link_chain(world)
    link = chain._links[1]

    sphere.position = np.array([0.0, 0.0, 0.0])

    proximity = _closest(cloud.distance_to(sphere, max_distance=1.0))
    _assert_pointcloud_point(proximity.subject)
    assert proximity.target is sphere

    proximity = _closest(sphere.distance_to(cloud, max_distance=1.0))
    assert proximity.subject is sphere
    _assert_pointcloud_point(proximity.target)

    proximity = _closest(cloud.distance_to(link, max_distance=1.0))
    _assert_pointcloud_point(proximity.subject)
    assert proximity.target is link

    proximity = _closest(link.distance_to(cloud, max_distance=1.0))
    assert proximity.subject is link
    _assert_pointcloud_point(proximity.target)

    proximity = _closest(cloud.distance_to(chain, max_distance=1.0))
    _assert_pointcloud_point(proximity.subject)
    assert isinstance(proximity.target, phys.Link)

    proximity = _closest(chain.distance_to(cloud, max_distance=1.0))
    assert isinstance(proximity.subject, phys.Link)
    _assert_pointcloud_point(proximity.target)

    proximity = _closest(cloud.distance_to(other_cloud, max_distance=1.0))
    _assert_pointcloud_point(proximity.subject)
    _assert_pointcloud_point(proximity.target)

    point_target = proximity.target
    for caller in (sphere, link, chain, cloud):
        point_proximity = _closest(caller.distance_to(point_target, max_distance=1.0))
        assert point_proximity.target is point_target


def test_pointcloud_contacts_return_specific_points_for_link_chain_and_cloud():
    world = phys.World(name="pointcloud_contact_matrix")
    cloud = phys.PointCloud(
        PointCloudData(points=np.array([[0.15, 0.0, 0.0], [0.55, 0.0, 0.0]])),
        radius=0.1,
        world_name=world.name,
    )
    other_cloud = phys.PointCloud(
        PointCloudData(points=np.array([[0.3, 0.0, 0.0]])),
        radius=0.1,
        world_name=world.name,
    )
    sphere = phys.Sphere(1.0, 0.1, world_name=world.name)
    chain = _fixed_two_link_chain(world)
    link = chain._links[1]

    sphere.position = np.array([0.0, 0.0, 0.0])
    world.step_collision_detection()

    assert any(
        contact.subject is sphere and isinstance(contact.target, phys.PointCloudPoint)
        for contact in sphere.contacts
    )
    assert any(
        isinstance(contact.subject, phys.PointCloudPoint) and contact.target is sphere
        for contact in cloud.contacts
    )
    assert any(
        contact.subject is link and isinstance(contact.target, phys.PointCloudPoint)
        for contact in link.contacts
    )
    assert any(
        isinstance(contact.subject, phys.Link) and isinstance(contact.target, phys.PointCloudPoint)
        for contact in chain.contacts
    )
    assert any(
        isinstance(contact.subject, phys.PointCloudPoint)
        and isinstance(contact.target, phys.PointCloudPoint)
        for contact in other_cloud.contacts
    )
