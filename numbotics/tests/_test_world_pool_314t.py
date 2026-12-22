import gc
import importlib.util
import os
import sys
import threading
import time
import weakref
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]


def _load_resource_thread_pool():
    module_path = ROOT / "numbotics" / "utils" / "threading.py"
    spec = importlib.util.spec_from_file_location("numbotics_utils_threading", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ResourceThreadPool


def _gil_status():
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: None)()
    print(f"python: {sys.version}")
    print(f"executable: {sys.executable}")
    print(f"gil_enabled: {gil_enabled}")


def _record_resource(resource, value):
    time.sleep(0.0005)
    resource["thread_ids"].add(threading.get_ident())
    resource["values"].append(value)
    return resource["name"]


def test_resource_thread_pool():
    ResourceThreadPool = _load_resource_thread_pool()
    poolsize = min(8, os.cpu_count() or 1)
    count = 4000
    resources = [
        {"name": f"resource_{i}", "thread_ids": set(), "values": []}
        for i in range(poolsize)
    ]

    with ResourceThreadPool(poolsize=poolsize, per_thread_resources=resources) as pool:
        names = pool.map(_record_resource, range(count))

    assert len(names) == count
    assert set(names) <= {resource["name"] for resource in resources}
    assert sorted(value for resource in resources for value in resource["values"]) == list(range(count))

    for resource in resources:
        if resource["values"]:
            assert len(resource["thread_ids"]) == 1

    resources_a = [{"name": "a", "thread_ids": set(), "values": []}]
    resources_b = [{"name": "b", "thread_ids": set(), "values": []}]
    with ResourceThreadPool(poolsize=1, per_thread_resources=resources_a) as pool:
        assert pool.map(_record_resource, [1]) == ["a"]
    with ResourceThreadPool(poolsize=1, per_thread_resources=resources_b) as pool:
        assert pool.map(_record_resource, [2]) == ["b"]
    assert resources_a[0]["values"] == [1]
    assert resources_b[0]["values"] == [2]

    print("ResourceThreadPool checks passed")


class CounterCallback:
    def __init__(self, body):
        self._body = weakref.proxy(body)
        self._local_offset = None
        self.calls = 0

    def __call__(self):
        self.calls += 1


def _unique_name(prefix):
    return f"{prefix}_{uuid4().hex}"


def _translation(np, x, y, z):
    T = np.eye(4)
    T[:3, 3] = np.array([x, y, z])
    return T


def test_world_pool():
    import numpy as np

    import numbotics.physics as phys
    from numbotics.math.geometry import PointCloudData
    from numbotics.physics.world import WORLD_INSTANCES, get_world
    from numbotics.utils import Shape

    source = phys.World(name=_unique_name("pool_src"))
    source.gravity = np.array([0.0, 0.0, -9.81])
    source.dt = 0.002

    cube = phys.Cube(1.0, 0.2, world_name=source.name, name="cube")
    cube.position = np.array([0.0, 0.0, 0.25])
    cube.velocity = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])

    sphere = phys.Sphere(0.5, 0.1, world_name=source.name, name="sphere")
    sphere.position = np.array([0.55, 0.0, 0.25])

    source.add_constraint(
        cube,
        sphere,
        phys.Joint(
            offset=np.eye(4),
            axis=np.zeros(3),
            type=phys.Constraint.FIXED,
            parent_pose=_translation(np, 0.275, 0.0, 0.0),
            child_pose=_translation(np, -0.275, 0.0, 0.0),
        ),
    )

    callback = CounterCallback(cube)
    callback._local_offset = np.eye(4)
    source.add_callback(callback)

    pointcloud = phys.PointCloud(
        PointCloudData(
            points=np.array([
                [0.0, 0.4, 0.2],
                [0.1, 0.4, 0.2],
                [0.2, 0.4, 0.2],
            ])
        ),
        radius=0.025,
        world_name=source.name,
        name="cloud",
    )

    chain = phys.SerialChain(
        links=[
            phys.BasicLink(1.0, np.eye(4), Shape.SPHERE, radius=0.08),
            phys.BasicLink(1.0, np.eye(4), Shape.SPHERE, radius=0.08),
        ],
        joints=[
            phys.Joint(
                offset=_translation(np, 0.3, 0.0, 0.0),
                axis=np.array([0.0, 0.0, 1.0]),
                type=phys.Constraint.REVOLUTE,
            )
        ],
        static_base=True,
        world_name=source.name,
        name="chain",
    )
    chain.configuration = np.array([0.4])
    chain.velocity = np.array([0.2])
    chain.effort = np.array([0.0])

    source_values = {
        "cube_sphere_distance": cube.distance_to(sphere)[0].distance,
        "chain_cloud_distance": min(chain.distance_to(pointcloud), key=lambda p: p.distance).distance,
        "body_count": source._pyb_client.getNumBodies(),
        "constraint_count": len(source._constraints),
        "callback_count": len(source._callbacks),
    }

    selected_before = get_world().name
    pre_pool_names = set(WORLD_INSTANCES.keys())
    world_refs = []
    object_refs = []
    callback_refs = []
    subworld_names = []

    try:
        with source.pool(3) as worlds:
            assert len(worlds) == 3
            assert get_world().name == selected_before

            reference_values = None
            for subworld in worlds:
                subworld_names.append(subworld.name)
                world_refs.append(weakref.ref(subworld))

                cube_clone = subworld.get_object(f"{subworld.name}:cube")
                sphere_clone = subworld.get_object(f"{subworld.name}:sphere")
                pointcloud_clone = subworld.get_object(f"{subworld.name}:cloud")
                chain_clone = subworld.get_object(f"{subworld.name}:chain")
                clones = (cube_clone, sphere_clone, pointcloud_clone, chain_clone)
                object_refs.extend(weakref.ref(obj) for obj in clones)

                assert np.allclose(subworld.gravity, source.gravity)
                assert np.isclose(subworld.dt, source.dt)
                assert subworld._pyb_client.getNumBodies() == source._pyb_client.getNumBodies()

                assert type(cube_clone) is type(cube)
                assert type(sphere_clone) is type(sphere)
                assert type(pointcloud_clone) is type(pointcloud)
                assert type(chain_clone) is type(chain)

                assert np.allclose(cube_clone.pose, cube.pose)
                assert np.allclose(cube_clone.velocity, cube.velocity)
                assert np.allclose(sphere_clone.pose, sphere.pose)
                assert np.allclose(sphere_clone.velocity, sphere.velocity)
                assert np.allclose(pointcloud_clone.points, pointcloud.points)
                assert np.isclose(pointcloud_clone.radius, pointcloud.radius)
                assert np.allclose(chain_clone.base_pose, chain.base_pose)
                assert np.allclose(chain_clone.configuration, chain.configuration)
                assert np.allclose(chain_clone.velocity, chain.velocity)
                assert np.allclose(chain_clone.effort, chain.effort)

                constraint_id = next(iter(subworld._constraints.values()))
                constraint_info = subworld._pyb_client.getConstraintInfo(constraint_id)
                assert constraint_info[0] == cube_clone._pyb_id
                assert constraint_info[2] == sphere_clone._pyb_id
                assert constraint_info[4] == source._pyb_client.JOINT_FIXED

                callback_clone = list(subworld._callbacks.values())[0]
                callback_refs.append(weakref.ref(callback_clone))
                assert callback_clone._body.name == cube_clone.name
                assert callback_clone._body.name != cube.name
                assert callback_clone.calls == 0

                values = {
                    "cube_sphere_distance": cube_clone.distance_to(sphere_clone)[0].distance,
                    "chain_cloud_distance": min(
                        chain_clone.distance_to(pointcloud_clone),
                        key=lambda p: p.distance,
                    ).distance,
                    "body_count": subworld._pyb_client.getNumBodies(),
                    "constraint_count": len(subworld._constraints),
                    "callback_count": len(subworld._callbacks),
                }
                for key, value in values.items():
                    assert np.isclose(value, source_values[key])
                if reference_values is None:
                    reference_values = values
                else:
                    for key, value in values.items():
                        assert np.isclose(value, reference_values[key])

                subworld.step()
                assert callback_clone.calls == 1
                assert callback.calls == 0

            del subworld, clones, cube_clone, sphere_clone, pointcloud_clone, chain_clone, callback_clone

        del worlds
        gc.collect()

        assert set(WORLD_INSTANCES.keys()) == pre_pool_names
        assert all(name not in WORLD_INSTANCES for name in subworld_names)
        assert all(ref() is None for ref in world_refs)
        assert all(ref() is None for ref in object_refs)
        assert all(ref() is None for ref in callback_refs)
        assert get_world().name == selected_before
    finally:
        source._close()
        del source, cube, sphere, pointcloud, chain, callback
        gc.collect()

    print("World.pool checks passed")


def main():
    _gil_status()
    test_resource_thread_pool()
    test_world_pool()
    print("done")


if __name__ == "__main__":
    main()
