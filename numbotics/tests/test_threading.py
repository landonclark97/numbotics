import time

import pytest

from numbotics.utils import ResourceThreadPool


def _record_resource(resource, value):
    time.sleep(0.001)
    resource["values"].append(value)
    return resource["name"]


def test_resource_thread_pool_assigns_thread_local_resources():
    resources = [
        {"name": "a", "values": []},
        {"name": "b", "values": []},
        {"name": "c", "values": []},
    ]

    with ResourceThreadPool(poolsize=3, per_thread_resources=resources) as pool:
        names = pool.map(_record_resource, range(30))

    assert set(names) <= {"a", "b", "c"}
    assert sorted(value for resource in resources for value in resource["values"]) == list(range(30))


def test_resource_thread_pool_state_does_not_bleed_between_pools():
    resources_a = [{"name": "a", "values": []}]
    resources_b = [{"name": "b", "values": []}]

    with ResourceThreadPool(poolsize=1, per_thread_resources=resources_a) as pool:
        assert pool.map(_record_resource, [1]) == ["a"]

    with ResourceThreadPool(poolsize=1, per_thread_resources=resources_b) as pool:
        assert pool.map(_record_resource, [2]) == ["b"]

    assert resources_a[0]["values"] == [1]
    assert resources_b[0]["values"] == [2]


def test_resource_thread_pool_validates_resources():
    with pytest.raises(ValueError):
        ResourceThreadPool(poolsize=0, per_thread_resources=[])

    with pytest.raises(ValueError):
        ResourceThreadPool(poolsize=2, per_thread_resources=[object()])

    with pytest.raises(ValueError):
        with ResourceThreadPool(poolsize=1, per_thread_resources=[object()]) as pool:
            pool.map(lambda resource: resource)
