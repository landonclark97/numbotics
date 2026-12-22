import copy
import weakref

import numpy as np

import numbotics.physics as physics
from numbotics.graphics import VisualShape
from numbotics.math.geometry import PointCloudData
from numbotics.physics.helpers import SimpleBulletClient
from numbotics.utils import Shape, parse_shape_kwargs


class PointCloud:

    def __init__(
            self,
            data: PointCloudData,
            radius: float,
            static: bool = True,
            visual_shape: VisualShape | None = None,
            **kwargs,
        ):
        if not isinstance(data, PointCloudData):
            raise ValueError(f"data must be a PointCloudData, got {type(data)}")
        if radius <= 0.0:
            raise ValueError("radius must be positive")
        if not static:
            raise NotImplementedError("Dynamic point clouds are not supported")

        self._data = data
        self._radius = radius
        self._mass = 0.0
        self._static = True

        world = physics.get_world(name=kwargs.pop('world_name', None))
        kwargs, shape_info = parse_shape_kwargs(kwargs)
        num_points = data.points.shape[0]
        if num_points == 0:
            raise ValueError("point cloud must contain at least one point")

        if visual_shape is None:
            self._visual_shape = VisualShape(
                Shape.POINTCLOUD,
                points=data.points,
                colors=data.colors,
                segmentation=data.segmentation,
                radius=radius,
                **shape_info,
            )
        else:
            self._visual_shape = visual_shape

        self._world_name = world.name
        self._pyb_client = SimpleBulletClient(world._pyb_client._client)

        collision_shape_id = self._pyb_client.createCollisionShape(
            shapeType=self._pyb_client.GEOM_SPHERE,
            radius=radius,
        )

        identity_quat = [0.0, 0.0, 0.0, 1.0]
        self._pyb_ids = [
            self._pyb_client.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision_shape_id,
                baseVisualShapeIndex=-1,
                basePosition=point.tolist(),
                baseOrientation=identity_quat,
            )
            for point in data.points
        ]
        self._pyb_id = self._pyb_ids[0]

        self._name = kwargs.pop('name', f'pointcloud_{self._pyb_id}')
        if kwargs:
            raise ValueError(f"Unexpected keyword arguments: {', '.join(kwargs.keys())}")

        self._links_from_indices = {
            index: PointCloudPoint(self, index, pyb_id)
            for index, pyb_id in enumerate(self._pyb_ids)
        }

        world.register(self)


    def _check_registered(self):
        if self._pyb_ids is None or self._world_name is None or self._pyb_client is None:
            raise ValueError("PointCloud is not registered in the world")


    def __del__(self):
        if getattr(self, '_pyb_ids', None) is not None:
            pyb_ids = self._pyb_ids
            pyb_client = self._pyb_client
            if self._world_name is not None:
                try:
                    physics.get_world(name=self._world_name).unregister(self)
                except Exception:
                    pass
                for pyb_id in pyb_ids:
                    try:
                        pyb_client.removeBody(pyb_id)
                    except Exception:
                        pass
            self._world_name = None
            self._pyb_id = None
            self._pyb_ids = None


    def __str__(self):
        return f"entity_id_{self._pyb_id}"


    def __eq__(self, other):
        return str(self) == str(other)


    def __hash__(self):
        return hash(self.name)


    @classmethod
    def inferred_attrs(cls):
        return ['pyb_id', 'pyb_client', 'visual_shape']


    @property
    def name(self):
        return f'{self._world_name}:{self._name}'


    @property
    def data(self):
        return self._data


    @property
    def radius(self):
        return self._radius


    @property
    def points(self):
        return self._data.points


    def _clone_to_world(self, world_name: str):
        return PointCloud(
            data=self.data,
            radius=self.radius,
            static=True,
            visual_shape=copy.deepcopy(self._visual_shape),
            world_name=world_name,
            name=self._name,
        )


    def _entity_from_link_index(self, index: int):
        return self._links_from_indices[index]


    @property
    def contacts(self):
        contact_list = []
        for point in self._links_from_indices.values():
            contact_list.extend(point.contacts)

        existing_pairs = {
            (contact.subject, contact.target)
            for contact in contact_list
        }
        world = physics.get_world(name=self._world_name)
        for target in list(world._static_objects.values()) + list(world._dynamic_objects.values()):
            if target is self:
                continue
            for proximity in self.distance_to(target, max_distance=0.0):
                pair = (proximity.subject, proximity.target)
                if pair in existing_pairs:
                    continue
                existing_pairs.add(pair)
                contact_list.append(
                    physics.Contact(
                        subject=proximity.subject,
                        target=proximity.target,
                        position_on_subject=proximity.position_on_subject,
                        position_on_target=proximity.position_on_target,
                        contact_normal_target_to_subject=proximity.normal_target_to_subject,
                        contact_distance=proximity.distance,
                        normal_force=0.0,
                        lateral_friction_a=0.0,
                        lateral_friction_a_dir=np.zeros(3),
                        lateral_friction_b=0.0,
                        lateral_friction_b_dir=np.zeros(3),
                    )
                )
        return contact_list


    def distance_to(self, target: 'physics.PhysicsObject | physics.Link | physics.Chain | PointCloud | PointCloudPoint', max_distance: float = np.inf):
        proximity_list = []
        for point in self._links_from_indices.values():
            proximity_list.extend(point.distance_to(target, max_distance=max_distance))
        return proximity_list


class PointCloudPoint:

    def __init__(self, pointcloud: PointCloud, index: int, pyb_id: int):
        self._pointcloud = weakref.proxy(pointcloud)
        self._point_index = index
        self._pyb_id = pyb_id


    @property
    def name(self):
        return f"{self._pointcloud.name}:point_{self._point_index}"


    @property
    def position(self):
        self._pointcloud._check_registered()
        position, _ = self._pointcloud._pyb_client.getBasePositionAndOrientation(
            self._pyb_id
        )
        return np.array(position)


    @property
    def _pyb_id(self):
        return self.__pyb_id


    @_pyb_id.setter
    def _pyb_id(self, pyb_id: int):
        self.__pyb_id = pyb_id


    @property
    def _body_id(self):
        return self._pyb_id


    @property
    def _index(self):
        return -1


    @property
    def contacts(self):
        contact_list = []
        contacts = self._pointcloud._pyb_client.getContactPoints(bodyA=self._pyb_id)
        world = physics.get_world(name=self._pointcloud._world_name)
        for contact in contacts:
            if (target := world._pyb_entity_map.get(contact[2])) is None:
                raise ValueError(f"Target {contact[2]} is not a valid object in the world")
            if isinstance(target, physics.Chain):
                target = target._links_from_indices[contact[4]]

            contact_list.append(
                physics.Contact(
                    subject=self,
                    target=target,
                    position_on_subject=np.array(contact[5]),
                    position_on_target=np.array(contact[6]),
                    contact_normal_target_to_subject=np.array(contact[7]),
                    contact_distance=contact[8],
                    normal_force=contact[9],
                    lateral_friction_a=contact[10],
                    lateral_friction_a_dir=np.array(contact[11]),
                    lateral_friction_b=contact[12],
                    lateral_friction_b_dir=np.array(contact[13]),
                )
            )
        return contact_list


    def distance_to(self, target: 'physics.PhysicsObject | physics.Link | physics.Chain | PointCloud | PointCloudPoint', max_distance: float = np.inf):
        if isinstance(target, PointCloud):
            proximity_list = []
            for target_point in target._links_from_indices.values():
                proximity_list.extend(self.distance_to(target_point, max_distance=max_distance))
            return proximity_list

        target_is_link = isinstance(target, (physics.Link, PointCloudPoint))
        distances = self._pointcloud._pyb_client.getClosestPoints(
            self._pyb_id,
            target._body_id if target_is_link else target._pyb_id,
            max_distance,
            **({'linkIndexB': target._index} if target_is_link else {}),
        )

        proximity_list = []
        world = physics.get_world(name=self._pointcloud._world_name)
        for distance in distances:
            if (target := world._pyb_entity_map.get(distance[2])) is None:
                raise ValueError(f"Target {distance[2]} is not a valid object in the world")
            if isinstance(target, physics.Chain):
                target = target._links_from_indices[distance[4]]

            proximity_list.append(
                physics.Proximity(
                    subject=self,
                    target=target,
                    position_on_subject=np.array(distance[5]),
                    position_on_target=np.array(distance[6]),
                    normal_target_to_subject=np.array(distance[7]),
                    distance=distance[8],
                )
            )
        return proximity_list
