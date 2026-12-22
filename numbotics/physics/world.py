import weakref
import time
from typing import Callable, Any
import contextlib
import copy

import numpy as np
from scipy.spatial.transform import Rotation as _R
from pybullet_utils.bullet_client import BulletClient

from numbotics.physics import pyb
from numbotics.graphics import Visualizer
from numbotics.math import trans_mat
from numbotics.utils import Image, Shape, pipes
from .object import PhysicsObject
from .pointcloud import PointCloud
from .chain import Chain, Link
from .constraint import Constraint, Joint


WORLD_INSTANCES: dict[str, 'World'] = {}
SELECTED_WORLD: str | None = None


class _ClosedBulletClient:
    def disconnect(self):
        pass



def get_world(name: str | None = None):
    global WORLD_INSTANCES, SELECTED_WORLD
    if name is None:
        name = SELECTED_WORLD
    if name is None and len(WORLD_INSTANCES) == 0:
        name = 'world_0'
    if name is None:
        raise ValueError('There should always be a selected World instance if a World exists')
    if name not in WORLD_INSTANCES:
        WORLD_INSTANCES[name] = World(name=name)
    SELECTED_WORLD = name
    return WORLD_INSTANCES[name]



class World:

    def __init__(self, name: str | None = None, visualize: bool = False, grid: bool = True):
        global WORLD_INSTANCES, SELECTED_WORLD
        # If we use normal dicts, objects created in functions and other
        # local scopes will not be deleted automatically because the
        # references will be tracked by these sets.
        if name is None:
            self._name = f'world_{len(WORLD_INSTANCES)}'
        else:
            self._name = name
        if name in WORLD_INSTANCES:
            raise ValueError(f'World with name {name} already exists')
        WORLD_INSTANCES[self._name] = self
        SELECTED_WORLD = self._name

        self._static_objects = weakref.WeakValueDictionary()
        self._dynamic_objects = weakref.WeakValueDictionary()
        self._pyb_entity_map = weakref.WeakValueDictionary()
        self._callbacks = weakref.WeakValueDictionary()
        self._constraints = {}
        self._gravity = np.zeros(3)
        self._traces = {}

        self._vis = Visualizer(grid=grid) if visualize else None

        with pipes():
            self._pyb_client = BulletClient(connection_mode=pyb.DIRECT)
        self._pyb_client.setGravity(self._gravity[0], self._gravity[1], self._gravity[2])


    def __del__(self):
        for body in list(self._static_objects.values()) + list(self._dynamic_objects.values()):
            self.unregister(body)
        
        self._static_objects = None
        self._dynamic_objects = None
        self._pyb_entity_map = None
        self._callbacks = None
        self._constraints = None
        self._gravity = None
        self._traces = None

        if self._vis is not None:
            self._vis.close()
            self._vis = None
        
        self._pyb_client.disconnect()
        self._pyb_client = None


    @property
    def name(self):
        return self._name


    @property
    def visualizer_url(self):
        if self._vis is not None:
            return self._vis.url()
        else:
            return None


    @property
    def animation(self):
        if self._vis is None:
            return None
        return self._vis._animation


    @contextlib.contextmanager
    def recording(
            self,
            fps: int | None = None,
            play: bool = True,
            repetitions: int = 1,
            keep_alive: bool = True,
        ):
        vis = self._require_visualizer("record MeshCat animation")
        if fps is None:
            fps = int(round(1.0 / self.dt))

        vis.start_recording(fps=fps)
        try:
            self.update_visualizer()
            vis.advance_recording_frame()
            yield self
        finally:
            vis.stop_recording(play=play, repetitions=repetitions)
            if keep_alive:
                self._keep_recording_alive(repetitions=repetitions)


    def play_recording(self, repetitions: int = 1):
        self._require_visualizer("play MeshCat animation").play_recording(repetitions=repetitions)


    def _keep_recording_alive(self, repetitions: int = 1):
        try:
            input("Press Enter to close simulation recording...")
        except EOFError:
            pass


    def _require_visualizer(self, action: str):
        if self._vis is None:
            raise ValueError(f"World must be created with visualize=True to {action}")
        return self._vis


    @contextlib.contextmanager
    def pool(
            self,
            poolsize: int = 1,
            name_prefix: str | None = None,
            visualize: bool = False,
            grid: bool = True,
        ):
        global SELECTED_WORLD

        if poolsize < 1:
            raise ValueError("poolsize must be at least 1")

        worlds = []
        prefix = self.name if name_prefix is None else name_prefix
        selected_world = SELECTED_WORLD

        try:
            for i in range(poolsize):
                worlds.append(
                    self._clone(
                        name=self._next_pool_world_name(f"{prefix}_subworld", start=i),
                        visualize=visualize,
                        grid=grid,
                    )
                )
            SELECTED_WORLD = selected_world
            yield worlds
        finally:
            for world in reversed(worlds):
                world._close()
            SELECTED_WORLD = selected_world if selected_world in WORLD_INSTANCES else None


    def _clone(self, name: str, visualize: bool = False, grid: bool = True):
        target = World(name=name, visualize=visualize, grid=grid)
        cloned_objects = {}

        try:
            target.dt = self.dt
            target.gravity = np.array(self.gravity, dtype=float, copy=True)

            for body in self._registered_bodies():
                cloned = body._clone_to_world(world_name=target.name)
                cloned_objects[body.name] = cloned

            cloned_callbacks = self._clone_callbacks_to(target, cloned_objects)
            target._pool_refs = list(cloned_objects.values()) + cloned_callbacks
            self._clone_constraints_to(target, cloned_objects)
        except Exception:
            target._close()
            raise

        return target


    def _close(self):
        global WORLD_INSTANCES, SELECTED_WORLD

        bodies = list(self._static_objects.values()) + list(self._dynamic_objects.values())

        for constraint_id in list(self._constraints.values()):
            try:
                self._pyb_client.removeConstraint(constraint_id)
            except Exception:
                pass

        if self._vis is not None:
            for body in bodies:
                try:
                    self.unregister(body)
                except Exception:
                    pass
            self._vis.close()
            self._vis = None

        for body in bodies:
            try:
                self._detach_body(body)
            except Exception:
                pass

        self._static_objects.clear()
        self._dynamic_objects.clear()
        self._pyb_entity_map.clear()
        self._callbacks.clear()
        self._constraints.clear()
        self._traces.clear()

        if self._pyb_client is not None:
            self._pyb_client.disconnect()
            self._pyb_client = _ClosedBulletClient()

        if hasattr(self, "_pool_refs"):
            self._pool_refs.clear()

        WORLD_INSTANCES.pop(self.name, None)
        if SELECTED_WORLD == self.name:
            SELECTED_WORLD = None


    def _registered_bodies(self):
        bodies = []
        seen = set()

        for registry in (self._static_objects, self._dynamic_objects):
            for body in list(registry.values()):
                if id(body) in seen:
                    continue
                seen.add(id(body))
                bodies.append(body)

        return bodies


    def _detach_body(self, body):
        if isinstance(body, PointCloud):
            if body._pyb_ids is not None:
                for pyb_id in body._pyb_ids:
                    try:
                        body._pyb_client.removeBody(pyb_id)
                    except Exception:
                        pass
            body._pyb_ids = None
            body._pyb_id = None
            body._world_name = None
            body._pyb_client = None
            return

        if isinstance(body, (PhysicsObject, Chain)):
            if body._pyb_id is not None:
                try:
                    body._pyb_client.removeBody(body._pyb_id)
                except Exception:
                    pass
            body._pyb_id = None
            body._world_name = None
            body._pyb_client = None

            if isinstance(body, Chain):
                for link in body._links:
                    link._body_id = None
                    link._world_name = None
                    link._pyb_client = None
            return

        raise ValueError(f"Unknown body type: {type(body)}")


    def _clone_callbacks_to(self, target: 'World', cloned_objects: dict):
        cloned_callbacks = []

        for callback in list(self._callbacks.values()):
            cloned = copy.copy(callback)
            if hasattr(callback, "_body"):
                cloned._body = weakref.proxy(
                    self._map_entity_to_world(callback._body, target, cloned_objects)
                )
            if hasattr(callback, "_local_offset"):
                cloned._local_offset = np.array(callback._local_offset, dtype=float, copy=True)

            target.add_callback(cloned)
            cloned_callbacks.append(cloned)

        return cloned_callbacks


    def _clone_constraints_to(self, target: 'World', cloned_objects: dict):
        for _, constraint_id in self._constraints.items():
            info = self._pyb_client.getConstraintInfo(constraint_id)

            parent_body_id, parent_link_index = self._map_body_link_to_world(
                target,
                cloned_objects,
                body_id=info[0],
                link_index=info[1],
            )
            child_body_id, child_link_index = self._map_body_link_to_world(
                target,
                cloned_objects,
                body_id=info[2],
                link_index=info[3],
            )

            cloned_constraint_id = target._pyb_client.createConstraint(
                parentBodyUniqueId=parent_body_id,
                parentLinkIndex=parent_link_index,
                childBodyUniqueId=child_body_id,
                childLinkIndex=child_link_index,
                jointType=info[4],
                jointAxis=info[5],
                parentFramePosition=info[6],
                childFramePosition=info[7],
                parentFrameOrientation=info[8],
                childFrameOrientation=info[9],
            )
            target._constraints[(parent_body_id, parent_link_index, child_body_id, child_link_index)] = (
                cloned_constraint_id
            )


    def _map_body_link_to_world(
            self,
            target: 'World',
            cloned_objects: dict,
            *,
            body_id: int,
            link_index: int,
        ):
        source_entity = self._pyb_entity_map[body_id]

        if isinstance(source_entity, Chain):
            if link_index == -1:
                target_chain = cloned_objects[source_entity.name]
                return target_chain._pyb_id, -1

            target_entity = self._map_entity_to_world(
                source_entity._links_from_indices[link_index],
                target,
                cloned_objects,
            )
            return target_entity._body_id, target_entity._index

        target_entity = self._map_entity_to_world(source_entity, target, cloned_objects)
        if hasattr(target_entity, "_body_id"):
            return target_entity._body_id, target_entity._index
        return target_entity._pyb_id, -1


    def _map_entity_to_world(self, entity, target: 'World', cloned_objects: dict):
        source_name = entity.name
        if source_name in cloned_objects:
            return cloned_objects[source_name]

        if source_name.startswith(f"{self.name}:"):
            target_name = f"{target.name}:{source_name[len(self.name) + 1:]}"
            target_entity = target.get_object(target_name)
            if target_entity is not None:
                return target_entity

            if ":point_" in target_name:
                pointcloud_name, point_name = target_name.rsplit(":point_", 1)
                pointcloud = target.get_object(pointcloud_name)
                if pointcloud is not None:
                    return pointcloud._entity_from_link_index(int(point_name))

        raise ValueError(f"Could not map entity {source_name} to cloned world {target.name}")


    def _next_pool_world_name(self, prefix: str, start: int = 0):
        index = start
        while True:
            name = f"{prefix}_{index}"
            if name not in WORLD_INSTANCES:
                return name
            index += 1


    def step(self, sleep: bool = False):
        step_start = time.time()

        for callback in list(self._callbacks.values()):
            callback()

        self._pyb_client.stepSimulation()
        self.update_visualizer()
        if self._vis is not None and self._vis.is_recording:
            self._vis.advance_recording_frame()
        
        step_end = time.time()
        if sleep and (step_end - step_start) < self.dt:
            time.sleep(self.dt - (step_end - step_start))


    def step_collision_detection(self):
        self._pyb_client.performCollisionDetection()
        self.update_visualizer()
        if self._vis is not None and self._vis.is_recording:
            self._vis.advance_recording_frame()
                

    def update_visualizer(self):
        
        if self._vis is not None:

            for body in list(self._static_objects.values()) + list(self._dynamic_objects.values()):
                if isinstance(body, PhysicsObject):
                    T = body.pose
                    if body._visual_shape.shape == Shape.CYLINDER:
                        T = T @ trans_mat(orn=_R.from_euler("x", -np.pi / 2).as_matrix())
                    self._vis.set_transform(body.name, T)
                elif isinstance(body, Chain):
                    poses = body.poses
                    for link, T in zip(body._links, poses):
                        if link._visual_shape.shape == Shape.EMPTY:
                            continue
                        T = T @ link._visual_shape.offset
                        if link._visual_shape.shape == Shape.CYLINDER:
                            # Correct different default orientation for cylinders
                            # between PyBullet and Meshcat
                            T = T @ trans_mat(orn=_R.from_euler("x", -np.pi / 2).as_matrix())
                        self._vis.set_transform(link.name, T)

                elif isinstance(body, PointCloud):
                    continue
                else:
                    raise ValueError(f"Unknown body type: {type(body)}")

            for name, trace in self._traces.items():
                point = trace['fn']()
                buf = trace['buffer']
                if len(buf) >= trace['max_points']:
                    buf.pop(0)
                buf.append(point.copy())
                if len(buf) >= 2:
                    self._vis.draw_trace(name, np.array(buf), color=trace['color'], linewidth=trace['linewidth'])


    def add_trace(self, name: str, fn: 'Callable', color: tuple = (1.0, 1.0, 1.0), max_points: int = 10_000, linewidth: float = 1.0):
        hex_color = (int(color[0] * 255) << 16) | (int(color[1] * 255) << 8) | int(color[2] * 255)
        self._traces[name] = {
            'fn': fn,
            'buffer': [],
            'max_points': max_points,
            'color': hex_color,
            'linewidth': linewidth,
        }


    def remove_trace(self, name: str):
        self._traces.pop(name, None)
        if self._vis is not None:
            self._vis.remove_trace(name)


    def clear(self):
        self._static_objects = weakref.WeakValueDictionary()
        self._dynamic_objects = weakref.WeakValueDictionary()
        self._pyb_entity_map = weakref.WeakValueDictionary()
        self._callbacks = weakref.WeakValueDictionary()
        self._constraints = {}
        self._gravity = np.zeros(3)
        self._traces = {}

        self._pyb_client.setGravity(self._gravity[0], self._gravity[1], self._gravity[2])
        self._pyb_client.resetSimulation()


    def get_object(self, name: str, default: Any = None):
        if name in self._static_objects:
            return self._static_objects[name]
        elif name in self._dynamic_objects:
            return self._dynamic_objects[name]
        else:
            # fallback to search for links. NOTE: chains cannot be static.
            for obj in list(self._dynamic_objects.values()):
                if isinstance(obj, Chain):
                    for link in obj._links:
                        if link.name == name:
                            return link
        return default


    @property
    def gravity(self):
        return self._gravity


    @gravity.setter
    def gravity(self, g: np.ndarray):
        self._gravity = np.array(g)
        self._pyb_client.setGravity(g[0], g[1], g[2])


    @property
    def dt(self):
        if not hasattr(self, '_dt'):
            self._dt = self._pyb_client.getPhysicsEngineParameters()["fixedTimeStep"]
        return self._dt


    @dt.setter
    def dt(self, dt: float):
        self._dt = dt
        self._pyb_client.setPhysicsEngineParameter(fixedTimeStep=dt)


    def register(self, body):
        if not isinstance(body, PhysicsObject) and not isinstance(body, Chain) and not isinstance(body, PointCloud):
            raise ValueError(f"Unknown body type: {type(body)}")

        if body._static:
            self._static_objects[body.name] = body
        else:
            self._dynamic_objects[body.name] = body
        if isinstance(body, PointCloud):
            for point in body._links_from_indices.values():
                self._pyb_entity_map[point._pyb_id] = point
        else:
            self._pyb_entity_map[body._pyb_id] = body

        if self._vis is not None:
            
            if isinstance(body, PhysicsObject):
                T = body.pose
                if body._visual_shape.shape == Shape.CYLINDER:
                    T = T @ trans_mat(orn=_R.from_euler("x", -np.pi / 2).as_matrix())
                self._vis.register(body.name, body._visual_shape.visual_shape, body._visual_shape.material)
                self._vis.set_transform(body.name, T)
                if body._visual_shape.material is None:
                    self._vis.set_color(body.name, body._visual_shape.color)
            
            elif isinstance(body, Chain):
                poses = body.poses
                for link, T in zip(body._links, poses):
                    if link._visual_shape.shape == Shape.EMPTY:
                        continue
                    
                    T = T @ link._visual_shape.offset
                    if link._visual_shape.shape == Shape.CYLINDER:
                        # Correct different default orientation for cylinders
                        # between PyBullet and Meshcat
                        T = T @ trans_mat(orn=_R.from_euler("x", -np.pi / 2).as_matrix())

                    self._vis.register(
                        link.name,
                        link._visual_shape.visual_shape,
                        link._visual_shape.material,
                    )
                    self._vis.set_transform(link.name, T)
                    if link._visual_shape.material is None:
                        self._vis.set_color(link.name, link._visual_shape.color)

            elif isinstance(body, PointCloud):
                if body._visual_shape.shape != Shape.EMPTY:
                    self._vis.register(
                        body.name,
                        body._visual_shape.visual_shape,
                        body._visual_shape.material,
                    )


    def unregister(self, body):
        if not isinstance(body, PhysicsObject) and not isinstance(body, Chain) and not isinstance(body, PointCloud):
            raise ValueError(f"Unknown body type: {type(body)}")
        
        if self._vis is not None:
            if isinstance(body, PhysicsObject):
                self._vis.unregister(body.name)
            elif isinstance(body, Chain):
                for link in body._links:
                    self._vis.unregister(link.name)
            elif isinstance(body, PointCloud):
                if body._visual_shape.shape != Shape.EMPTY:
                    self._vis.unregister(body.name)

        if body.name in self._static_objects:
            del self._static_objects[body.name]
        elif body.name in self._dynamic_objects:
            del self._dynamic_objects[body.name]
        if isinstance(body, PointCloud):
            for point in body._links_from_indices.values():
                self._pyb_entity_map.pop(point._pyb_id, None)
        else:
            del self._pyb_entity_map[body._pyb_id]

        if f'callback_{body.name}' in self._callbacks:
            del self._callbacks[f'callback_{body.name}']


    def add_callback(self, callback: Callable):
        if not isinstance(callback, Callable):
            raise ValueError(f"Callback must be a callable, got {type(callback)}")
        self._callbacks[f'callback_{callback._body.name}'] = callback


    def add_constraint(self, body1, body2, constraint: Joint):
        if constraint.type not in (Constraint.FIXED, Constraint.PRISMATIC):
            raise NotImplementedError(
                f"Only fixed and prismatic constraints can be added programmatically, got {constraint.type}"
            )

        if isinstance(body1, Chain):
            body1_id = body1._pyb_id
            body1_link_index = -1
        elif isinstance(body1, Link):
            body1_id = body1._body_id
            body1_link_index = body1._index if body1._index is not None else -1
        elif isinstance(body1, PhysicsObject):
            body1_id = body1._pyb_id
            body1_link_index = -1

        if isinstance(body2, Chain):
            body2_id = body2._pyb_id
            body2_link_index = -1
        elif isinstance(body2, Link):
            body2_id = body2._body_id
            body2_link_index = body2._index if body2._index is not None else -1
        elif isinstance(body2, PhysicsObject):
            body2_id = body2._pyb_id
            body2_link_index = -1

        parent_pose = constraint.parent_pose if constraint.parent_pose is not None else np.eye(4)
        child_pose = constraint.child_pose if constraint.child_pose is not None else np.eye(4)
        parent_pose = constraint.offset @ parent_pose
        child_pose = constraint.offset @ child_pose
        self._constraints[(body1_id, body1_link_index, body2_id, body2_link_index)] = (
            self._pyb_client.createConstraint(
                parentBodyUniqueId=body1_id,
                parentLinkIndex=body1_link_index,
                childBodyUniqueId=body2_id,
                childLinkIndex=body2_link_index,
                jointType=constraint.type.value,
                jointAxis=constraint.axis.tolist(),
                parentFramePosition=parent_pose[:3, 3].tolist(),
                childFramePosition=child_pose[:3, 3].tolist(),
                parentFrameOrientation=_R.from_matrix(parent_pose[:3, :3])
                .as_quat()
                .tolist(),
                childFrameOrientation=_R.from_matrix(child_pose[:3, :3])
                .as_quat()
                .tolist(),
            )
        )


    def image(
            self,
            width: int,
            height: int,
            camera_pose: np.ndarray,
            near: float = 0.01,
            far: float = 1000,
            fov: float = 60,
            rgb: bool = True,
            depth: bool = True,
            segmentation: bool = False,
        ):
        if not (rgb or depth or segmentation):
            raise ValueError("At least one of rgb, depth, or segmentation must be True")

        # Camera is based at camera pose position, looking through x-axis,
        # with z-axis representing the "up" direction.
        camera_position = camera_pose[:3, 3]
        view_mat = self._pyb_client.computeViewMatrix(
            cameraEyePosition=camera_position.tolist(),
            cameraTargetPosition=(camera_position + camera_pose[:3, 0]).tolist(),
            cameraUpVector=camera_pose[:3, 2].tolist(),
        )

        proj_mat = self._pyb_client.computeProjectionMatrixFOV(
            fov=fov,
            aspect=width / height,
            nearVal=near,
            farVal=far,
        )

        image_flags = 0 if segmentation else self._pyb_client.ER_NO_SEGMENTATION_MASK
        raw_image = self._pyb_client.getCameraImage(
            width, 
            height, 
            viewMatrix=view_mat, 
            projectionMatrix=proj_mat, 
            renderer=self._pyb_client.ER_BULLET_HARDWARE_OPENGL,
            flags=image_flags,
        )

        rgb_img = None
        if rgb:
            rgb_img = np.array(raw_image[2], dtype=np.uint8).reshape(height, width, 4)

        depth_img = None
        if depth:
            depth_buffer = np.array(raw_image[3], dtype=float).reshape(height, width)
            depth_img = (far * near) / (far - (far - near) * depth_buffer)

        segmentation_img = None
        if segmentation:
            segmentation_img = np.array(raw_image[4]).reshape(height, width)

        return Image(
            rgb=rgb_img,
            depth=depth_img,
            segmentation=segmentation_img,
            camera_pose=camera_pose,
            fov=fov,
            near=near,
            far=far,
        )
