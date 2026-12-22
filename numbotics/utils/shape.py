from enum import Enum, auto

import numpy as np
from scipy.spatial.transform import Rotation as _R
from meshcat.geometry import (
    Box,
    Sphere,
    Cylinder,
    ObjMeshGeometry,
    Plane,
    MeshLambertMaterial,
    Points,
    PointsGeometry,
    PointsMaterial,
    TriangularMeshGeometry,
)

from .mesh import load_mesh


DEFAULT_POINTCLOUD_COLORS = np.array([
    [0.122, 0.467, 0.706],
    [1.000, 0.498, 0.055],
    [0.173, 0.627, 0.173],
    [0.839, 0.153, 0.157],
    [0.580, 0.404, 0.741],
    [0.549, 0.337, 0.294],
    [0.890, 0.467, 0.761],
    [0.498, 0.498, 0.498],
    [0.737, 0.741, 0.133],
    [0.090, 0.745, 0.812],
], dtype=float)


def _checkerboard_mesh(n=500, tile_size=1.0, color_a=(1, 1, 1), color_b=(0.51, 0.67, 0.93)):
    verts = []
    faces = []
    colors = []
    for i in range(-n, n):
        for j in range(-n, n):
            c = color_a if (i + j) % 2 == 0 else color_b
            x0, y0 = i * tile_size, j * tile_size
            x1, y1 = x0 + tile_size, y0 + tile_size
            idx = len(verts)
            verts.extend([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
            faces.extend([[idx, idx+1, idx+2], [idx, idx+2, idx+3]])
            colors.extend([c, c, c, c])
    return TriangularMeshGeometry(
        np.array(verts, dtype=np.float32),
        np.array(faces, dtype=np.uint32),
        color=np.array(colors, dtype=np.float32),
    )


def _meshcat_color(color: np.ndarray) -> tuple[int, float]:
    color = np.asarray(color, dtype=float).reshape(-1)
    if color.shape[0] not in (3, 4):
        raise ValueError("color must have shape (3,) or (4,)")

    if np.max(color[:3], initial=0.0) > 1.0:
        rgb = np.clip(color[:3], 0.0, 255.0).astype(int)
    else:
        rgb = np.clip(color[:3] * 255.0, 0.0, 255.0).astype(int)

    alpha = float(color[3]) if color.shape[0] == 4 else 1.0
    return (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2]), alpha


def pointcloud_colors(
        n: int,
        color: np.ndarray | None = None,
        colors: np.ndarray | None = None,
        segmentation: np.ndarray | None = None,
        palette: np.ndarray | None = None,
    ) -> np.ndarray:
    if color is not None:
        color = np.asarray(color, dtype=float)
        if color.shape[0] == 4:
            color = color[:3]
        return np.repeat(color.reshape(1, 3), n, axis=0)

    if colors is not None:
        colors = np.asarray(colors, dtype=float)
        if colors.ndim != 2 or colors.shape[0] != n or colors.shape[1] not in (3, 4):
            raise ValueError("colors must have shape (N, 3) or (N, 4)")
        colors = colors[:, :3]
        if np.max(colors, initial=0.0) > 1.0:
            colors = colors / 255.0
        return colors

    palette = DEFAULT_POINTCLOUD_COLORS if palette is None else np.asarray(palette, dtype=float)
    if palette.ndim != 2 or palette.shape[1] not in (3, 4):
        raise ValueError("palette must have shape (M, 3) or (M, 4)")
    palette = palette[:, :3]
    if np.max(palette, initial=0.0) > 1.0:
        palette = palette / 255.0

    if segmentation is None:
        return np.repeat(palette[:1], n, axis=0)

    segmentation = np.asarray(segmentation).reshape(-1)
    if segmentation.shape[0] != n:
        raise ValueError("segmentation must have shape (N,)")

    unique_segments = np.unique(segmentation)
    segment_to_color = {
        segment: palette[i % len(palette)]
        for i, segment in enumerate(unique_segments)
    }
    return np.array([segment_to_color[segment] for segment in segmentation], dtype=float)



class Shape(Enum):
    CUBE = auto()
    CUBOID = auto()
    SPHERE = auto()
    CYLINDER = auto()
    CAPSULE = auto()
    MESH = auto()
    PLANE = auto()
    POINTCLOUD = auto()
    EMPTY = auto()
    
    def create_visual_shape(self, **kwargs):
        if self == Shape.CUBE or self == Shape.CUBOID:
            half_extents = kwargs['half_extents']
            return Box(lengths=(2.0 * half_extents).tolist())
        elif self == Shape.SPHERE:
            return Sphere(radius=kwargs['radius'])
        elif self == Shape.MESH:
            # No need to perform convex decomposition for visual shapes
            _ = kwargs.pop('convex_decomposition', None)
            filename = kwargs.pop('filename')
            try:
                with load_mesh(filename=filename, **kwargs) as tmp_file:
                    return ObjMeshGeometry.from_file(tmp_file)
            except Exception as e:
                raise ValueError(f"Invalid mesh file: {filename}") from e
        elif self == Shape.CYLINDER:
            return Cylinder(height=kwargs['height'], radius=kwargs['radius'])
        elif self == Shape.PLANE:
            return _checkerboard_mesh()
        elif self == Shape.POINTCLOUD:
            points = np.asarray(kwargs['points'], dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError("points must have shape (N, 3)")
            colors = pointcloud_colors(
                points.shape[0],
                color=kwargs.get('color'),
                colors=kwargs.get('colors'),
                segmentation=kwargs.get('segmentation'),
                palette=kwargs.get('palette'),
            ).astype(np.float32)
            geometry = PointsGeometry(points.T, color=colors.T)
            material = PointsMaterial(size=kwargs.get('radius', 0.01))
            return Points(geometry, material)
        elif self == Shape.CAPSULE:
            raise NotImplementedError("Capsule visual shape not implemented")
        elif self == Shape.EMPTY:
            return None
        else:
            raise ValueError(f"Unknown visual shape type: {self}")
        
    def create_visual_material(self, **kwargs):
        if self == Shape.PLANE:
            return MeshLambertMaterial(vertexColors=True)
        if self in (Shape.POINTCLOUD, Shape.EMPTY):
            return None
        if "color" in kwargs:
            color, alpha = _meshcat_color(kwargs["color"])
            return MeshLambertMaterial(
                color=color,
                transparent=alpha < 1.0,
                opacity=alpha,
            )
        return None

    def register_collision_shape(self, **kwargs):
        import numbotics.physics as phys
        pyb = kwargs.pop('pyb_client', None)
        if pyb is None:
            pyb = phys.get_world(name=kwargs.pop('world_name', None))._pyb_client
        offset = kwargs.pop('offset', np.eye(4))
        if self == Shape.CUBE or self == Shape.CUBOID:
            col_id = pyb.createCollisionShape(
                shapeType=pyb.GEOM_BOX, 
                halfExtents=kwargs['half_extents'].tolist(),
                collisionFramePosition=offset[:3, 3].tolist(),
                collisionFrameOrientation=_R.from_matrix(offset[:3, :3]).as_quat().tolist(),
            )
        elif self == Shape.SPHERE:
            col_id = pyb.createCollisionShape(
                shapeType=pyb.GEOM_SPHERE, 
                radius=kwargs['radius'],
                collisionFramePosition=offset[:3, 3].tolist(),
                collisionFrameOrientation=_R.from_matrix(offset[:3, :3]).as_quat().tolist(),
            )
        elif self == Shape.CYLINDER:
            col_id = pyb.createCollisionShape(
                shapeType=pyb.GEOM_CYLINDER, 
                radius=kwargs['radius'], 
                height=kwargs['height'],
                collisionFramePosition=offset[:3, 3].tolist(),
                collisionFrameOrientation=_R.from_matrix(offset[:3, :3]).as_quat().tolist(),
            )
        elif self == Shape.MESH:
            filename = kwargs.pop('filename')
            try:
                with load_mesh(
                    filename=filename,
                    offset=offset,
                    **kwargs
                ) as tmp_file:
                    col_id = pyb.createCollisionShape(
                        shapeType=pyb.GEOM_MESH, 
                        fileName=tmp_file,
                    )
            except Exception as e:
                raise ValueError(f"Invalid mesh file: {filename}") from e
        elif self == Shape.CAPSULE:
            col_id = pyb.createCollisionShape(
                shapeType=pyb.GEOM_CAPSULE, 
                radius=kwargs['radius'], 
                height=kwargs['height'],
                collisionFramePosition=offset[:3, 3].tolist(),
                collisionFrameOrientation=_R.from_matrix(offset[:3, :3]).as_quat().tolist(),
            )
        elif self == Shape.PLANE:
            col_id = pyb.createCollisionShape(
                shapeType=pyb.GEOM_PLANE,
                planeNormal=kwargs['normal'].tolist(),
                collisionFramePosition=offset[:3, 3].tolist(),
                collisionFrameOrientation=_R.from_matrix(offset[:3, :3]).as_quat().tolist(),
            )
        elif self == Shape.EMPTY:
            col_id = -1
        else:
            raise ValueError(f'Invalid geometry: {self}')
        return col_id



__shape_kwargs = {
    'offset',
    'half_extents',
    'radius',
    'height',
    'width',
    'normal',
    'filename',
    'color',
    'mesh_scale',
    'auto_center',
    'convex_decomposition',
    'points',
    'colors',
    'segmentation',
    'palette',
}
def parse_shape_kwargs(kwargs: dict) -> dict:
    shape_info = {}
    for key in list(kwargs.keys()):
        if key in __shape_kwargs:
            shape_info[key] = kwargs.pop(key)
    return kwargs, shape_info
