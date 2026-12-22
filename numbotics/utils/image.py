from dataclasses import dataclass

import numpy as np

from .helpers import readonly_array


@dataclass(frozen=True)
class Image:
    rgb: np.ndarray | None
    depth: np.ndarray | None
    segmentation: np.ndarray | None
    camera_pose: np.ndarray
    fov: float
    near: float
    far: float

    def __post_init__(self):
        rgb = readonly_array(self.rgb)
        depth = readonly_array(self.depth, dtype=float)
        segmentation = readonly_array(self.segmentation)
        camera_pose = readonly_array(self.camera_pose, dtype=float)

        if rgb is not None and (rgb.ndim != 3 or rgb.shape[-1] not in (3, 4)):
            raise ValueError("rgb must have shape (height, width, 3) or (height, width, 4)")
        if depth is not None and depth.ndim == 3 and depth.shape[-1] == 1:
            depth = readonly_array(depth[..., 0])
        if depth is not None and depth.ndim != 2:
            raise ValueError("depth must have shape (height, width) or (height, width, 1)")
        if segmentation is not None and segmentation.ndim == 3 and segmentation.shape[-1] == 1:
            segmentation = readonly_array(segmentation[..., 0])
        if segmentation is not None and segmentation.ndim != 2:
            raise ValueError("segmentation must have shape (height, width) or (height, width, 1)")
        if camera_pose.shape != (4, 4):
            raise ValueError("camera_pose must have shape (4, 4)")

        image_shape = None
        for array in (rgb, depth, segmentation):
            if array is None:
                continue
            shape = array.shape[:2]
            if image_shape is None:
                image_shape = shape
            elif shape != image_shape:
                raise ValueError("rgb, depth, and segmentation must have matching image dimensions")

        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "segmentation", segmentation)
        object.__setattr__(self, "camera_pose", camera_pose)

    @property
    def height(self) -> int:
        return self.shape[0]

    @property
    def width(self) -> int:
        return self.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        for array in (self.rgb, self.depth, self.segmentation):
            if array is not None:
                return array.shape[:2]
        raise ValueError("image does not contain rgb, depth, or segmentation data")
