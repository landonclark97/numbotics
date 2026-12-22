from dataclasses import dataclass

import numpy as np

from numbotics.utils.image import Image
from numbotics.utils.helpers import readonly_array


@dataclass(frozen=True)
class PointCloudData:
    points: np.ndarray
    colors: np.ndarray | None = None
    segmentation: np.ndarray | None = None

    def __post_init__(self):
        points = readonly_array(self.points, dtype=float)
        colors = readonly_array(self.colors)
        segmentation = readonly_array(self.segmentation)

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        if colors is not None and (colors.ndim != 2 or colors.shape[1] not in (3, 4)):
            raise ValueError("colors must have shape (N, 3) or (N, 4)")
        if segmentation is not None and segmentation.ndim != 1:
            raise ValueError("segmentation must have shape (N,)")
        if colors is not None and colors.shape[0] != points.shape[0]:
            raise ValueError("colors must have the same number of rows as points")
        if segmentation is not None and segmentation.shape[0] != points.shape[0]:
            raise ValueError("segmentation must have the same number of rows as points")

        object.__setattr__(self, "points", points)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "segmentation", segmentation)

    @classmethod
    def from_image(cls, image: Image):
        if image.depth is None:
            raise ValueError("image.depth is required to create a point cloud")

        depth = image.depth
        height, width = depth.shape
        rows, cols = np.indices((height, width))

        fov_y = np.deg2rad(image.fov)
        tan_y = np.tan(fov_y / 2.0)
        tan_x = tan_y * (width / height)

        x_ndc = (2.0 * (cols + 0.5) / width) - 1.0
        y_ndc = 1.0 - (2.0 * (rows + 0.5) / height)

        valid = np.isfinite(depth) & (depth > 0.0) & (depth < image.far)

        z = depth[valid]
        camera_points = np.column_stack((
            z,
            -x_ndc[valid] * z * tan_x,
            y_ndc[valid] * z * tan_y,
        ))

        rotation = image.camera_pose[:3, :3]
        translation = image.camera_pose[:3, 3]
        points = camera_points @ rotation.T + translation

        colors = None
        if image.rgb is not None:
            colors = image.rgb[..., :3][valid]

        segmentation = None
        if image.segmentation is not None:
            segmentation = image.segmentation[valid]

        return cls(points=points, colors=colors, segmentation=segmentation)
