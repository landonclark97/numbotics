from typing import Union

import numpy as np
import meshcat
import meshcat.animation as a
import meshcat.geometry as g

from numbotics.utils import pipes


VisualShape = Union[g.Box, g.Mesh, g.Sphere, g.Cylinder, g.Plane, g.Points]


class Visualizer:
    _DRAWING_ROOT = "drawings"
    _RECORDING_ROOT = "recordings"

    def __init__(self, grid: bool = True):
        with pipes():
            self.vis = meshcat.Visualizer()
            self.vis.open()
        self.vis["/Background"].set_property("top_color", [0.35, 0.55, 0.75])
        self.vis["/Background"].set_property("bottom_color", [0.55, 0.55, 0.55])
        self.vis["/Cameras/default/rotated/<object>"].set_property("far", 10000)
        self.vis["/Grid"].set_property("visible", grid)
        self._animation = None
        self._recording_frame = None
        self._recording_object_paths = {}
        self._recording_trace_paths = set()
        self._recording_trace_state = {}
        self._registered_visuals = {}
        self._registered_colors = {}
        self._registered_alphas = {}
        self._registered_visibility = {}
        self._trace_names = set()


    def __del__(self):
        self.close()


    def close(self):
        if not hasattr(self, "vis") or self.vis is None:
            return
        self.vis.delete()
        self.vis = None


    def url(self):
        return self.vis.url()


    def register(self, name: str, visual_shape: VisualShape, material=None):
        self._registered_visuals[name] = (visual_shape, material)
        self._set_object(name, visual_shape, material)


    def set_transform(self, name: str, transform: np.ndarray):
        self.vis[name].set_transform(transform)
        if self.is_recording:
            name = self._active_recording_object_path(name)
            with self._current_animation.at_frame(self.vis, self._recording_frame) as frame:
                frame[name].set_transform(transform)


    def set_color(self, name: str, color: np.ndarray):
        self._registered_colors[name] = color
        self.vis[name].set_property("color", color.tolist())
        self._record_property(name, "color", "color", color.tolist())


    def set_alpha(self, name: str, alpha: float):
        self._registered_alphas[name] = alpha
        self.vis[name].set_property("opacity", alpha)
        self._record_property(name, "opacity", "number", alpha)


    def set_visible(self, name: str, visible: bool):
        self._registered_visibility[name] = visible
        self.vis[name].set_property("visible", visible)
        self._record_property(name, "visible", "bool", visible)


    def unregister(self, name: str):
        self._registered_visuals.pop(name, None)
        self._registered_colors.pop(name, None)
        self._registered_alphas.pop(name, None)
        self._registered_visibility.pop(name, None)
        self.vis[name].delete()


    def draw_trace(self, name: str, points: np.ndarray, color: int = 0xffffff, linewidth: float = 1.0):
        self._trace_names.add(name)
        geom = g.PointsGeometry(points.astype(np.float32).T)
        mat = g.LineBasicMaterial(color=color, linewidth=linewidth)
        self.vis[self._trace_path(name)].set_object(g.Line(geom, mat))
        self._record_trace(name, points, color=color, linewidth=linewidth)


    def remove_trace(self, name: str):
        self._trace_names.discard(name)
        self.vis[self._trace_path(name)].delete()


    @property
    def is_recording(self):
        return self._recording_frame is not None


    @property
    def _current_animation(self):
        return self._animation


    def start_recording(self, fps: int = 60):
        if self.is_recording:
            raise RuntimeError("Already recording animation")
        self._animation = a.Animation(default_framerate=fps)
        self._recording_frame = 0
        self._recording_object_paths = {}
        self._recording_trace_paths = set()
        self._recording_trace_state = {}
        self.vis[self._recording_root_path()].delete()
        self._register_recording_visuals()


    def advance_recording_frame(self):
        if self.is_recording:
            self._recording_frame += 1


    def stop_recording(self, play: bool = True, repetitions: int = 1):
        if not self.is_recording:
            raise RuntimeError("No active recording")
        animation = self._animation
        self._recording_frame = None
        self._name_animation_clips()
        if play:
            self.play_recording(repetitions=repetitions)
        return animation


    def play_recording(self, repetitions: int = 1):
        if self._animation is None:
            raise ValueError("No recorded animation")

        self._hide_live_visuals()
        self._hide_recording()
        self.vis[self._recording_objects_path()].set_property("visible", True)

        for trace_name in self._trace_names:
            self.vis[self._trace_path(trace_name)].set_property("visible", False)

        self.vis.set_animation(self._animation, play=True, repetitions=repetitions)


    def _record_property(self, name: str, prop: str, jstype: str, value):
        if not self.is_recording:
            return
        name = self._active_recording_object_path(name)
        with self._current_animation.at_frame(self.vis, self._recording_frame) as frame:
            frame[name].set_property(prop, jstype, value)


    def _record_trace(self, name: str, points: np.ndarray, color: int, linewidth: float):
        if not self.is_recording or len(points) < 2:
            return

        state = self._recording_trace_state.setdefault(
            name,
            {"last_len": 1, "next_segment": 0},
        )
        if len(points) < state["last_len"]:
            state["last_len"] = 1
        start_idx = max(1, state["last_len"])

        for idx in range(start_idx, len(points)):
            segment_index = state["next_segment"]
            state["next_segment"] += 1
            path = self._recording_trace_segment_path(name, segment_index)
            segment = points[idx - 1:idx + 1]
            geom = g.PointsGeometry(segment.astype(np.float32).T)
            mat = g.LineBasicMaterial(color=color, linewidth=linewidth)
            self.vis[path].set_object(g.Line(geom, mat))
            self.vis[path].set_property("visible", False)
            self._recording_trace_paths.add(path)

            with self._current_animation.at_frame(self.vis, 0) as frame:
                frame[path].set_property("visible", "bool", False)
            with self._current_animation.at_frame(self.vis, self._recording_frame) as frame:
                frame[path].set_property("visible", "bool", True)

        state["last_len"] = len(points)


    def _active_recording_object_path(self, name: str):
        if not self.is_recording:
            return name
        return self._recording_object_paths.get(name, name)


    def _register_recording_visuals(self):
        for visual_name, (visual_shape, material) in self._registered_visuals.items():
            path = self._recording_object_path(visual_name)
            self._recording_object_paths[visual_name] = path
            self._set_object(path, visual_shape, material)
            if visual_name in self._registered_colors:
                self.vis[path].set_property("color", self._registered_colors[visual_name].tolist())
            if visual_name in self._registered_alphas:
                self.vis[path].set_property("opacity", self._registered_alphas[visual_name])
            self.vis[path].set_property("visible", self._registered_visibility.get(visual_name, True))
        self.vis[self._recording_objects_path()].set_property("visible", False)


    def _name_animation_clips(self):
        for clip in self._animation.clips.values():
            clip.name = "recording"


    def _hide_live_visuals(self):
        for name in self._registered_visuals:
            self.vis[name].set_property("visible", False)


    def _hide_recording(self):
        self.vis[self._recording_objects_path()].set_property("visible", False)
        self._hide_recording_traces()


    def _hide_recording_traces(self):
        for trace_path in self._recording_trace_paths:
            self.vis[trace_path].set_property("visible", False)


    def _set_object(self, path: str, visual_shape: VisualShape, material=None):
        if material is not None:
            self.vis[path].set_object(visual_shape, material)
        else:
            self.vis[path].set_object(visual_shape)


    def _trace_path(self, name: str):
        return f"{self._DRAWING_ROOT}/{name}"


    def _recording_root_path(self):
        return self._RECORDING_ROOT


    def _recording_objects_path(self):
        return f"{self._recording_root_path()}/objects"


    def _recording_object_path(self, object_name: str):
        return f"{self._recording_objects_path()}/{object_name}"


    def _recording_trace_segment_path(self, trace_name: str, segment_index: int):
        return (
            f"{self._recording_root_path()}/traces/"
            f"{trace_name}/segments/{segment_index:07d}"
        )
