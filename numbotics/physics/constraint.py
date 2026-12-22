import enum
from dataclasses import dataclass
from typing import Optional

import numpy as np

from numbotics.physics import pyb
from numbotics.utils.helpers import readonly_array



class Constraint(enum.Enum):
    FIXED = pyb.JOINT_FIXED
    REVOLUTE = pyb.JOINT_REVOLUTE
    PRISMATIC = pyb.JOINT_PRISMATIC
    SPHERICAL = pyb.JOINT_SPHERICAL



@dataclass(frozen=True)
class Joint:
    offset: np.ndarray
    axis: np.ndarray
    type: Constraint
    name: Optional[str] = None
    parent_pose: Optional[np.ndarray] = None
    child_pose: Optional[np.ndarray] = None
    damping: float = 0.01
    lower_limit: float = -np.inf
    upper_limit: float = np.inf
    max_velocity: float = np.inf
    max_effort: float = np.inf

    def __post_init__(self):
        if self.type == Constraint.FIXED:
            object.__setattr__(self, 'axis', readonly_array(np.zeros((3,)), dtype=np.float64))
        else:
            object.__setattr__(self, 'axis', readonly_array(self.axis, dtype=np.float64))
        object.__setattr__(self, 'offset', readonly_array(self.offset, dtype=np.float64))
        object.__setattr__(self, 'parent_pose', readonly_array(self.parent_pose, dtype=np.float64))
        object.__setattr__(self, 'child_pose', readonly_array(self.child_pose, dtype=np.float64))

    
    def __hash__(self):
        if self.name is None:
            return id(self)
        return hash(self.name)


    def _clone(self):
        return Joint(
            offset=self.offset,
            axis=self.axis,
            type=self.type,
            name=self.name,
            parent_pose=self.parent_pose,
            child_pose=self.child_pose,
            damping=self.damping,
            lower_limit=self.lower_limit,
            upper_limit=self.upper_limit,
            max_velocity=self.max_velocity,
            max_effort=self.max_effort,
        )


    @property
    def dof(self):
        if self.type == Constraint.FIXED:
            return 0
        elif self.type == Constraint.REVOLUTE:
            return 1
        elif self.type == Constraint.PRISMATIC:
            return 1
        elif self.type == Constraint.SPHERICAL:
            return 3
        else:
            raise ValueError(f'Invalid constraint type: {self.type}')
