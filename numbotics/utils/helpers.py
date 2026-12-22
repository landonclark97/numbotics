import numpy as np


def readonly_array(value, *, dtype=None):
    if value is None:
        return None
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array
