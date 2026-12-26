import numpy as np


def skew(t):
    x, y, z = np.asarray(t, float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
