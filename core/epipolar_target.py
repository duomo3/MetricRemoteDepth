import numpy as np


def fundamental_matrix(reference, current):
    """Calibrated CURRENT->REFERENCE F, for the project's edge-origin K."""
    axis = np.diag([1.0, -1.0, -1.0])
    r0, r1 = axis @ reference.rotation.T, axis @ current.rotation.T
    r = r0 @ r1.T
    t = r0 @ (current.centre - reference.centre)
    if np.linalg.norm(t) < 1e-8:
        raise ValueError("epipolar_degenerate_baseline")
    cross = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])

    def intrinsic(c):
        return np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]])

    f = (
        np.linalg.inv(intrinsic(reference)).T
        @ cross
        @ r
        @ np.linalg.inv(intrinsic(current))
    )
    return f / np.linalg.norm(f)
