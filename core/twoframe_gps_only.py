import numpy as np


def sampson(f, reference, current):
    a, b = np.atleast_2d(reference), np.atleast_2d(current)
    a, b = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    la, lb = b @ f.T, a @ f
    return abs(np.sum(a * la, axis=1)) / np.maximum(
        np.sqrt(np.sum(la[:, :2] ** 2 + lb[:, :2] ** 2, axis=1)), 1e-15
    )
