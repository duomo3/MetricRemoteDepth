import numpy as np


def ray_solution(cameras, pixels):
    pixels = np.asarray(pixels, float)
    c = np.stack([cam.centre for cam in cameras])
    d = np.stack([cam.rays([p])[0] for cam, p in zip(cameras, pixels)])
    projectors = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    a = projectors.sum(0)
    e = np.linalg.eigvalsh(a)
    if e[0] <= 1e-10:
        raise ValueError("target_rays_degenerate")
    x = np.linalg.solve(a, np.einsum("vij,vj->i", projectors, c))
    return x, float(e[-1] / e[0])
