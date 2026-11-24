import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def random_mask(rng, shape, density=0.55, ensure_border=False):
    """A random, possibly disconnected selection that never covers the whole grid."""
    mask = rng.random(shape) < density
    mask[shape[0] // 2, shape[1] // 2] = True
    mask[-1, -1] = False
    if ensure_border:
        mask[0, :] = True
    return mask


def blob_mask(shape, center, radii):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return ((yy - center[0]) / radii[0]) ** 2 + ((xx - center[1]) / radii[1]) ** 2 <= 1.0
