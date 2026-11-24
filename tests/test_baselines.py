import numpy as np
import pytest

import lib
from lib.domain import boundary_of
from lib.guidance import gradient
from lib.metrics import boundary_mismatch, guidance_energy, psnr

from conftest import blob_mask


@pytest.fixture
def scene(rng):
    yy, xx = np.mgrid[0:80, 0:100]
    target = np.clip(np.stack([60 + yy, 90 + 0.5 * xx, 140 - 0.3 * yy], -1), 0, 255)
    source = np.clip(target * 0.4 + rng.uniform(0, 60, target.shape), 0, 255)
    mask = blob_mask((80, 100), (40, 50), (20, 26))
    return source.astype(np.uint8), target.astype(np.uint8), mask


def test_naive_paste(scene):
    src, dst, mask = scene
    out = lib.naive_paste(src, dst, mask)
    np.testing.assert_array_equal(out[mask], src[mask])
    np.testing.assert_array_equal(out[~mask], dst[~mask])


def test_feathered_paste_blends_across_the_seam(scene):
    src, dst, mask = scene
    out = lib.feathered_paste(src, dst, mask, radius=4).astype(float)
    seam = boundary_of(mask)
    naive = lib.naive_paste(src, dst, mask).astype(float)
    assert not np.array_equal(out[seam], naive[seam])
    assert out.shape == dst.shape and out.dtype == float


def test_pyramid_blend_shapes(scene):
    src, dst, mask = scene
    out = lib.pyramid_blend(src, dst, mask, offset=(3, -4), levels=4)
    assert out.shape == dst.shape and out.dtype == np.uint8
    far = np.zeros(mask.shape, bool)
    far[:5, :5] = True
    assert np.abs(out[far].astype(int) - dst[far].astype(int)).max() <= 2


def test_opencv_clone_identity_validates_offset_convention(scene):
    """With source == destination, OpenCV must give back the image: this fails if
    the conversion from our offset to OpenCV's centre point is off by a pixel."""
    _, dst, mask = scene
    out = lib.opencv_seamless_clone(dst, dst, mask, offset=(0, 0))
    assert np.abs(out.astype(int) - dst.astype(int)).max() <= 2


def test_opencv_clone_close_to_ours(scene):
    src, dst, mask = scene
    ours = lib.seamless_clone(src, dst, mask, offset=(5, -7)).image
    cv = lib.opencv_seamless_clone(src, dst, mask, offset=(5, -7))
    assert psnr(ours, cv) > 30
    with pytest.raises(ValueError):
        lib.opencv_seamless_clone(src, dst, mask, offset=(70, 0))


def test_opencv_editing_wrappers_run(scene):
    _, dst, mask = scene
    for out in (
        lib.opencv_texture_flattening(dst, mask),
        lib.opencv_illumination_change(dst, mask),
        lib.opencv_color_change(dst, mask, (1.5, 0.5, 0.5)),
    ):
        assert out.shape == dst.shape and out.dtype == np.uint8


def test_poisson_beats_cut_and_paste_on_the_seam(scene):
    src, dst, mask = scene
    v = gradient(src)
    e_poisson = guidance_energy(lib.seamless_clone(src, dst, mask).image, mask, v)
    e_naive = guidance_energy(lib.naive_paste(src, dst, mask), mask, v)
    assert e_naive.interior == pytest.approx(0, abs=1e-9)  # cut-and-paste copies g exactly...
    assert e_poisson.seam < 0.5 * e_naive.seam  # ...but concentrates the error on the seam
    assert e_poisson.energy < 0.2 * e_naive.energy  # Poisson minimises eq. (6)
    assert boundary_mismatch(dst, src, mask) > 10
