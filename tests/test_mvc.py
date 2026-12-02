"""Mean-value coordinates cloning (Farbman et al. 2009)."""

import numpy as np
import pytest

import lib
from lib import mvc
from lib.domain import Domain, boundary_of
from lib.masks import disk_mask, ellipse_mask

from conftest import blob_mask


def region():
    """An ellipse with a hole, plus a second small component."""
    h, w = 120, 150
    omega = ellipse_mask((h, w), (75, 60), (60, 45)) & ~disk_mask((h, w), (80, 62), 12)
    omega |= disk_mask((h, w), (18, 15), 7)
    return omega


def affine(shape):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.stack([3 + 0.5 * yy - 0.25 * xx, 100 - 0.1 * xx, 0.3 * yy], -1).astype(float)


def test_boundary_loops_are_dOmega_and_oriented():
    omega = region()
    b = mvc.boundary_polygons(omega)
    on_loop = np.zeros_like(omega)
    on_loop[b.points[:, 0], b.points[:, 1]] = True
    np.testing.assert_array_equal(on_loop, boundary_of(omega))
    areas = [mvc._signed_area(b.points[a:z]) for a, z, _ in b.loops]
    assert sum(a > 0 for a in areas) == 2 and sum(a < 0 for a in areas) == 1  # 2 outer, 1 hole


def test_partition_of_unity():
    omega = region()
    c = mvc.build_coordinates(omega, mode="exact", hierarchical=False)
    ones = c.evaluate(np.ones((c.boundary.m, 1)))
    np.testing.assert_allclose(ones, 1.0, atol=1e-12)


@pytest.mark.parametrize("mode", ["exact", "mesh"])
def test_linear_precision(mode):
    """MVC reproduces affine functions exactly (with holes and several components)."""
    omega = region()
    data = affine(omega.shape)
    c = mvc.build_coordinates(omega, mode=mode, hierarchical=False)
    pts = c.boundary.points
    r = c.evaluate(data[pts[:, 0], pts[:, 1]])
    d = Domain.from_mask(omega)
    np.testing.assert_allclose(r, data[d.ys, d.xs], atol=1e-9)


def test_hierarchical_sampling_is_close_and_sparse():
    omega = ellipse_mask((260, 300), (150, 130), (120, 100))
    data = affine(omega.shape)
    full = mvc.build_coordinates(omega, mode="mesh", hierarchical=False)
    fast = mvc.build_coordinates(omega, mode="mesh", hierarchical=True)
    pts = full.boundary.points
    vals = data[pts[:, 0], pts[:, 1]]
    assert np.abs(fast.evaluate(vals) - full.evaluate(vals)).max() < 1.0
    assert fast.stats["samples_per_vertex"] < 0.25 * full.stats["samples_per_vertex"]


def test_mesh_has_far_fewer_vertices_than_pixels():
    omega = disk_mask((300, 300), (150, 150), 120)
    c = mvc.build_coordinates(omega)
    assert c.stats["mesh_vertices"] < 0.1 * omega.sum()


def test_mvc_clone_absorbs_affine_offsets(rng):
    target = rng.uniform(0, 255, (60, 70, 3))
    source = target - affine(target.shape)
    mask = blob_mask((60, 70), (30, 35), (20, 25))
    out = lib.seamless_clone(source, target, mask, solver="mvc",
                             solver_options={"hierarchical": False}).image
    np.testing.assert_allclose(out, target, atol=1e-8)


def test_mvc_close_to_poisson_for_smooth_mismatch():
    """For a convex region and a smooth mismatch the two membranes nearly agree
    (paper section 5: "difficult to tell apart"), although they are not equal."""
    yy, xx = np.mgrid[0:100, 0:120]
    target = np.stack([100 + 40 * np.sin(yy / 15.0) * np.cos(xx / 20.0)] * 3, -1)
    source = np.stack([60 + 0.3 * xx] * 3, -1)
    mask = ellipse_mask(target.shape, (60, 50), (40, 32))
    p = lib.seamless_clone(source, target, mask).values
    m = lib.seamless_clone(source, target, mask, solver="mvc").values
    rms = np.sqrt(np.mean((p - m) ** 2))
    assert 0 < rms < 0.05 * 40  # within 5% of the mismatch amplitude


def test_coordinates_are_cached_per_shape(rng):
    src = rng.uniform(0, 255, (50, 50, 3))
    dst = rng.uniform(0, 255, (80, 80, 3))
    mask = blob_mask((50, 50), (25, 25), (12, 14))
    cache = lib.FactorCache()
    a = lib.seamless_clone(src, dst, mask, (5, 5), solver="mvc", solver_options={"cache": cache})
    b = lib.seamless_clone(src, dst, mask, (20, 15), solver="mvc", solver_options={"cache": cache})
    assert not a.solve_info.cached and b.solve_info.cached


def test_selective_boundary_suppression():
    target = np.full((60, 60, 3), 100.0)
    source = np.full((60, 60, 3), 100.0)
    mask = disk_mask((60, 60), (30, 30), 20)
    target[:, 48:] = 250.0  # a bright object cut by the right side of the boundary
    plain = lib.seamless_clone(source, target, mask, solver="mvc").values
    kept = lib.seamless_clone(source, target, mask, solver="mvc",
                              solver_options={"suppress": "auto"})
    assert kept.solve_info.extra["suppressed"] > 0
    # without suppression the bright boundary part smudges into the interior
    assert plain[30, 30].mean() > 110 and abs(kept.values[30, 30].mean() - 100) < 1.0


def test_mvc_rejects_non_gradient_guidance(rng):
    img = rng.uniform(0, 255, (40, 40, 3))
    mask = blob_mask((40, 40), (20, 20), (10, 10))
    with pytest.raises(ValueError, match="gradient"):
        lib.texture_flatten(img, mask, solver="mvc")


def test_mvc_mixed_clone_of_identical_images_is_identity(rng):
    img = rng.uniform(0, 255, (40, 40, 3))
    mask = blob_mask((40, 40), (20, 20), (10, 10))
    out = lib.mixed_clone(img, img, mask, solver="mvc")
    np.testing.assert_allclose(out.image, img, atol=1e-6)


def test_mvc_mixed_clone_keeps_destination_texture(rng):
    """A flat source with one stroke: the stroke is cloned, the texture shows through."""
    h, w = 64, 64
    ys, xs = np.mgrid[:h, :w]
    texture = 128 + 60 * np.sin(xs * 1.3)[..., None] * np.ones(3)
    source = np.full((h, w, 3), 200.0)
    source[30:34, 12:52] = 20.0  # dark stroke
    mask = blob_mask((h, w), (32, 32), (22, 26))
    for per_channel in (True, False):
        mixed = lib.mixed_clone(source, texture, mask, solver="mvc", per_channel=per_channel)
        plain = lib.seamless_clone(source, texture, mask, solver="mvc").values
        roi = mixed.roi
        dest = texture[roi]
        flat = (slice(12, 18), slice(14, 38))  # ROI rows/cols away from the stroke

        def detail(img):
            """Mean absolute horizontal difference: the high-frequency content."""
            return np.abs(np.diff(img[flat], axis=1)).mean()

        assert detail(mixed.values) > 0.8 * detail(dest)
        assert detail(plain) < 0.2 * detail(dest)
        # the stroke stays clearly darker than the rows just above it
        stroke = mixed.values[31 - roi[0].start:33 - roi[0].start, 14:38]
        above = mixed.values[25 - roi[0].start:27 - roi[0].start, 14:38]
        assert stroke.mean() < above.mean() - 60


def test_mixed_weight_prefers_the_stronger_gradient(rng):
    from lib import guidance as gd
    flat = np.full((32, 32, 3), 100.0)
    busy = rng.uniform(0, 255, (32, 32, 3))
    assert gd.mixed_weight(flat, busy).min() > 0.9
    assert gd.mixed_weight(busy, flat).max() < 0.1
    assert gd.mixed_weight(busy, flat, per_channel=False).shape == (32, 32, 1)


@pytest.mark.parametrize("op", ["monochrome", "blended", "color", "decolorize", "tile", "membrane"])
def test_mvc_runs_for_every_gradient_operation(rng, op):
    img = rng.uniform(0, 255, (48, 52, 3))
    mask = blob_mask((48, 52), (24, 26), (12, 14))
    kw = {"solver": "mvc"}
    if op == "monochrome":
        res = lib.monochrome_transfer(img, img, mask, **kw)
    elif op == "blended":
        res = lib.blended_clone(img, img, mask, **kw)
    elif op == "color":
        res = lib.color_change(img, mask, (1, 1, 1), **kw)
        np.testing.assert_allclose(res.image, img, atol=1e-9)
    elif op == "decolorize":
        res = lib.decolorize_background(img, mask, **kw)
    elif op == "tile":
        res = lib.seamless_tile(img, **kw)
    else:
        res = lib.membrane_fill(img, mask, **kw)
    assert res.solve_info.method == "mvc"
