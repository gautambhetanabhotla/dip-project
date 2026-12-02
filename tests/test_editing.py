"""Behavioural properties of the editing operations that follow from the theory."""

import numpy as np
import pytest

import lib
from lib.domain import Domain
from lib.guidance import gradient
from lib.metrics import guidance_energy

from conftest import blob_mask


@pytest.fixture
def scene(rng):
    target = rng.uniform(20, 230, (48, 64, 3))
    source = rng.uniform(20, 230, (40, 50, 3))
    mask = blob_mask((40, 50), (20, 25), (12, 16))
    return source, target, mask


def test_clone_of_target_onto_itself_is_identity(scene):
    _, target, _ = scene
    mask = blob_mask(target.shape[:2], (24, 30), (10, 14))
    out = lib.seamless_clone(target, target, mask).image
    np.testing.assert_allclose(out, target, atol=1e-9)


@pytest.mark.parametrize("solver", ["direct", "mgcg", "multigrid", "cg", "sor"])
def test_constant_and_linear_offsets_are_absorbed(rng, solver):
    """f̃ = f - g is harmonic (eq. 5): if f* - g is affine on ∂Ω, f = g + (f* - g) exactly,
    so cloning a source that differs from the target by an affine ramp returns the target."""
    target = rng.uniform(0, 255, (40, 40, 3))
    yy, xx = np.mgrid[0:40, 0:40]
    ramp = (12.0 + 0.7 * yy - 1.3 * xx)[..., None] * np.array([1.0, -0.5, 2.0])
    source = target - ramp
    mask = blob_mask((40, 40), (20, 21), (13, 11))
    out = lib.seamless_clone(source, target, mask, solver=solver,
                             solver_options={"tol": 1e-11}).image
    np.testing.assert_allclose(out, target, atol=1e-6)


def test_pixels_outside_omega_are_untouched(scene):
    source, target, mask = scene
    res = lib.seamless_clone(source, target, mask, offset=(3, 5))
    outside = ~res.mask_full
    np.testing.assert_array_equal(res.image[outside], target[outside])


def test_offset_convention(scene):
    source, target, mask = scene
    dy, dx = 4, 9
    pasted = lib.naive_paste(source, np.round(target), mask, offset=(dy, dx))
    ys, xs = np.nonzero(mask)
    np.testing.assert_array_equal(pasted[ys + dy, xs + dx], np.round(source[ys, xs]))
    res = lib.seamless_clone(source, target, mask, offset=(dy, dx))
    expected = np.zeros(target.shape[:2], bool)
    expected[ys + dy, xs + dx] = True
    np.testing.assert_array_equal(res.mask_full, expected)


def test_selection_partially_outside_destination(scene):
    source, target, mask = scene
    res = lib.seamless_clone(source, target, mask, offset=(30, 40))  # hangs off the corner
    assert res.n_unknowns < mask.sum()
    assert res.image.shape == target.shape
    with pytest.raises(ValueError):
        lib.seamless_clone(source, target, mask, offset=(500, 500))


def test_solution_minimises_the_discrete_energy(scene, rng):
    """The Poisson solution is the minimiser of eq. (6): perturbing it raises the energy."""
    source, target, mask = scene
    res = lib.seamless_clone(source, target, mask, offset=(2, 3))
    roi = res.roi
    _, g, omega = lib.align_source(source, mask, target.shape, (2, 3))
    v = gradient(g)
    best = guidance_energy(res.values, omega, v).energy
    naive = res.values.copy()
    naive[omega] = g[omega]
    assert guidance_energy(naive, omega, v).energy > best
    for _ in range(5):
        noisy = res.values.copy()
        noisy[omega] += rng.normal(0, 0.5, noisy[omega].shape)
        assert guidance_energy(noisy, omega, v).energy > best
    assert roi[0].start >= 0


def test_mixed_clone_of_identical_images_is_identity(scene):
    _, target, _ = scene
    mask = blob_mask(target.shape[:2], (20, 30), (10, 10))
    np.testing.assert_allclose(lib.mixed_clone(target, target, mask).image, target, atol=1e-9)
    soft = lib.mixed_clone(target, target, mask, soft=True)
    np.testing.assert_allclose(soft.image, target, atol=1e-9)


def test_monochrome_transfer_imports_only_luminance(scene):
    source, target, mask = scene
    mono = lib.monochrome_transfer(source, target, mask)
    grey_src = np.repeat(lib.luminance(source)[..., None], 3, axis=2)
    ref = lib.seamless_clone(grey_src, target, mask)
    np.testing.assert_allclose(mono.image, ref.image, atol=1e-9)


def test_blended_clone_weight_one_is_seamless_clone(scene):
    source, target, mask = scene
    a = lib.blended_clone(source, target, mask, weight=1.0).image
    b = lib.seamless_clone(source, target, mask).image
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_texture_flatten_extremes(rng):
    img = rng.uniform(0, 255, (30, 30, 3))
    mask = blob_mask((30, 30), (15, 15), (9, 9))
    keep_all = lib.texture_flatten(img, mask, edges=np.ones((30, 30), bool))
    np.testing.assert_allclose(keep_all.image, img, atol=1e-9)
    flat = lib.texture_flatten(img, mask, edges=np.zeros((30, 30), bool))
    membrane = lib.membrane_fill(img, mask)
    np.testing.assert_allclose(flat.image, membrane.image, atol=1e-9)


def test_membrane_is_harmonic(rng):
    img = rng.uniform(0, 255, (25, 25, 1))
    mask = blob_mask((25, 25), (12, 12), (8, 8))
    f = lib.membrane_fill(img, mask).image[..., 0]
    lap = 4 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:]
    assert np.abs(lap[mask[1:-1, 1:-1]]).max() < 1e-8


def test_texture_flatten_with_canny_on_uint8(rng):
    img = (rng.uniform(0, 255, (40, 40, 3))).astype(np.uint8)
    res = lib.texture_flatten(img, blob_mask((40, 40), (20, 20), (12, 12)))
    assert res.image.dtype == np.uint8 and res.extra["edges"].shape == res.mask.shape


def test_illumination_change_beta_zero_is_identity(rng):
    img = rng.uniform(0, 255, (30, 30, 3))
    mask = blob_mask((30, 30), (15, 15), (9, 9))
    out = lib.illumination_change(img, mask, beta=0.0).image
    np.testing.assert_allclose(out, img, atol=1e-8)


def test_illumination_change_compresses_contrast():
    img = np.full((60, 60, 3), 200.0)
    img[20:40, 20:40] = 20.0  # dark object
    mask = blob_mask((60, 60), (30, 30), (22, 22))
    out = lib.illumination_change(img, mask).image
    assert out[30, 30].mean() > 20.0 + 5  # the under-exposed object gets brighter


def test_color_change_identity_and_effect(rng):
    img = rng.uniform(50, 200, (30, 30, 3))
    mask = blob_mask((30, 30), (15, 15), (9, 9))
    np.testing.assert_allclose(lib.color_change(img, mask, (1, 1, 1)).image, img, atol=1e-9)
    factors = np.array([1.5, 0.5, 0.5])
    out = lib.color_change(img, mask, factors).image
    # f - g is harmonic inside Ω (eq. 5), with g the recoloured image
    corr = out - img * factors
    lap = (4 * corr[1:-1, 1:-1] - corr[:-2, 1:-1] - corr[2:, 1:-1]
           - corr[1:-1, :-2] - corr[1:-1, 2:])
    assert np.abs(lap[mask[1:-1, 1:-1]]).max() < 1e-8
    assert np.abs(out[15, 15] - img[15, 15]).max() > 1.0


def test_decolorize_background(rng):
    img = rng.uniform(0, 255, (30, 40, 3)).astype(np.uint8)
    mask = blob_mask((30, 40), (15, 20), (8, 8))
    res = lib.decolorize_background(img, mask)
    far = np.zeros((30, 40), bool)
    far[:, :5] = True
    out = res.image.astype(int)
    assert np.all(out[far][:, 0] == out[far][:, 1]) and np.all(out[far][:, 1] == out[far][:, 2])
    assert np.ptp(out[15, 20]) > 0 or np.ptp(img[15, 20]) == 0


def test_seamless_tile_is_periodic(rng):
    img = rng.uniform(0, 255, (33, 41, 3))
    res = lib.seamless_tile(img, solver="auto")
    assert res.solve_info.method == "dst"
    assert res.image.shape == (32, 40, 3)
    sol = res.extra["solution"]
    np.testing.assert_allclose(sol[0], sol[-1])  # north == south
    np.testing.assert_allclose(sol[:, 0], sol[:, -1])  # west == east
    direct = lib.seamless_tile(img, solver="direct")
    np.testing.assert_allclose(direct.image, res.image, atol=1e-8)


def test_seamless_tile_removes_the_seam(rng):
    yy, xx = np.mgrid[0:50, 0:60]
    img = (2.0 * yy + 1.5 * xx)[..., None] + rng.normal(0, 1, (50, 60, 1))
    tile = lib.seamless_tile(img).image
    naive_jump = np.abs(img[0] - img[-1]).mean()
    seam_jump = np.abs(tile[0] - tile[-1]).mean()  # rows that meet when tiling vertically
    inner_jump = np.abs(np.diff(tile, axis=0)).mean()
    assert seam_jump < 0.1 * naive_jump
    assert seam_jump < 3 * inner_jump


def test_seamless_tile_rect_and_validation(rng):
    img = rng.uniform(0, 255, (40, 40, 3)).astype(np.uint8)
    res = lib.seamless_tile(img, rect=(5, 6, 20, 25))
    assert res.image.shape == (19, 24, 3) and res.image.dtype == np.uint8
    with pytest.raises(ValueError):
        lib.seamless_tile(img, rect=(0, 0, 2, 10))


def test_grayscale_images_round_trip(rng):
    src = rng.uniform(0, 255, (30, 30))
    dst = rng.uniform(0, 255, (35, 35))
    mask = blob_mask((30, 30), (15, 15), (8, 8))
    res = lib.seamless_clone(src, dst, mask, offset=(2, 2))
    assert res.image.shape == (35, 35)
    assert lib.texture_flatten(dst.astype(np.uint8), blob_mask((35, 35), (17, 17), (9, 9))).image.ndim == 2


def test_timings_cover_all_stages(scene):
    source, target, mask = scene
    res = lib.seamless_clone(source, target, mask)
    assert list(res.timings) == list(lib.STAGES)
    assert res.total_time > 0


def test_domain_reuse_in_guided_interpolation(rng):
    f = rng.uniform(0, 1, (10, 10, 1))
    omega = blob_mask((10, 10), (5, 5), (3, 3))
    values, info, domain = lib.guided_interpolation(f, omega, gradient(f))
    assert isinstance(domain, Domain) and info.residual < 1e-10
    np.testing.assert_allclose(values, f, atol=1e-10)
