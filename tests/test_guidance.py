import numpy as np

from lib import guidance as gd


def test_divergence_is_minus_sum_of_vpq(rng):
    """Σ_{q∈N_p} v_pq = -div v (p) with v_pq = g_p - g_q."""
    g = rng.uniform(0, 1, (9, 11, 2))
    div = gd.gradient(g).divergence()
    h, w, _ = g.shape
    for y in range(h):
        for x in range(w):
            total = 0.0
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                if 0 <= y + dy < h and 0 <= x + dx < w:
                    total = total + g[y, x] - g[y + dy, x + dx]
            np.testing.assert_allclose(total, -div[y, x], atol=1e-12)


def test_mixed_gradients_pick_the_stronger(rng):
    f = rng.uniform(0, 255, (8, 8, 3))
    g = rng.uniform(0, 255, (8, 8, 3))
    v = gd.mixed_gradients(f, g)
    df, dg = gd.gradient(f), gd.gradient(g)
    np.testing.assert_array_equal(np.abs(v.vx), np.maximum(np.abs(df.vx), np.abs(dg.vx)))
    np.testing.assert_array_equal(np.abs(v.vy), np.maximum(np.abs(df.vy), np.abs(dg.vy)))
    joint = gd.mixed_gradients(f, g, per_channel=False)
    # the joint selection takes all channels of an edge from the same image
    from_f = np.all(joint.vx == df.vx, axis=-1)
    from_g = np.all(joint.vx == dg.vx, axis=-1)
    assert np.all(from_f | from_g)


def test_soft_mixed_gradients_interpolate_average_and_hard_choice(rng):
    f = rng.uniform(0, 255, (8, 9, 3))
    g = rng.uniform(0, 255, (8, 9, 3))
    df, dg = gd.gradient(f), gd.gradient(g)
    # k = 1: weights proportional to the magnitudes, edge by edge
    v = gd.soft_mixed_gradients(f, g, sharpness=1.0)
    w = np.abs(dg.vx) / (np.abs(dg.vx) + np.abs(df.vx))
    np.testing.assert_allclose(v.vx, w * dg.vx + (1 - w) * df.vx)
    # k = 0: the plain average; large k: the hard choice of eq. (13)
    avg = gd.blended_gradients(f, g, 0.5)
    np.testing.assert_allclose(gd.soft_mixed_gradients(f, g, sharpness=0.0).vy, avg.vy)
    # (compared where one magnitude clearly wins; large k must not underflow to 0 / 0)
    hard = gd.mixed_gradients(f, g)
    sharp = gd.soft_mixed_gradients(f, g, sharpness=2000.0)
    for a, b, h, v in ((df.vx, dg.vx, hard.vx, sharp.vx), (df.vy, dg.vy, hard.vy, sharp.vy)):
        clear = np.abs(np.log(np.abs(a) / np.abs(b))) > np.log(1.05)
        assert clear.mean() > 0.8
        np.testing.assert_allclose(v[clear], h[clear], atol=1e-6)
    # the joint weight is shared by the channels of an edge
    joint = gd.soft_mixed_gradients(f, g, per_channel=False)
    assert joint.vx.shape == df.vx.shape


def test_blended_gradients_are_linear(rng):
    f = rng.uniform(0, 1, (6, 7, 1))
    g = rng.uniform(0, 1, (6, 7, 1))
    v = gd.blended_gradients(f, g, 0.25)
    np.testing.assert_allclose(v.vx, gd.gradient(0.25 * g + 0.75 * f).vx)


def test_sparse_gradients_extremes(rng):
    f = rng.uniform(0, 255, (10, 12, 3))
    full = gd.sparse_gradients(f, np.ones((10, 12), bool))
    np.testing.assert_array_equal(full.vx, gd.gradient(f).vx)
    none = gd.sparse_gradients(f, np.zeros((10, 12), bool))
    assert not none.vx.any() and not none.vy.any()


def test_sparse_gradients_keep_edges_touching_edge_pixels():
    f = np.zeros((3, 4, 1))
    edges = np.zeros((3, 4), bool)
    edges[1, 2] = True
    f[:, 2:] = 10.0
    v = gd.sparse_gradients(f, edges)
    assert v.vx[1, 1, 0] == 10.0  # edge (1,1)-(1,2) touches the edge pixel
    assert v.vx[0, 1, 0] == 0.0  # same jump, but no edge pixel on this row


def test_compressed_gradients_with_beta_zero_is_identity(rng):
    L = np.log(rng.uniform(1, 255, (12, 12, 3)))
    v, _ = gd.compressed_gradients(L, np.ones((12, 12), bool), 0.2, 0.0)
    np.testing.assert_allclose(v.vx, gd.gradient(L).vx)


def test_compressed_gradients_attenuate_large_and_amplify_small():
    L = np.zeros((5, 40, 1))
    L[:, 20:] = 5.0  # one large jump
    L[:, :20] += np.linspace(0, 0.01, 20)[None, :, None]  # tiny ramp
    v, alpha = gd.compressed_gradients(L, np.ones((5, 40), bool), 0.2, 0.2)
    g = gd.gradient(L)
    assert abs(v.vx[2, 19, 0]) < abs(g.vx[2, 19, 0])  # large gradient attenuated
    assert abs(v.vx[2, 5, 0]) > abs(g.vx[2, 5, 0])  # small gradient amplified
    assert alpha.shape == (1,)


def test_edge_gradient_norm_on_ramp():
    ramp = np.add.outer(np.arange(6.0), 2 * np.arange(7.0))[..., None]  # f = y + 2x
    nx, ny = gd.edge_gradient_norm(gd.gradient(ramp))
    # away from the border the transverse average is exact
    np.testing.assert_allclose(nx[2:-2, 1:-1], np.sqrt(5.0))
    np.testing.assert_allclose(ny[1:-1, 2:-2], np.sqrt(5.0))


def test_edge_map_finds_a_step():
    img = np.zeros((20, 20), np.uint8)
    img[:, 10:] = 200
    e = gd.edge_map(img, 50, 100)
    assert e[:, 9:11].any() and not e[:, :5].any()
