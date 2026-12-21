import numpy as np
import healpy as hp
import pytest
from numba import njit

from BaryonForge.Runners import _kernels as K


@njit
def _pix2vec_many(nside, pix):
    out = np.empty((pix.size, 3))
    for i in range(pix.size): out[i, 0], out[i, 1], out[i, 2] = K.hp_pix2vec(nside, pix[i])
    return out


@njit
def _neighbours_many(nside, pix):
    out = np.empty((8, pix.size), dtype = np.int64)
    tmp = np.empty(8, dtype = np.int64)

    for i in range(pix.size):
        K.hp_neighbours(nside, pix[i], tmp)
        out[:, i] = tmp

    return out


@njit
def _corners_many(nside, pix, fast = False):
    out = np.empty((pix.size, 3, 4))
    tmp = np.empty((4, 3))

    for i in range(pix.size):
        K.hp_corners(nside, pix[i], tmp, fast)
        out[i] = tmp.T

    return out


@njit
def _interp_many(nside, v, r0, r1, r2, r3):
    p, w   = np.empty((4, v.shape[0]), dtype = np.int64), np.empty((4, v.shape[0]))
    tp, tw = np.empty(4, dtype = np.int64), np.empty(4)

    for i in range(v.shape[0]):
        K.hp_interp_tab(nside, v[i, 0], v[i, 1], v[i, 2], r0, r1, r2, r3, tp, tw)
        p[:, i], w[:, i] = tp, tw

    return p, w


def _pixels(nside, rng):
    npix = 12 * nside**2
    return np.unique(np.concatenate([rng.integers(0, npix, 20000), np.arange(min(npix, 2000)), npix - 1 - np.arange(min(npix, 2000))]))


@pytest.mark.parametrize("nside", [1, 2, 8, 64, 1024])
def test_pixel_geometry_matches_healpy(nside):
    """Pixel centres, neighbours and corners of the numba HEALPix ports equal healpy's (RING), including the polar caps."""

    pix = _pixels(nside, np.random.default_rng(1))

    assert np.array_equal(_pix2vec_many(nside, pix), np.stack(hp.pix2vec(nside, pix), axis = 1))
    assert np.array_equal(_neighbours_many(nside, pix), hp.get_all_neighbours(nside, pix))
    assert np.array_equal(_corners_many(nside, pix), np.asarray(hp.boundaries(nside, pix, step = 1)).reshape(-1, 3, 4))
    assert np.allclose(_corners_many(nside, pix, True), np.asarray(hp.boundaries(nside, pix, step = 1)).reshape(-1, 3, 4), rtol = 0, atol = 1e-15)


@pytest.mark.parametrize("nside", [1, 2, 8, 64, 1024])
def test_interpolation_weights_match_healpy(nside):
    """The bilinear interpolation pixels and weights at random directions equal healpy's (to its degree round trip), and the
    weights sum to one."""

    rng  = np.random.default_rng(2)
    v    = rng.normal(size = (20000, 3)); v /= np.linalg.norm(v, axis = 1)[:, None]
    p, w = _interp_many(nside, v, *K.hp_ring_tables(nside))

    lon, lat = hp.vec2ang(v, lonlat = True)
    ph, wh   = hp.get_interp_weights(nside, lon, lat, lonlat = True)

    assert np.array_equal(np.sort(p, axis = 0), np.sort(ph, axis = 0))
    assert np.allclose(np.sort(w, axis = 0), np.sort(wh, axis = 0), atol = 1e-8)
    assert np.allclose(w.sum(axis = 0), 1, atol = 1e-14)


@pytest.mark.parametrize("nside", [1, 4, 64, 1024])
def test_query_disc_matches_healpy(nside):
    """The pixels whose centres are within a disc (numba port) equal healpy.query_disc(inclusive = False), in the same order,
    for discs anywhere (incl. over the poles and across phi = 0) and of any size."""

    rng   = np.random.default_rng(3)
    v     = rng.normal(size = (3000, 3)); v /= np.linalg.norm(v, axis = 1)[:, None]
    v     = np.concatenate([v, [[0, 0, 1], [0, 0, -1], [1, 0, 0], [1, 1e-9, 0], [1e-6, 0, 1]]])
    v    /= np.linalg.norm(v, axis = 1)[:, None]
    radii = np.concatenate([rng.uniform(0, 0.1, 2000), rng.uniform(0.1, 1.0, 1000), [0.3] * 5]) * np.where(nside > 64, 0.05, 1)
    buf   = np.empty(12 * nside**2, dtype = np.int64)

    for i in range(v.shape[0]):
        n = K.hp_query_disc(nside, v[i, 0], v[i, 1], v[i, 2], radii[i], buf, True)
        assert np.array_equal(buf[:n], hp.query_disc(nside, v[i], radii[i], inclusive = False))


@njit
def _fast_many(x, y, o1, o2, o3, o4):
    for i in range(x.size):
        o1[i] = K._acos_c(max(min(x[i], 1.0), -1.0))
        o2[i] = K._atan2_c(y[i], x[i])
        o3[i], o4[i] = K._sincos_c(7 * x[i])


def test_inline_elementary_functions():
    """The correction's inline arccos, atan2 and sin/cos agree with numpy's to a few ulp."""

    rng  = np.random.default_rng(4)
    x, y = rng.uniform(-1, 1, 200000), rng.normal(size = 200000)
    x[:3], y[3:6] = 0.0, 0.0
    o    = [np.empty(x.size) for _ in range(4)]
    _fast_many(x, y, *o)

    assert np.allclose(o[0], np.arccos(x), rtol = 0, atol = 1e-15)
    assert np.allclose(np.angle(np.exp(1j * (o[1] - np.arctan2(y, x)))), 0, atol = 1e-15)
    assert np.allclose(o[2], np.sin(7 * x), rtol = 0, atol = 1e-15) and np.allclose(o[3], np.cos(7 * x), rtol = 0, atol = 1e-15)


def test_precompiled_signatures_are_current():
    """Every kernel signature compiled at import still matches its kernel (a stale one only delays its compilation)."""

    from BaryonForge.Runners import _chunks
    from BaryonForge.utils import Tabulate

    for module in (K, _chunks, Tabulate):
        assert module._precompile() == [], module.__name__


def test_edge_neighbours_exist():
    """The neighbours across a pixel's edges (NW, SW, SE, NE; the cross term's) always exist: only corner ones can be -1."""

    for nside in (1, 2, 4, 16, 64):
        nb = _neighbours_many(nside, np.arange(hp.nside2npix(nside)))
        assert np.all(nb[K._EDGE_NB] >= 0)
