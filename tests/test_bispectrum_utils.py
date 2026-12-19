"""Tests for the bispectrum binning and projection utilities in ``BaryonForge.utils.bispectrum``.

The discrete bin averages are compared against a brute-force enumeration of all triangles of
integer wavevectors, and the Limber projection against pyccl's ``angular_cl`` (using a third
tracer whose kernel cancels the extra 1/chi^2 of the bispectrum).

Test index:
    test_shell_sampler_is_uniform_over_modes: checks the sampler draws exactly the modes lo <= |n| < hi, uniformly.
    test_discrete_average_matches_enumeration: checks the 'discrete' average against all triangles of a small box.
    test_continuum_average: checks the 'continuum' average against simple limits and the discrete one for k >> k_f.
    test_bin_average_input_checks: checks invalid bins, methods and empty bins are rejected.
    test_angular_bispectrum_matches_angular_cl: checks the Limber conventions against pyccl's angular_cl.
"""

import numpy as np
import pyccl as ccl
import pytest

import BaryonForge as bfg
from BaryonForge.utils.bispectrum import _ShellSampler
from defaults import ccl_dict


@pytest.fixture(scope="module")
def cosmo():
    return ccl.Cosmology(**ccl_dict)


def _integer_grid(nmax):
    ax = np.arange(-nmax, nmax + 1)
    return np.stack(np.meshgrid(ax, ax, ax, indexing = 'ij'), axis = -1).reshape(-1, 3)


def _test_fn(k1, k2, k3):
    return np.stack([k1 * k2 + k3**2, 1 / (k1 * k2 * k3)])


def test_shell_sampler_is_uniform_over_modes():
    n   = _integer_grid(10)
    n2  = np.sum(n**2, axis = -1)
    rng = np.random.default_rng(0)
    for lo, hi in [(0.5, 1.5), (1, 2), (3.2, 3.9), (5, 9)]:
        exact = n[(n2 >= lo**2) & (n2 < hi**2)]
        draws = _ShellSampler(lo, hi)(rng, 300 * len(exact))
        modes, counts = np.unique(draws, axis = 0, return_counts = True)
        np.testing.assert_array_equal(modes, np.unique(exact, axis = 0))
        assert np.abs(counts.std() / counts.mean() - 1 / np.sqrt(300)) < 0.2 / np.sqrt(300)


def test_discrete_average_matches_enumeration():
    n  = _integer_grid(10)
    n2 = np.sum(n**2, axis = -1)
    L  = 2 * np.pi #So k_f = 1
    for b in [((1, 2), (1, 2), (1, 2)), ((3, 4), (3, 4), (4, 6)), ((4, 5), (4, 5), (0.5, 2))]:
        s1 = n[(n2 >= b[0][0]**2) & (n2 < b[0][1]**2)]
        s2 = n[(n2 >= b[1][0]**2) & (n2 < b[1][1]**2)]
        q3 = np.sum((s1[:, None] + s2[None, :])**2, axis = -1)
        ok = (q3 >= b[2][0]**2) & (q3 < b[2][1]**2)
        i, j = np.nonzero(ok)
        ref  = _test_fn(np.linalg.norm(s1[i], axis = -1), np.linalg.norm(s2[j], axis = -1), np.sqrt(q3[ok])).mean(axis = -1)

        B = bfg.utils.bin_averaged_bispectrum(_test_fn, *b, method = 'discrete', boxsize = L, n_samples = 200_000, seed = 1)
        np.testing.assert_allclose(B[:, 0], ref, rtol = 3e-3)

    #Several bins in one call, and reproducibility with a seed
    bins = np.array([[1, 2], [3, 4]])
    B1   = bfg.utils.bin_averaged_bispectrum(_test_fn, bins, bins, bins, method = 'discrete', boxsize = L, seed = 3)
    B2   = bfg.utils.bin_averaged_bispectrum(_test_fn, bins, bins, bins, method = 'discrete', boxsize = L, seed = 3)
    assert B1.shape == (2, 2)
    np.testing.assert_array_equal(B1, B2)


def test_continuum_average():
    #A constant is unchanged, and the mean sides of a thin equilateral bin are its center
    b = (0.1, 0.11)
    np.testing.assert_allclose(bfg.utils.bin_averaged_bispectrum(lambda k1, k2, k3 : np.ones_like(k1), b, b, b), [1], rtol = 1e-12)
    kmean = bfg.utils.bin_averaged_bispectrum(lambda k1, k2, k3 : np.stack([k1, k2, k3]), b, b, b)
    np.testing.assert_allclose(kmean, 0.105, rtol = 2e-3)

    #The quadrature converges, and agrees with the discrete average once k >> k_f
    b  = ((0.05, 0.1), (0.2, 0.3), (0.2, 0.35))
    B8 = bfg.utils.bin_averaged_bispectrum(_test_fn, *b, n_quad = 8)
    B16 = bfg.utils.bin_averaged_bispectrum(_test_fn, *b, n_quad = 16)
    Bd = bfg.utils.bin_averaged_bispectrum(_test_fn, *b, method = 'discrete', boxsize = 3000, n_samples = 200_000, seed = 2)
    np.testing.assert_allclose(B8, B16, rtol = 1e-3)
    np.testing.assert_allclose(Bd, B16, rtol = 2e-3)


def test_bin_average_input_checks():
    f = lambda k1, k2, k3 : k1
    with pytest.raises(ValueError):
        bfg.utils.bin_averaged_bispectrum(f, (0.2, 0.1), (0.1, 0.2), (0.1, 0.2))
    with pytest.raises(ValueError):
        bfg.utils.bin_averaged_bispectrum(f, (0.1, 0.2), (0.1, 0.2), (0.1, 0.2), method = 'grid')
    with pytest.raises(ValueError):
        bfg.utils.bin_averaged_bispectrum(f, (0.1, 0.2), (0.1, 0.2), (0.1, 0.2), method = 'discrete')
    with pytest.raises(ValueError):
        bfg.utils.bin_averaged_bispectrum(f, (0.1, 0.11), (0.1, 0.11), (0.5, 0.6))
    with pytest.raises(ValueError):
        bfg.utils.bin_averaged_bispectrum(f, (0.1, 0.11), (0.1, 0.11), (0.5, 0.6), method = 'discrete', boxsize = 1000, max_draws = 10**6)


def test_angular_bispectrum_matches_angular_cl(cosmo):
    #With a third tracer of kernel chi^2 and B(k1, k2, k3) = P(k1), the Limber bispectrum
    #reduces to C_ell(tracer1, tracer2) for ell1 = ell2 (and any closed ell3).
    z   = np.linspace(0, 2, 200)
    nz  = np.exp(-0.5 * ((z - 0.8) / 0.2)**2)
    WL  = ccl.WeakLensingTracer(cosmo, dndz = (z, nz))
    NC  = ccl.NumberCountsTracer(cosmo, has_rsd = False, dndz = (z, nz), bias = (z, 2 * np.ones_like(z)))
    tSZ = ccl.tSZTracer(cosmo, z_max = 3)
    chi = np.linspace(0, ccl.comoving_radial_distance(cosmo, 1/4), 2000)
    X   = ccl.Tracer()
    X.add_tracer(cosmo, kernel = (chi, chi**2))

    Bp  = lambda k1, k2, k3, a : ccl.nonlin_matter_power(cosmo, k1, a)
    ell = np.array([10., 100., 1000., 3000.])
    for t1, t2, rtol in [(WL, WL, 1e-4), (NC, NC, 1e-4), (WL, tSZ, 1e-4), (tSZ, tSZ, 2e-3)]:
        ref = ccl.angular_cl(cosmo, t1, t2, ell)
        b   = bfg.utils.angular_bispectrum(cosmo, t1, t2, X, ell, ell, 1.5 * ell, Bp)
        np.testing.assert_allclose(b, ref, rtol = rtol)

    #Order of the triangles and scalar inputs. The default chi_min depends on the smallest ell, so fix it here.
    b = bfg.utils.angular_bispectrum(cosmo, WL, WL, X, ell, ell, ell, Bp, chi_min = 1)
    np.testing.assert_allclose(bfg.utils.angular_bispectrum(cosmo, WL, WL, X, ell[::-1], ell[::-1], ell[::-1], Bp, chi_min = 1)[::-1], b, rtol = 1e-12)
    bs = bfg.utils.angular_bispectrum(cosmo, WL, WL, X, 100., 100., 100., Bp, chi_min = 1)
    assert np.ndim(bs) == 0
    np.testing.assert_allclose(bs, b[1], rtol = 1e-12)

    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum(cosmo, WL, WL, X, 10., 10., 30., Bp)
