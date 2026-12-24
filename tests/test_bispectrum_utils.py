"""Tests for the bispectrum binning and projection utilities in ``BaryonForge.utils.bispectrum``.

The discrete bin averages are compared against a brute-force enumeration of all triangles of
integer wavevectors, and the Limber projection against pyccl's ``angular_cl`` (using a third
tracer whose kernel cancels the extra 1/chi^2 of the bispectrum). The exact (non-Limber) projection
of the tree-level bispectrum is compared against an independent derivation, in which F_2 is written
as a polynomial in k_c^2 and the powers of k_c act on the kernel through the radial Laplacian.

Test index:
    test_discrete_average_matches_enumeration: checks the 'discrete' average against all triangles of a small box.
    test_continuum_average: checks the 'continuum' average against simple limits and the discrete one for k >> k_f.
    test_angular_bispectrum_matches_angular_cl: checks the Limber conventions against pyccl's angular_cl.
    test_green_function_matches_quadrature: checks the radial Green's function used for der_bessel = -1 legs.
    test_exact_tree_matches_independent_derivation: checks the exact tree-level projection at low multipoles.
    test_exact_tree_matches_bessel_integrals: checks the same for lensing, galaxy and tSZ legs with direct Bessel integrals.
    test_exact_tree_tends_to_limber: checks the non-Limber correction is large at low ell and vanishes at high ell.
    test_angular_bispectrum_non_limber: checks l_limber (numeric and 'auto'), symmetry and input checks.
    test_non_limber_large_scale_amplitudes: checks b_lin scales the correction leg by leg, as a rescaled kernel would.
    test_wigner3j_000: checks the squared 3j symbols against sympy and the orthogonality relation.
    test_triangle_bins: checks the bin triplets close, and the ordered/unordered selections.
    test_bin_averaged_angular_bispectrum: checks the mode-weighted bin average and its sampled approximation.
    test_angular_bispectrum_cov_G: checks the Gaussian covariance against symmetry factors and a direct double sum.
    test_default_limber_grid: checks the default distances of the integrals for mixes of narrow and broad kernels.
    test_halomod_bispectrum_response: checks the response against a separate universe, and the legs with number counts.
    test_angular_bispectrum_cov_SSC: checks the super-sample covariance against pyccl's angular_cl_cov_SSC.
    test_covariance_with_baryonforge_profiles: checks all of the covariance terms for matter and pressure with WL and tSZ tracers.
"""

import itertools
import numpy as np
import pyccl as ccl
import pytest

import BaryonForge as bfg
from BaryonForge.utils.bispectrum import _FKEMBispectrum, _wigner3j_000_sq, _AngularTriplets, _BispectrumCovNG
from scipy.integrate import quad, trapezoid
from scipy.special import spherical_jn
from defaults import ccl_dict, bpar_S19


@pytest.fixture(scope="module")
def cosmo():
    return ccl.Cosmology(**ccl_dict)


def _integer_grid(nmax):
    ax = np.arange(-nmax, nmax + 1)
    return np.stack(np.meshgrid(ax, ax, ax, indexing = 'ij'), axis = -1).reshape(-1, 3)


def _test_fn(k1, k2, k3):
    return np.stack([k1 * k2 + k3**2, 1 / (k1 * k2 * k3)])


def test_discrete_average_matches_enumeration():
    n  = _integer_grid(10)
    n2 = np.sum(n**2, axis = -1)
    L  = 2 * np.pi #So k_f = 1
    for b in [((1, 2), (1, 2), (1, 2)), ((4, 5), (4, 5), (0.5, 2))]:
        s1 = n[(n2 >= b[0][0]**2) & (n2 < b[0][1]**2)]
        s2 = n[(n2 >= b[1][0]**2) & (n2 < b[1][1]**2)]
        q3 = np.sum((s1[:, None] + s2[None, :])**2, axis = -1)
        ok = (q3 >= b[2][0]**2) & (q3 < b[2][1]**2)
        i, j = np.nonzero(ok)
        ref  = _test_fn(np.linalg.norm(s1[i], axis = -1), np.linalg.norm(s2[j], axis = -1), np.sqrt(q3[ok])).mean(axis = -1)

        B = bfg.utils.bin_averaged_bispectrum(_test_fn, *b, method = 'discrete', boxsize = L, n_samples = 200_000, seed = 1)
        np.testing.assert_allclose(B[:, 0], ref, rtol = 3e-3)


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
    b_rev = bfg.utils.angular_bispectrum(cosmo, WL, WL, X, ell[::-1], ell[::-1], ell[::-1], Bp, chi_min = 1)
    np.testing.assert_allclose(b_rev[::-1], b, rtol = 1e-12)
    bs = bfg.utils.angular_bispectrum(cosmo, WL, WL, X, 100., 100., 100., Bp, chi_min = 1)
    assert np.ndim(bs) == 0
    np.testing.assert_allclose(bs, b[1], rtol = 1e-7)

    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum(cosmo, WL, WL, X, 10., 10., 30., Bp)


def _gauss_tracers(cosmo):
    chi = np.linspace(1, 6000, 20000)
    out = []
    for c0, sig in [(1500, 150), (2200, 300), (1800, 250)]:
        t = ccl.Tracer()
        t.add_tracer(cosmo, kernel = (chi, 1e-3 * np.exp(-0.5 * ((chi - c0) / sig)**2)))
        out.append(t)
    return out


def _wl_nc_tsz(cosmo):
    z = np.linspace(0, 3, 600)
    WL  = ccl.WeakLensingTracer(cosmo, dndz = (z, np.exp(-0.5 * ((z - 1) / 0.3)**2)))
    NC  = ccl.NumberCountsTracer(cosmo, has_rsd = False, dndz = (z, np.exp(-0.5 * ((z - 0.5) / 0.05)**2)), bias = (z, np.ones_like(z)))
    tSZ = ccl.tSZTracer(cosmo, z_max = 3)
    return WL, NC, tSZ


def test_green_function_matches_quadrature(cosmo):
    f = _FKEMBispectrum(cosmo, _gauss_tracers(cosmo), 'linear', 1, 2**14)
    #For w = 1/chi, the integrals are exactly x^-1 (1/ell + 1/(ell + 1)) / (2 ell + 1)
    m = (f.r > 100) & (f.r < 1000)
    for ell in [2, 50, 500]:
        np.testing.assert_allclose((f._green(1 / f.r, ell) * f.r)[m] * (2 * ell + 1), 1 / ell + 1 / (ell + 1), rtol = 1e-5)

    w = lambda c : np.exp(-0.5 * ((c - 1500) / 200)**2) / c**2
    for ell in [2, 50]:
        u = f._green(w(f.r), ell)
        for i in np.searchsorted(f.r, [800., 1500., 2200.]):
            x   = f.r[i]
            g   = lambda c : w(c) * (min(c, x) / max(c, x))**ell / max(c, x) / (2 * ell + 1)
            ref = quad(g, 300, x, limit = 500, epsrel = 1e-10)[0] + quad(g, x, 3000, limit = 500, epsrel = 1e-10)[0]
            np.testing.assert_allclose(u[i], ref, rtol = 2e-3)


def test_exact_tree_matches_independent_derivation(cosmo):
    #Independent derivation: 2 F_2 = 5/7 - 5/14 (k_a^2/k_b^2 + k_b^2/k_a^2) + 3/14 k_c^2 (k_a^-2 + k_b^-2) + 1/7 k_c^4 k_a^-2 k_b^-2,
    #and (2/pi) int dk k^(2 + 2n) j_l(kx) T_c(k) = (-L_c)^n [W_c D^2 / x^2], applied to smooth (Gaussian) kernels.
    trs = _gauss_tracers(cosmo)
    f   = _FKEMBispectrum(cosmo, trs, 'linear', 1, 2**15)
    x   = f.r

    def F(t, ell, q):
        K, _ = f._kernel(t)
        T    = f._hankel(K[0] * f.D, ell)
        return 2 / np.pi * f._hankel(f.k**(2 + q) * f.pk * T, ell, forward = False)

    def mL(y, ell):
        yt  = np.gradient(y, f.dln, edge_order = 2)
        ytt = np.gradient(yt, f.dln, edge_order = 2)
        return -(ytt + yt - ell * (ell + 1) * y) / x**2

    m = (x > 300) & (x < 5000)
    for ells in [(3, 4, 5), (5, 5, 8), (10, 12, 15)]:
        ref = 0
        for a, b, c in [(1, 2, 0), (0, 2, 1), (0, 1, 2)]:
            Fa = {q : F(trs[a], ells[a], q) for q in (-2, 0, 2)}
            Fb = {q : F(trs[b], ells[b], q) for q in (-2, 0, 2)}
            w  = f._kernel(trs[c])[0][0] * f.D**2 / x**2
            K1 = mL(w, ells[c])
            K2 = mL(K1, ells[c])
            I  = (w * (5/7 * Fa[0] * Fb[0] - 5/14 * (Fa[2] * Fb[-2] + Fa[-2] * Fb[2]))
                  + 3/14 * K1 * (Fa[-2] * Fb[0] + Fa[0] * Fb[-2]) + 1/7 * K2 * Fa[-2] * Fb[-2])
            ref = ref + trapezoid((x**3 * I)[m], dx = f.dln)
        np.testing.assert_allclose(f.exact(trs, list(ells)), ref, rtol = 1e-3)


def test_exact_tree_matches_bessel_integrals(cosmo):
    #Same expansion of F_2, but every integral is a direct sum over k and chi with j_l(k chi) from scipy. The lensing
    #kernels multiply j_l / (k chi)^2. All kernels are cut smoothly at small chi (as in the code), where the sums do not converge.
    WL, NC, tSZ = _wl_nc_tsz(cosmo)
    chi = np.arange(1., 6500, 3)
    a   = ccl.scale_factor_of_chi(cosmo, chi)
    D   = ccl.growth_factor(cosmo, a)
    k   = np.r_[np.geomspace(1e-5, 1e-3, 300)[:-1], np.arange(1e-3, 0.25, 2e-4)]
    w   = np.gradient(k) * k**2 * 2 / np.pi
    P   = ccl.linear_matter_power(cosmo, k, 1.0)
    jl  = {l : spherical_jn(l, np.outer(k, chi)) for l in (2, 3, 5, 8)}

    def leg(t, l):
        cut = (chi / max(100, (l + 0.5) / 10))**4
        W   = t.get_kernel(chi)[0] * t.get_transfer(-3., a)[0] * t.get_f_ell(np.array([l]))[0] * cut / (1 + cut)
        j   = jl[l] / np.outer(k, chi)**2 if t.get_bessel_derivative()[0] == -1 else jl[l]
        T1, T2 = [j @ (W * D**n) * 3 for n in (1, 2)]
        return ({q : (w * k**q * P * T1) @ jl[l] for q in (-2, 0, 2)},
                {q : (w * k**q * T2 * np.exp(-(k / 0.2)**8)) @ jl[l] for q in (0, 2, 4)})

    for trs in [[WL, WL, WL], [NC, NC, WL], [tSZ, WL, WL]]:
        f = _FKEMBispectrum(cosmo, trs, 'linear', 100, 2**14)
        for ells in [(2, 2, 2), (2, 3, 5), (5, 5, 8)]:
            L, ref = [leg(t, l) for t, l in zip(trs, ells)], 0
            for i, j, c in [(1, 2, 0), (0, 2, 1), (0, 1, 2)]:
                A, B, C = L[i][0], L[j][0], L[c][1]
                ref += np.sum(3 * chi**2 * (C[0] * (5/7 * A[0] * B[0] - 5/14 * (A[2] * B[-2] + A[-2] * B[2]))
                                            + 3/14 * C[2] * (A[-2] * B[0] + A[0] * B[-2]) + 1/7 * C[4] * A[-2] * B[-2]))
            np.testing.assert_allclose(f.exact(trs, list(ells)), ref, rtol = 5e-3)


def test_exact_tree_tends_to_limber(cosmo):
    WL, NC, tSZ = _wl_nc_tsz(cosmo)
    for trs in [[WL, WL, WL], [NC, NC, WL], [tSZ, WL, WL]]:
        f = _FKEMBispectrum(cosmo, trs, 'linear', 1, 2**14)
        for ells in [(3, 3, 3), (2, 4, 4)]:
            assert np.abs(f.limber(trs, list(ells)) / f.exact(trs, list(ells)) - 1) > 0.05
        for ells in [(300, 300, 300), (200, 400, 400), (150, 600, 598)]:
            np.testing.assert_allclose(f.limber(trs, list(ells)), f.exact(trs, list(ells)), rtol = 3e-3)

    #The numerical error of the Hankel transforms at small distances is not added for very different multipoles
    f = _FKEMBispectrum(cosmo, [tSZ] * 3, 'linear', 1, 2**14)
    np.testing.assert_allclose(f.limber([tSZ] * 3, [120, 1400, 1500]), f.exact([tSZ] * 3, [120, 1400, 1500]), rtol = 1e-3)


def test_angular_bispectrum_non_limber(cosmo):
    WL, NC, tSZ = _wl_nc_tsz(cosmo)
    trs = [NC, NC, WL]
    Bt  = lambda k1, k2, k3, a : bfg.utils.bispectrum_tree(cosmo, k1, k2, k3, a)
    l1, l2, l3 = np.array([2, 3, 5, 10, 20, 50]), np.array([2, 4, 5, 20, 20, 50]), np.array([2, 5, 8, 20, 30, 50])

    #For the tree-level bispectrum, the corrected result is the exact projection
    b_lim = bfg.utils.angular_bispectrum(cosmo, *trs, l1, l2, l3, Bt)
    b_nl  = bfg.utils.angular_bispectrum(cosmo, *trs, l1, l2, l3, Bt, l_limber = 1000)
    f     = _FKEMBispectrum(cosmo, trs, 'linear', 1, 2**14)
    ex    = np.array([f.exact(trs, [a, b, c]) for a, b, c in zip(l1, l2, l3)])
    np.testing.assert_allclose(b_nl, ex, rtol = 1e-3)
    assert np.abs(b_lim[0] / ex[0] - 1) > 0.3

    #Only triangles with a multipole below l_limber are corrected
    b_10 = bfg.utils.angular_bispectrum(cosmo, *trs, l1, l2, l3, Bt, l_limber = 10)
    np.testing.assert_allclose(b_10[:3], b_nl[:3], rtol = 1e-12, atol = 0)
    np.testing.assert_allclose(b_10[3:], b_lim[3:], rtol = 1e-12, atol = 0)

    #'auto' corrects in order of the smallest multipole until the correction is below limber_max_error
    ells = [np.r_[l, 80, 100, 150] for l in (l1, l2, l3)]
    b_auto, meta = bfg.utils.angular_bispectrum(cosmo, WL, WL, WL, *ells, Bt, l_limber = 'auto', return_meta = True)
    b_all = bfg.utils.angular_bispectrum(cosmo, WL, WL, WL, *ells, Bt, l_limber = 1000)
    b_wl  = bfg.utils.angular_bispectrum(cosmo, WL, WL, WL, *ells, Bt)
    done  = np.min(ells, axis = 0) <= meta['l_limber']
    assert 2 < meta['l_limber'] < 150
    np.testing.assert_allclose(b_auto[done], b_all[done], rtol = 1e-12, atol = 0)
    np.testing.assert_allclose(b_auto[~done], b_wl[~done], rtol = 1e-12, atol = 0)

    #Triangles with the same smallest multipole are all corrected, in any order
    t1, t2 = np.array([2, 2, 2, 2, 60, 80, 100, 120]), np.array([30, 10, 20, 24, 60, 80, 100, 120])
    for o in ([0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 0, 7, 6, 5, 4]):
        b_auto, meta = bfg.utils.angular_bispectrum(cosmo, WL, WL, WL, t1[o], t2[o], t2[o], Bt, l_limber = 'auto', return_meta = True)
        b_same = bfg.utils.angular_bispectrum(cosmo, WL, WL, WL, t1[o], t2[o], t2[o], Bt, l_limber = meta['l_limber'] + 1)
        np.testing.assert_allclose(b_auto, b_same, rtol = 1e-12, atol = 0)

    #The correction changes sign near ell = 16 for this narrow kernel, but it is not small beyond that
    z    = np.linspace(0, 1, 2000)
    NB   = ccl.NumberCountsTracer(cosmo, has_rsd = False, dndz = (z, np.exp(-0.5 * ((z - 0.5) / 0.01)**2)), bias = (z, np.ones_like(z)))
    ell  = np.arange(10., 40.)
    f    = lambda l : bfg.utils.angular_bispectrum(cosmo, NB, NB, NB, ell, ell, ell, Bt, l_limber = l)
    np.testing.assert_allclose(f('auto'), f(1000), rtol = 0.01)

    #Only the corrected triangles need integer multipoles
    b_auto = bfg.utils.angular_bispectrum(cosmo, WL, WL, WL, *[[2, 60, 80, 100, 300.5]] * 3, Bt, l_limber = 'auto')
    assert np.all(np.isfinite(b_auto))

    #Symmetric under a joint permutation of the tracers and multipoles
    b_perm = bfg.utils.angular_bispectrum(cosmo, trs[2], trs[0], trs[1], l3, l1, l2, Bt, l_limber = 1000)
    np.testing.assert_allclose(b_perm, b_nl, rtol = 1e-10)

    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum(cosmo, *trs, 2.5, 2., 2., Bt, l_limber = 10)
    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum(cosmo, *trs, 1., 1., 1., Bt, l_limber = 10)
    for bad in ['Auto', None, [10]]:
        with pytest.raises(ValueError, match = "l_limber must be a number or 'auto'"):
            bfg.utils.angular_bispectrum(cosmo, *trs, 2., 2., 2., Bt, l_limber = bad)
    z   = np.linspace(0, 3, 600)
    RSD = ccl.NumberCountsTracer(cosmo, has_rsd = True, dndz = (z, np.exp(-0.5 * ((z - 0.5) / 0.05)**2)), bias = (z, np.ones_like(z)))
    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum(cosmo, RSD, NC, NC, 2., 2., 2., Bt, l_limber = 10)


def test_non_limber_large_scale_amplitudes(cosmo):
    WL, NC, tSZ = _wl_nc_tsz(cosmo)
    trs = [NC, NC, WL]
    Bt  = lambda k1, k2, k3, a : bfg.utils.bispectrum_tree(cosmo, k1, k2, k3, a)
    ell = np.array([2., 4., 10.])

    #Constant amplitudes scale the correction by their product, and the result by it for B = 6 B_tree
    b_lin = [lambda a : 2.0, None, lambda a : 3.0 * np.ones_like(a)]
    b_lim = bfg.utils.angular_bispectrum(cosmo, *trs, ell, ell, ell, Bt)
    b_ref = bfg.utils.angular_bispectrum(cosmo, *trs, ell, ell, ell, Bt, l_limber = 1000)
    b_amp = bfg.utils.angular_bispectrum(cosmo, *trs, ell, ell, ell, Bt, l_limber = 1000, b_lin = b_lin)
    np.testing.assert_allclose(b_amp - b_lim, 6 * (b_ref - b_lim), rtol = 1e-10)
    b_six = bfg.utils.angular_bispectrum(cosmo, *trs, ell, ell, ell, lambda *x : 6 * Bt(*x), l_limber = 1000, b_lin = b_lin)
    np.testing.assert_allclose(b_six, 6 * b_ref, rtol = 1e-10)

    #A time-dependent amplitude is the same as a kernel multiplied by b(a(chi))
    b   = lambda a : 1 / a
    chi = np.linspace(1, NC.chi_max, 5000)
    K   = NC.get_kernel(chi)[0] * b(ccl.scale_factor_of_chi(cosmo, chi))
    NCb = ccl.Tracer()
    NCb.add_tracer(cosmo, kernel = (chi, K))
    Bb  = lambda k1, k2, k3, a : b(a)**2 * Bt(k1, k2, k3, a)
    res = bfg.utils.angular_bispectrum(cosmo, NC, NC, WL, ell, ell, ell, Bb, l_limber = 1000, b_lin = [b, b, None])
    ref = bfg.utils.angular_bispectrum(cosmo, NCb, NCb, WL, ell, ell, ell, Bt, l_limber = 1000)
    np.testing.assert_allclose(res, ref, rtol = 2e-3)

    for bad in [[b, b], [b, b, 2.0]]:
        with pytest.raises(ValueError):
            bfg.utils.angular_bispectrum(cosmo, *trs, ell, ell, ell, Bt, l_limber = 10, b_lin = bad)


def test_wigner3j_000():
    sympy = pytest.importorskip("sympy")
    from sympy.physics.wigner import wigner_3j
    for l in [(1, 1, 0), (2, 2, 2), (1, 2, 3), (3, 4, 5), (10, 12, 14), (2, 3, 4), (5, 5, 11)]:
        ref = float(wigner_3j(*l, 0, 0, 0))**2
        np.testing.assert_allclose(_wigner3j_000_sq(*l), ref, rtol = 1e-10, atol = 1e-300)

    #sum_l3 (2 l3 + 1) (l1 l2 l3; 0 0 0)^2 = 1
    for l1, l2 in [(2, 3), (10, 25), (150, 160)]:
        l3 = np.arange(0, l1 + l2 + 1)
        np.testing.assert_allclose(np.sum((2 * l3 + 1) * _wigner3j_000_sq(l1, l2, l3)), 1, rtol = 1e-10)


def test_triangle_bins():
    edges = np.array([2, 10, 20, 40, 80])
    b1, b2, b3 = bfg.utils.triangle_bins(edges)
    for b in zip(b1, b2, b3):
        lo, hi = np.array(b).T
        assert lo[0] <= lo[1] <= lo[2]
        assert all(lo[a] < hi[b] + hi[c] for a, b, c in [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
    #Brute force: bin triplets that contain a closed triangle of real sides
    count = 0
    for n in itertools.combinations_with_replacement(range(4), 3):
        x = [np.linspace(edges[i], edges[i + 1], 41)[:-1] for i in n]
        X = np.meshgrid(*x, indexing = 'ij')
        count += np.any((2 * np.maximum(np.maximum(X[0], X[1]), X[2]) <= X[0] + X[1] + X[2]))
    assert len(b1) == count

    #Multipoles: every bin triplet has an integer triangle with an even sum, and none is missed
    for ordered, edges in itertools.product((True, False), ([2, 6, 11, 17], [1, 2, 3, 4, 6])):
        m = bfg.utils.triangle_bins(edges, ordered = ordered, multipoles = True)
        c = bfg.utils.triangle_bins(edges, ordered = ordered)
        nonempty = [_AngularTriplets(c[0][i], c[1][i], c[2][i]).size > 0 for i in range(len(c[0]))]
        assert len(m[0]) == sum(nonempty) < len(c[0])

    #Round-off: bins that only touch do not contain closed triangles
    b = bfg.utils.triangle_bins(np.linspace(0.01, 0.1, 10))
    assert len(b[0]) == len(bfg.utils.triangle_bins(np.arange(1, 11))[0])
    assert np.all(bfg.utils.bin_averaged_bispectrum(lambda k1, k2, k3 : k1, *b) > 0)

    #For 10 bins per decade, 10^0.3 is just below 2, so some of the bins only have a few closed triangles in a corner
    b = bfg.utils.triangle_bins(np.geomspace(0.01, 0.1, 11))
    k = bfg.utils.bin_averaged_bispectrum(lambda k1, k2, k3 : np.stack([k1, k2, k3]), *b)
    for x, bi in zip(k, b): assert np.all((x > bi[:, 0]) & (x < bi[:, 1]))
    assert np.all(2 * k.max(axis = 0) < k.sum(axis = 0))
    f = lambda k1, k2, k3 : (k1 * k2 * k3)**-1.5
    np.testing.assert_allclose(bfg.utils.bin_averaged_bispectrum(f, *b), bfg.utils.bin_averaged_bispectrum(f, *b, n_quad = 24), rtol = 2e-3)
    with pytest.raises(ValueError):
        bfg.utils.bin_averaged_bispectrum(lambda k1, k2, k3 : k1, (1, 2), (1, 2), (4, 5))

    with pytest.raises(ValueError):
        bfg.utils.triangle_bins([10, 5, 20])


def test_bin_averaged_angular_bispectrum(monkeypatch):
    f = lambda l1, l2, l3 : np.stack([l1 * l2 + l3, np.ones_like(l1)])
    b = ((2, 6), (3, 8), (4, 9))

    #Direct enumeration of the triplets and their numbers of modes
    num = den = 0
    for l1 in range(2, 6):
        for l2 in range(3, 8):
            for l3 in range(4, 9):
                N = (2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4 * np.pi) * _wigner3j_000_sq(l1, l2, l3)
                num, den = num + N * (l1 * l2 + l3), den + N
    out = bfg.utils.bin_averaged_angular_bispectrum(f, *b)
    np.testing.assert_allclose(out[:, 0], [num / den, 1], rtol = 1e-12)

    #Sampling the triplets of a wide bin approximates the exact average
    b    = ((100, 200), (100, 200), (150, 300))
    full = bfg.utils.bin_averaged_angular_bispectrum(f, *b)
    samp = bfg.utils.bin_averaged_angular_bispectrum(f, *b, max_triplets = 20000, seed = 1)
    np.testing.assert_allclose(samp, full, rtol = 1e-2)

    #The results do not depend on the size of the blocks in which the triplets are computed
    monkeypatch.setattr(_AngularTriplets, 'SIZE', 50_000)
    np.testing.assert_allclose(bfg.utils.bin_averaged_angular_bispectrum(f, *b), full, rtol = 1e-12)
    np.testing.assert_allclose(bfg.utils.bin_averaged_angular_bispectrum(f, *b, max_triplets = 20000, seed = 1), samp, rtol = 1e-12)


def test_angular_bispectrum_cov_G():
    rng  = np.random.default_rng(0)
    ell  = np.arange(60)
    #A positive-definite 3x3 matrix of spectra for three tracers
    M    = rng.normal(size = (3, 3, ell.size))
    cls  = np.einsum('ikl,jkl->ijl', M, M) / (ell + 5)

    #Single triplets: Delta C C C / N, with Delta = 6, 2, 1 for an auto-bispectrum
    auto = np.broadcast_to(cls[0, 0], (3, 3, ell.size))
    for l, Delta in [((10, 10, 10), 6), ((10, 10, 12), 2), ((10, 12, 14), 1)]:
        N   = np.prod(2 * np.array(l) + 1) / (4 * np.pi) * _wigner3j_000_sq(*l)
        bin = [(li, li + 1) for li in l]
        cov = bfg.utils.angular_bispectrum_cov_G(auto, *bin, fsky = 0.5)
        np.testing.assert_allclose(cov[0, 0], Delta * np.prod([cls[0, 0, li] for li in l]) / N / 0.5, rtol = 1e-12)

    #Three uncorrelated tracers: only the pairing of each leg with itself contributes, even for equilateral triangles
    diag = cls * np.eye(3)[:, :, None]
    N    = 33**3 / (4 * np.pi) * _wigner3j_000_sq(16, 16, 16)
    cov  = bfg.utils.angular_bispectrum_cov_G(diag, (16, 17), (16, 17), (16, 17))
    np.testing.assert_allclose(cov[0, 0], cls[0, 0, 16] * cls[1, 1, 16] * cls[2, 2, 16] / N, rtol = 1e-12)

    #Binned covariance against a direct double sum over the triplets of the two bins. The spectra between the legs of two
    #different bispectra are not symmetric
    cls = cls * rng.uniform(0.5, 1.5, cls.shape)
    b1, b2, b3 = bfg.utils.triangle_bins([2, 6, 11, 17], ordered = False, multipoles = True)
    cov = bfg.utils.angular_bispectrum_cov_G(cls, b1, b2, b3)
    trips = [next(_AngularTriplets(b1[i], b2[i], b3[i]).blocks()) for i in range(len(b1))]
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    def reference(A, B):
        (tA, NA), (tB, NB) = A, B
        ref = 0
        for t, n in zip(tA, NA):
            for tp, n_p in zip(tB, NB):
                #Wick pairings of leg i (first) with leg s[i] (second): needs equal multipoles
                c = sum(np.prod([cls[i, s[i], t[i]] for i in range(3)]) for s in perms if all(tp[s[i]] == t[i] for i in range(3)))
                ref += n * n_p * c / n  #Cov(b_t, b_t') = Cov(B_t, B_t') / N_t for t' a permutation of t
        return ref / NA.sum() / NB.sum()

    for A, B in [(0, 0), (1, 3), (4, 9), (7, 2), (len(b1) - 1, len(b1) - 2)]:
        np.testing.assert_allclose(cov[A, B], reference(trips[A], trips[B]), rtol = 1e-12, atol = 1e-30)

    #Different bins for the second bispectrum, that partially overlap those of the first
    b = [(2, 9), (2, 8), (2, 13)]
    covAB = bfg.utils.angular_bispectrum_cov_G(cls, b1, b2, b3, l1_bins_b = b[0], l2_bins_b = b[1], l3_bins_b = b[2])
    for A in range(0, len(b1), 2):
        np.testing.assert_allclose(covAB[A, 0], reference(trips[A], next(_AngularTriplets(*b).blocks())), rtol = 1e-12)

    #Swapping the two bispectra transposes the covariance
    covT = bfg.utils.angular_bispectrum_cov_G(np.swapaxes(cls, 0, 1), b1, b2, b3)
    np.testing.assert_allclose(covT, cov.T, rtol = 1e-12)

    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum_cov_G(cls[:2], b1, b2, b3)
    with pytest.raises(ValueError):
        bfg.utils.angular_bispectrum_cov_G(cls[..., :10], b1, b2, b3)


def test_default_limber_grid(cosmo):
    #The default distances against a fine grid, for tomographic lensing (also with intrinsic alignments) and tSZ, and for lenses
    #that are much narrower than the other kernels. The triangles are computed one by one, since the grid depends on them
    z    = np.linspace(0, 3, 3000)
    n    = lambda mu, s : (z, np.exp(-0.5 * ((z - mu) / s)**2))
    one  = (z, np.ones_like(z))
    NC   = lambda mu, s, rsd = False : ccl.NumberCountsTracer(cosmo, has_rsd = rsd, dndz = n(mu, s), bias = one)
    IA   = ccl.WeakLensingTracer(cosmo, dndz = n(0.5, 0.05), ia_bias = one)
    LO   = ccl.WeakLensingTracer(cosmo, dndz = n(0.3, 0.05))
    WL   = ccl.WeakLensingTracer(cosmo, dndz = n(1, 0.3))
    tSZ  = ccl.tSZTracer(cosmo, z_max = 3)
    Bt   = lambda k1, k2, k3, a : bfg.utils.bispectrum_tree(cosmo, k1, k2, k3, a)
    fine = lambda t, n_chi : dict(chi_min = 1, chi_max = min(x.chi_max for x in t) * (1 - 1e-9), n_chi = n_chi)
    for t in ([LO, WL, tSZ], [tSZ] * 3, [IA] * 3, [NC(0.2, 0.03), WL, WL]):
        for l in ([10., 12., 14.], [2000., 2500., 3000.]):
            f = lambda **kw : bfg.utils.angular_bispectrum(cosmo, *t, *l, Bt, **kw)
            np.testing.assert_allclose(f(n_chi = 64), f(**fine(t, 1501)), rtol = 5e-3)

    #A kernel with sharp edges
    chi = np.linspace(700, 900, 50)
    T   = ccl.Tracer()
    T.add_tracer(cosmo, kernel = (chi, np.ones(chi.size)))
    f   = lambda **kw : bfg.utils.angular_bispectrum(cosmo, T, WL, WL, 100., 120., 140., Bt, **kw)
    np.testing.assert_allclose(f(n_chi = 33), f(chi_min = 700.0001, chi_max = 899.9999, n_chi = 501), rtol = 1e-3)

    #Tracers without a radial kernel are not supported
    T = ccl.Tracer()
    T.add_tracer(cosmo)
    with pytest.raises(ValueError, match = 'radial kernel'):
        bfg.utils.angular_bispectrum(cosmo, T, WL, WL, 100., 100., 100., Bt, chi_min = 10, chi_max = 1000)

    #Redshift-space distortions are not supported
    with pytest.raises(ValueError, match = 'has_rsd'):
        bfg.utils.angular_bispectrum(cosmo, NC(0.5, 0.05, True), WL, WL, 100., 100., 100., Bt)


class _PressureLike(ccl.halos.HaloProfileNFW):
    #Weighted towards massive halos, so that its spectra are very different from those of matter
    def _fourier_analytic(self, cosmo, k, M, a):
        return super()._fourier_analytic(cosmo, k, M, a) * np.reshape((np.atleast_1d(M) / 1e14)**(2/3), np.shape(M) + (1,) * np.ndim(k))


@pytest.fixture(scope="module")
def two_fields(cosmo):
    #Matter and pressure profiles, with overlapping broad kernels
    mdef = ccl.halos.MassDef200c
    hmc  = ccl.halos.HMCalculator(mass_function = 'Tinker08', halo_bias = 'Tinker10', mass_def = mdef, nM = 32)
    con  = ccl.halos.ConcentrationDuffy08(mass_def = mdef)
    m    = ccl.halos.HaloProfileNFW(mass_def = mdef, concentration = con, fourier_analytic = True)
    y    = _PressureLike(mass_def = mdef, concentration = ccl.halos.ConcentrationConstant(2.5, mass_def = mdef), fourier_analytic = True)
    chi  = np.linspace(400, 1600, 500)
    T    = []
    for mu in (800, 1100):
        t = ccl.Tracer()
        t.add_tracer(cosmo, kernel = (chi, np.exp(-0.5 * ((chi - mu) / 150)**2)))
        T.append(t)
    return hmc, T, [m, y]


def test_halomod_bispectrum_response(cosmo, two_fields):
    hmc, _, p = two_fields
    k   = np.array([[0.002, 0.003, 0.0035], [0.1, 0.2, 0.25], [0.5, 0.6, 1.0], [0.05, 2.0, 2.0]]).T
    R   = lambda *a, **kw : bfg.utils.halomod_bispectrum_response(cosmo, hmc, *a, **kw)

    #Matter on large scales: response of the tree-level bispectrum in a separate universe, B -> (1 + d) B(k (1 - d/3)) with
    #a linear growth factor that is larger by 13/21 d
    d    = 1e-3
    tree = lambda s : (1 + s * d) * (1 + 13/21 * s * d)**4 * bfg.utils.bispectrum_tree(cosmo, *(k[:, 0] * (1 - s * d / 3)), 0.7)
    full = R(*k[:, 0], 0.7, p[0])
    B1h2h = bfg.utils.halomod_bispectrum(cosmo, hmc, *k[:, 0], 0.7, p[0], get_3h = False)
    np.testing.assert_allclose(full, (tree(1) - tree(-1)) / (2 * d), rtol = 0.01, atol = 5 * B1h2h)

    #Permuting the legs together with their profiles, and vectorization
    a   = np.array([0.5, 0.9])
    b2  = bfg.utils.HaloBias2Lazeyras16(hmc.halo_bias)
    out = R(*k, a, p[0], prof2 = p[1], prof3 = p[0], halo_bias_2 = b2)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out, R(k[1], k[2], k[0], a, p[1], prof2 = p[0], prof3 = p[0], halo_bias_2 = b2), rtol = 1e-10)
    np.testing.assert_allclose(out[1, 2], R(*k[:, 2], 0.9, p[0], prof2 = p[1], prof3 = p[0], halo_bias_2 = b2), rtol = 1e-3)

    #All of the terms, from the halo model bispectrum of a separate universe with overdensity e: the bias weights change as
    #n -> n (1 + e b1) and n b1 -> n (b1 + e b2), and the matter spectra as above
    hmc._get_ingredients(cosmo, 0.7, get_bf = True)
    M, bb2 = hmc._mass, b2(cosmo, hmc._mass, 0.7)
    mb2f0  = -hmc._integrator(hmc._mf * bb2 * M, hmc._lmass) / M[0]
    for q in (k[:, 1], k[:, 2]):
        u = [p[i].fourier(cosmo, q, M, 0.7)[:, n] / p[i].get_normalization(cosmo, 0.7, hmc = hmc) for n, i in enumerate((0, 1, 0))]
        for second in (True, False):
            B = []
            for e in (1e-3, -1e-3):
                I0  = lambda x : hmc._integrate_over_mf(x) + e * hmc._integrate_over_mbf(x)
                I1  = lambda x : hmc._integrate_over_mbf(x) + second * e * (hmc._integrator(hmc._mf * bb2 * x, hmc._lmass) + mb2f0 * x[0])
                qe  = q * (1 - e / 3)
                Pe  = (1 + e) * (1 + 13/21 * e)**2 * cosmo.linear_matter_power(qe, 0.7)
                Bte = (1 + e) * (1 + 13/21 * e)**4 * bfg.utils.bispectrum_tree(cosmo, *qe, 0.7)
                B.append(I0(u[0] * u[1] * u[2]) + sum(Pe[i] * I1(u[i]) * I1(u[(i + 1) % 3] * u[(i + 2) % 3]) for i in range(3))
                         + Bte * I1(u[0]) * I1(u[1]) * I1(u[2]))
            out = R(*q, 0.7, p[0], prof2 = p[1], prof3 = p[0], halo_bias_2 = b2 if second else None)
            np.testing.assert_allclose(out, (B[0] - B[1]) / 2e-3, rtol = 1e-3)

    #Number counts are relative to the mean of the survey, so their large-scale bias times B is subtracted
    class Counts(ccl.halos.HaloProfileNFW):
        is_number_counts = True
    c = Counts(mass_def = hmc.mass_def, concentration = p[0].concentration, fourier_analytic = True)
    B = bfg.utils.halomod_bispectrum(cosmo, hmc, *k, 0.7, p[0])
    b = ccl.halos.halomod_bias_1pt(cosmo, hmc, np.array([1e-4, 1e-2, 1e2]), 0.7, p[0])[1]
    np.testing.assert_allclose(R(*k, 0.7, c, prof2 = p[0], prof3 = p[0]), R(*k, 0.7, p[0]) - b * B, rtol = 1e-10)


def test_angular_bispectrum_cov_SSC(cosmo, two_fields):
    #With a third leg that does not depend on k and has a kernel chi^2, the bispectrum is a power spectrum, and the
    #covariance is the one of pyccl
    a     = np.linspace(0.3, 1, 40)
    lk    = np.linspace(np.log(1e-4), np.log(50), 300)
    resp  = lambda k, a : a * k / (0.02 + k**2)
    chi   = np.linspace(400, 1600, 2000)
    W     = np.exp(-0.5 * ((chi - 1000) / 150)**2)
    T, T3 = ccl.Tracer(), ccl.Tracer()
    T.add_tracer(cosmo, kernel = (chi, W))
    T3.add_tracer(cosmo, kernel = (chi, chi**2))
    tk    = ccl.Tk3D(a_arr = a, lk_arr = lk, pk1_arr = np.array([resp(np.exp(lk), x) for x in a]), is_logt = False)
    ell   = np.array([40, 100, 300])
    s2B   = (a, ccl.sigma2_B_disc(cosmo, a_arr = a, fsky = 0.2))
    ref   = ccl.angular_cl_cov_SSC(cosmo, T, T, ell = ell, t_of_kk_a = tk, sigma2_B = s2B)
    bins  = [np.stack([l, l + 1], axis = 1) for l in (ell, ell, np.full(3, 2))]
    f     = lambda **kw : bfg.utils.angular_bispectrum_cov_SSC(cosmo, [T, T, T3], *bins, lambda k1, k2, k3, a : resp(k1, a), **kw)
    cov   = f(fsky = 0.2)
    np.testing.assert_allclose(cov, ref, rtol = 3e-3)

    ref   = ccl.angular_cl_cov_SSC(cosmo, T, T, ell = ell, t_of_kk_a = tk, sigma2_B = (a, ccl.sigma2_B_disc(cosmo, a_arr = a, fsky = 0.05)))
    np.testing.assert_allclose(f(fsky = 0.05), ref, rtol = 3e-3)

    #A given sigma2_B, and a second bispectrum with other fields
    np.testing.assert_allclose(f(sigma2_B = s2B), cov, rtol = 3e-3)
    np.testing.assert_allclose(f(fsky = 0.2, tracers_b = [T3, T, T], db_of_k_a_b = lambda k1, k2, k3, a : 2 * resp(k3, a),
                                 l1_bins_b = bins[2], l3_bins_b = bins[0]), 2 * cov, rtol = 1e-10)
    with pytest.raises(ValueError):
        f(sigma2_B = (a[-3:], np.ones(3)))


def test_covariance_with_baryonforge_profiles(cosmo, monkeypatch):
    #A run of the three covariances as they would be used: BaryonForge profiles that extend past R200c, a mix of fields and
    #tracers, damped large-scale terms, and bins that share one, several or no multipoles
    par  = {**bpar_S19, 'r_steps' : 64}
    DMO  = bfg.Profiles.Schneider19.DarkMatter(**par)
    DMB  = bfg.Profiles.Schneider19.DarkMatterBaryon(twohalo = bfg.Profiles.misc.Zeros(), **par)
    PRS  = bfg.Profiles.ElectronPressure(gas = bfg.Profiles.Schneider19.Gas(**par), darkmatterbaryon = DMB, **par)
    PRS  = bfg.Profiles.misc.ComovingToPhysical(PRS * 6.24e11, factor = -6)    #Physical pressure in eV/cm^3 for the tSZ tracer
    for q in (DMO, PRS): q.update_precision_fftlog(padding_lo_fftlog = 1e-8, padding_hi_fftlog = 1e8, n_per_decade = 200)
    Mtot = bfg.Profiles.misc.Mdelta_to_Mtot(DMO, r_min = 1e-6, r_max = 1e2, N_int = 200)
    hmc  = bfg.utils.FlexibleHMCalculator(mass_function = 'Tinker08', halo_bias = 'Tinker10', halo_m_to_mtot = Mtot,
                                          mass_def = ccl.halos.massdef.MassDef200c, log10M_min = 11, log10M_max = 16, nM = 24)
    m, y = bfg.utils.CachedProfile(DMO / ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)), bfg.utils.CachedProfile(PRS)
    WL, _, tSZ = _wl_nc_tsz(cosmo)
    trs, profs = [WL, WL, tSZ], [m, m, y]

    #Spectra of the order of the halo model ones, for a positive-definite Gaussian covariance
    ell   = np.arange(1, 121)
    kw    = dict(chi_min = 300, chi_max = 3000, n_chi = 6)
    Pk    = {}
    for i, j in itertools.combinations_with_replacement(range(2), 2):
        k, a = np.geomspace(1e-4, 1e2, 200), np.linspace(0.3, 1, 8)
        P    = ccl.halos.halomod_Pk2D(cosmo, hmc, [m, y][i], prof2 = [m, y][j], lk_arr = np.log(k), a_arr = a)
        Pk[i, j] = Pk[j, i] = ccl.angular_cl(cosmo, [WL, tSZ][i], [WL, tSZ][j], ell, p_of_k_a = P)
    cls   = np.array([[np.r_[0, Pk[i // 2, j // 2]] for j in range(3)] for i in range(3)])

    bins  = bfg.utils.triangle_bins([20, 40, 100], ordered = False, multipoles = True)
    G     = bfg.utils.angular_bispectrum_cov_G(cls, *bins, fsky = 0.3)
    NG    = [bfg.utils.angular_bispectrum_cov_NG(cosmo, hmc, trs, profs, cls, *bins, fsky = 0.3,
                                                 max_triplets = 100, max_triplets_mixed = 30,
                                                 suppress_1h = lambda a : 0.03, suppress_2h = lambda a : 0.03,
                                                 **{f'get_{y}' : x == y for y in ('BB', 'CT', 'P6')}, **kw) for x in ('BB', 'CT', 'P6')]
    dB    = lambda k1, k2, k3, a : bfg.utils.halomod_bispectrum_response(cosmo, hmc, k1, k2, k3, a, m, prof2 = m, prof3 = y)
    SSC   = bfg.utils.angular_bispectrum_cov_SSC(cosmo, trs, *bins, dB, fsky = 0.3, max_triplets = 50, **kw)

    n = bins[0].shape[0]
    for C in (G, *NG, SSC):
        assert C.shape == (n, n) and np.all(np.isfinite(C)) and np.all(np.diag(C) > 0)
        np.testing.assert_allclose(C, C.T, rtol = 1e-10)
    #The first two legs have the same field, so exchanging them only repeats some of the bins. The covariance of the rest
    #should be positive-definite
    keep  = bins[0][:, 0] <= bins[1][:, 0]
    total = (G + sum(NG) + SSC)[np.ix_(keep, keep)]
    s     = np.sqrt(np.diag(total))
    assert np.linalg.eigvalsh(total / np.outer(s, s)).min() > 0

    #Values saved when the terms were validated against direct calculations and simulations, to catch unintended changes
    saved = [[4.17860e-36, 2.13796e-37, 0.00000e+00],
             [3.11636e-38, 2.79790e-39, 1.83670e-38],
             [2.39452e-37, 1.83623e-38, 1.38797e-38],
             [4.57860e-38, 9.50048e-39, 2.07066e-38],
             [1.13322e-39, 2.72559e-40, 5.55380e-40]]
    for C, ref in zip((G, *NG, SSC), saved):
        np.testing.assert_allclose([C[1, 1], C[-2, -2], C[1, -2]], ref, rtol = 5e-3)

    #The distances, and the bins of the six-point terms, are split if the profiles take too much memory
    f = lambda : bfg.utils.angular_bispectrum_cov_NG(cosmo, hmc, trs, profs, cls, *bins, get_BB = False,
                                                     max_triplets = 20, max_triplets_mixed = 10, **kw)
    C = f()
    monkeypatch.setattr(_BispectrumCovNG, 'SIZE_LEGS', 1)
    monkeypatch.setattr(_BispectrumCovNG, 'N_BINS', 3)
    np.testing.assert_allclose(f(), C, rtol = 1e-10)
