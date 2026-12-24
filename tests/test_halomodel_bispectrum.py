"""Tests for the halo-model bispectrum utilities in ``BaryonForge.utils.halomodel``.

The halo-model checks use CCL's NFW profile (a ``HaloProfileMatter``, so it is normalized
by the mean matter density) and small mass grids. The BiHalofit port is compared against
numbers from the authors' reference C code (bihalofit.c, Mar 2020 version), run for the
``defaults.ccl_dict`` cosmology with a CCL linear P(k) table.

Test index:
    test_tree_bispectrum_equilateral_and_symmetric: checks B_tree = (12/7) P^2 for equilateral triangles and k-permutation symmetry.
    test_triangle_validation: checks unclosed triangles and non-positive k are rejected.
    test_output_shapes_follow_pyccl_conventions: checks (N_a, N_tri) outputs and squeezing of scalar inputs.
    test_one_halo_matches_direct_integral: checks B_1h against a direct mass integral of u(k1) u(k2) u(k3).
    test_two_halo_matches_pyccl_integrals: checks B_2h against pyccl's I_1_1 and I_1_2(diag=False).
    test_generic_triangles_match_pyccl_integrals: checks B_2h and B_3h for non-equilateral triangles against pyccl integrals.
    test_bispectrum_is_symmetric_under_leg_permutations: checks auto and cross bispectra under (profile, k) permutations.
    test_three_halo_reaches_tree_level_on_large_scales: checks B_3h / B_tree -> 1 at low k with CCL and BaryonForge profiles.
    test_squeezed_limit_matches_ssc_response: checks <B(k, k', q -> 0)>_mu / P(q) against pyccl's SSC response dP/d delta_b.
    test_second_order_bias_counterterm: checks the b2 term vanishes at low k and the Lazeyras+16 polynomial.
    test_large_scale_damping: checks suppress_1h / suppress_2h damp only the intended (large-scale) pieces.
    test_result_independent_of_other_triangles: checks a low-k-only call matches the same triangle in a wide call.
    test_low_mem_batches_match: checks the bispectrum and its response do not depend on the batches of triangles.
    test_large_scale_bias: checks the large-scale amplitude is 1 for matter and matches pyccl's I_1_1 for pressure.
    test_calculator_follows_parameter_updates: checks a reused FlexibleHMCalculator after set_parameter on its profile.
    test_smooth_transition: checks the HMCode-style alpha(a) smoothing of the 1h/2h/3h terms and its input checks.
    test_bihalofit_matches_reference_code: checks the BiHalofit port against the C reference (z = 0, 1).
    test_bihalofit_approaches_tree_level: checks BiHalofit is close to tree level on large scales.
"""

import itertools
import numpy as np
import pyccl as ccl
import pytest

import BaryonForge as bfg
from defaults import ccl_dict, bpar_S19, bpar_S25


@pytest.fixture(scope="module")
def cosmo():
    return ccl.Cosmology(**ccl_dict)


@pytest.fixture(scope="module")
def hmc():
    return ccl.halos.HMCalculator(mass_function = 'Tinker08', halo_bias = 'Tinker10',
                                  mass_def = ccl.halos.massdef.MassDef200c,
                                  log10M_min = 9, log10M_max = 16, nM = 64)


def _terms(cosmo, hmc, k1, k2, k3, a, prof, suppress_1h = None, suppress_2h = None, **kwargs):
    #The separate 1h/2h/3h terms, obtained with the get_* flags as in pyccl
    hb = bfg.utils.halomod_bispectrum
    return {'1h' : hb(cosmo, hmc, k1, k2, k3, a, prof, get_2h = False, get_3h = False, suppress_1h = suppress_1h, **kwargs),
            '2h' : hb(cosmo, hmc, k1, k2, k3, a, prof, get_1h = False, get_3h = False, suppress_2h = suppress_2h, **kwargs),
            '3h' : hb(cosmo, hmc, k1, k2, k3, a, prof, get_1h = False, get_2h = False, **kwargs)}


def _nfw(concentration = 'Duffy08'):
    mdef = ccl.halos.massdef.MassDef200c
    cM   = ccl.halos.Concentration.from_name(concentration)(mass_def = mdef)
    return ccl.halos.HaloProfileNFW(mass_def = mdef, concentration = cM, fourier_analytic = True)


def test_tree_bispectrum_equilateral_and_symmetric(cosmo):
    k  = np.geomspace(1e-3, 1, 10)
    P  = ccl.linear_matter_power(cosmo, k, 1.0)
    np.testing.assert_allclose(bfg.utils.bispectrum_tree(cosmo, k, k, k, 1.0), 12/7 * P**2, rtol = 1e-12)

    k1, k2, k3 = np.array([0.1, 0.3]), np.array([0.15, 0.25]), np.array([0.2, 0.1])
    B = bfg.utils.bispectrum_tree(cosmo, k1, k2, k3, 1.0)
    np.testing.assert_allclose(bfg.utils.bispectrum_tree(cosmo, k3, k1, k2, 1.0), B, rtol = 1e-12)
    np.testing.assert_allclose(bfg.utils.bispectrum_tree(cosmo, k2, k1, k3, 1.0), B, rtol = 1e-12)


def test_triangle_validation(cosmo, hmc):
    with pytest.raises(ValueError):
        bfg.utils.bispectrum_tree(cosmo, 0.1, 0.1, 0.3, 1.0)
    with pytest.raises(ValueError):
        bfg.utils.halomod_bispectrum(cosmo, hmc, 0.0, 0.1, 0.1, 1.0, _nfw())
    #Folded (collinear) triangles are allowed
    assert np.isfinite(bfg.utils.bispectrum_tree(cosmo, 0.1, 0.1, 0.2, 1.0))


def test_output_shapes_follow_pyccl_conventions(cosmo, hmc):
    prof = _nfw()
    k    = np.array([0.1, 0.5, 1.0])
    assert bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof).shape == (3,)
    assert bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, [0.5, 1.0], prof).shape == (2, 3)
    assert np.ndim(bfg.utils.halomod_bispectrum(cosmo, hmc, 0.1, 0.1, 0.1, 1.0, prof)) == 0
    #A scalar side broadcasts against array sides
    assert bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, 0.05, 1.0, prof).shape == (3,)

    terms = _terms(cosmo, hmc, k, k, k, 1.0, prof)
    total = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof)
    np.testing.assert_allclose(terms['1h'] + terms['2h'] + terms['3h'], total, rtol = 1e-12)

    for f in [bfg.utils.bispectrum_tree, bfg.utils.bispectrum_bihalofit]:
        assert f(cosmo, k, k, k, [0.5, 1.0]).shape == (2, 3)
        assert np.ndim(f(cosmo, 0.1, 0.1, 0.1, 1.0)) == 0


def test_one_halo_matches_direct_integral(cosmo, hmc):
    prof = _nfw()
    a    = 0.8
    k1, k2, k3 = np.array([0.1, 1.0, 3.0]), np.array([0.2, 1.0, 2.0]), np.array([0.25, 1.5, 4.0])

    B1h  = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k2, k3, a, prof, get_2h = False, get_3h = False)

    hmc._get_ingredients(cosmo, a, get_bf = False)
    rho  = prof.get_normalization(cosmo, a, hmc = hmc)
    u    = [prof.fourier(cosmo, k, hmc._mass, a).T / rho for k in (k1, k2, k3)]
    ref  = hmc._integrator(hmc._mf * u[0] * u[1] * u[2], hmc._lmass) + hmc._mf0 * (u[0] * u[1] * u[2])[:, 0]
    np.testing.assert_allclose(B1h, ref, rtol = 1e-10)


def test_two_halo_matches_pyccl_integrals(cosmo, hmc):
    prof = _nfw()
    a    = 1.0
    k    = np.array([0.05, 0.2, 1.0])

    #Equilateral triangles: B_2h = 3 P(k) I_1_1(k) I_1_2(k, k)
    B2h  = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, a, prof, get_1h = False, get_3h = False)
    rho  = prof.get_normalization(cosmo, a, hmc = hmc)
    i11  = hmc.I_1_1(cosmo, k, a, prof) / rho
    i12  = hmc.I_1_2(cosmo, k, a, prof, prof_2pt = ccl.halos.Profile2pt(), diag = False) / rho**2
    ref  = 3 * ccl.linear_matter_power(cosmo, k, a) * i11 * np.diag(i12)
    np.testing.assert_allclose(B2h, ref, rtol = 1e-8)


def test_generic_triangles_match_pyccl_integrals(cosmo, hmc):
    prof = _nfw()
    a    = 0.7
    kv   = np.array([0.05, 0.3, 1.2, 2.0])
    #All closed triangles that can be made from these sides
    idx  = [(i, j, l) for i in range(4) for j in range(4) for l in range(4)
            if 2 * max(kv[i], kv[j], kv[l]) <= kv[i] + kv[j] + kv[l]]
    i1, i2, i3 = np.array(idx).T

    rho  = prof.get_normalization(cosmo, a, hmc = hmc)
    P    = ccl.linear_matter_power(cosmo, kv, a)
    i11  = hmc.I_1_1(cosmo, kv, a, prof) / rho
    i12  = hmc.I_1_2(cosmo, kv, a, prof, prof_2pt = ccl.halos.Profile2pt(), diag = False) / rho**2

    T    = _terms(cosmo, hmc, kv[i1], kv[i2], kv[i3], a, prof)
    B2h  = P[i1] * i11[i1] * i12[i2, i3] + P[i2] * i11[i2] * i12[i1, i3] + P[i3] * i11[i3] * i12[i1, i2]
    B3h  = i11[i1] * i11[i2] * i11[i3] * bfg.utils.bispectrum_tree(cosmo, kv[i1], kv[i2], kv[i3], a)
    np.testing.assert_allclose(T['2h'], B2h, rtol = 1e-8)
    np.testing.assert_allclose(T['3h'], B3h, rtol = 1e-8)


def test_bispectrum_is_symmetric_under_leg_permutations(cosmo, hmc):
    pa, pb, pc = _nfw('Duffy08'), _nfw('Bhattacharya13'), _nfw('Diemer15')
    k1, k2, k3 = np.array([0.1, 0.6, 2.0]), np.array([0.15, 1.0, 3.0]), np.array([0.2, 0.9, 4.0])
    kw = dict(halo_bias_2 = bfg.utils.HaloBias2Lazeyras16(hmc.halo_bias))

    B  = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k2, k3, 1.0, pa, **kw)
    np.testing.assert_allclose(bfg.utils.halomod_bispectrum(cosmo, hmc, k2, k3, k1, 1.0, pa, **kw), B, rtol = 1e-8)

    B  = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k2, k3, 1.0, pa, prof2 = pb, prof3 = pc, **kw)
    Bp = bfg.utils.halomod_bispectrum(cosmo, hmc, k2, k3, k1, 1.0, pb, prof2 = pc, prof3 = pa, **kw)
    np.testing.assert_allclose(Bp, B, rtol = 1e-8)


def test_three_halo_reaches_tree_level_on_large_scales(cosmo, hmc):
    k  = np.array([1e-3, 2e-3])
    Bt = bfg.utils.bispectrum_tree(cosmo, k, k, k, 1.0)

    B3h = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, _nfw(), get_1h = False, get_2h = False)
    np.testing.assert_allclose(B3h / Bt, 1, rtol = 2e-3)

    #A BaryonForge profile that is not truncated at R200c needs the FlexibleHMCalculator
    par  = {**bpar_S19, 'r_steps' : 64}
    DMO  = bfg.Profiles.Schneider19.DarkMatter(**par)
    #CCL's FFTLog builds its radial grid from the padded k range, so pad widely for low-k only queries.
    #The default n_per_decade = 100 overestimates u(k -> 0) of this profile by ~2%, so sample more finely.
    DMO.update_precision_fftlog(padding_lo_fftlog = 1e-8, padding_hi_fftlog = 1e8, n_per_decade = 1000)
    Mtot = bfg.Profiles.misc.Mdelta_to_Mtot(DMO, r_min = 1e-6, r_max = 1e2, N_int = 200)
    rho  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    flex = bfg.utils.FlexibleHMCalculator(mass_function = 'Tinker08', halo_bias = 'Tinker10', halo_m_to_mtot = Mtot,
                                          mass_def = ccl.halos.massdef.MassDef200c,
                                          log10M_min = 9, log10M_max = 16, nM = 32)
    B3h = bfg.utils.halomod_bispectrum(cosmo, flex, k, k, k, 1.0, DMO / rho, get_1h = False, get_2h = False)
    np.testing.assert_allclose(B3h / Bt, 1, rtol = 1e-2)


def test_squeezed_limit_matches_ssc_response(cosmo, hmc):
    #The coefficient of P_L(q) in the squeezed bispectrum, averaged over the direction of q, must equal the
    #halo-model response dP/d delta_b = (47/21 - 1/3 dlnP/dlnk) I_1^2 P_L + I_1^2(k) (as in halomod_Tk3D_SSC).
    #We isolate that coefficient by perturbing P_L only at k < 0.005/Mpc (B is linear in P_L(q)).
    prof   = _nfw()
    a, q   = 1.0, 1e-3
    lk_arr = np.log(np.geomspace(1e-5, 1e3, 3000))
    a_arr  = np.linspace(0.5, 1.0, 6)
    W      = lambda k : np.exp(-(k / 0.005)**8)
    pk     = lambda eps : ccl.Pk2D(a_arr = a_arr, lk_arr = lk_arr, is_logp = True,
                                   pk_arr = np.log([ccl.linear_matter_power(cosmo, np.exp(lk_arr), ai) * (1 + eps * W(np.exp(lk_arr)))
                                                    for ai in a_arr]))
    pk0, pk1 = pk(0.0), pk(0.5)

    k      = np.geomspace(0.05, 5, 8)
    mu, w  = np.polynomial.legendre.leggauss(16)
    K1, MU = np.repeat(k, mu.size), np.tile(mu, k.size)
    K2     = np.sqrt(K1**2 + q**2 + 2 * K1 * q * MU)
    dB     = (bfg.utils.halomod_bispectrum(cosmo, hmc, K1, K2, q, a, prof, p_of_k_a = pk1) -
              bfg.utils.halomod_bispectrum(cosmo, hmc, K1, K2, q, a, prof, p_of_k_a = pk0))
    dB     = 0.5 * np.sum(w * dB.reshape(k.size, mu.size), axis = 1) / (0.5 * W(q) * pk0(q, a))

    tk     = ccl.halos.halomod_Tk3D_SSC(cosmo, hmc, prof, lk_arr = np.log(k), a_arr = a_arr, p_of_k_a = pk0)
    resp   = np.sqrt(np.diag(tk(k, a)))
    np.testing.assert_allclose(dB, resp, rtol = 2e-3)


def test_second_order_bias_counterterm(cosmo, hmc):
    b2 = bfg.utils.HaloBias2Lazeyras16(hmc.halo_bias)
    M  = np.geomspace(1e10, 1e15, 5)
    b1 = hmc.halo_bias(cosmo, M, 1.0)
    np.testing.assert_allclose(b2(cosmo, M, 1.0), 0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3)

    #For a normalized matter profile, int dn b2 u -> 0 as k -> 0, so the b2 piece vanishes on large scales
    k   = np.array([1e-3])
    kw  = dict(get_1h = False, get_2h = False)
    B0  = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, _nfw(), **kw)
    B2  = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, _nfw(), halo_bias_2 = b2, **kw)
    np.testing.assert_allclose(B2, B0, rtol = 1e-4)

    #...but it does contribute on quasi-linear scales
    k   = np.array([0.3])
    B0  = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, _nfw(), **kw)
    B2  = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, _nfw(), halo_bias_2 = b2, **kw)
    assert np.all(np.abs(B2 / B0 - 1) > 1e-3)


def test_large_scale_damping(cosmo, hmc):
    prof = _nfw()
    ks   = lambda a : 0.05
    damp = lambda k : (k / 0.05)**4 / (1 + (k / 0.05)**4)

    #Equilateral: every 2-halo permutation and the 1-halo term get the same factor
    k  = np.array([0.01, 0.1, 1.0])
    T  = _terms(cosmo, hmc, k, k, k, 1.0, prof)
    Ts = _terms(cosmo, hmc, k, k, k, 1.0, prof,
                                      suppress_1h = ks, suppress_2h = ks)
    np.testing.assert_allclose(Ts['1h'], T['1h'] * damp(k), rtol = 1e-10)
    np.testing.assert_allclose(Ts['2h'], T['2h'] * damp(k), rtol = 1e-10)
    np.testing.assert_allclose(Ts['3h'], T['3h'], rtol = 1e-12)

    #Squeezed: the permutation with the long mode alone (pair on small scales) is barely affected
    k1, k3 = np.array([5.0]), np.array([0.005])
    full = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k1, k3, 1.0, prof, get_1h = False, get_3h = False)
    damp = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k1, k3, 1.0, prof, get_1h = False, get_3h = False, suppress_2h = ks)
    np.testing.assert_allclose(damp / full, 1, rtol = 1e-2)

    #Scalene: each permutation is damped at the scale of the pair of legs that shares a halo
    k  = np.array([0.02, 0.06, 0.07])
    hmc._get_ingredients(cosmo, 1.0, get_bf = True)
    u  = prof.fourier(cosmo, k, hmc._mass, 1.0) / prof.get_normalization(cosmo, 1.0, hmc = hmc)
    P  = cosmo.linear_matter_power(k, 1.0)
    I  = lambda *n : hmc._integrate_over_mbf(np.prod(u[:, list(n)], axis = 1))
    x  = np.sqrt([k[1] * k[2], k[0] * k[2], k[0] * k[1]]) / 0.05
    B  = sum(P[i] * I(i) * I(j, l) * x[i]**4 / (1 + x[i]**4) for i, j, l in [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
    Bs = bfg.utils.halomod_bispectrum(cosmo, hmc, *k, 1.0, prof, get_1h = False, get_3h = False, suppress_2h = ks)
    np.testing.assert_allclose(Bs, B, rtol = 2e-3)

    k  = np.array([0.01, 0.1, 1.0])
    with pytest.raises(ValueError):
        bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof, get_2h = False, suppress_2h = ks)


def test_result_independent_of_other_triangles(cosmo, hmc):
    #CCL's FFTLog fails if only low wavenumbers are requested; halomod_bispectrum guards against this
    par  = {**bpar_S19, 'r_steps' : 64}
    DMO  = bfg.Profiles.Schneider19.DarkMatter(**par)
    DMO.update_precision_fftlog(padding_lo_fftlog = 1e-8, padding_hi_fftlog = 1e8, n_per_decade = 1000)
    rho  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    prof = DMO / rho

    k_lo = np.array([1e-3, 2e-3])
    k_hi = np.array([1e-3, 2e-3, 0.5, 5.0])
    B_lo = bfg.utils.halomod_bispectrum(cosmo, hmc, k_lo, k_lo, k_lo, 1.0, prof)
    B_hi = bfg.utils.halomod_bispectrum(cosmo, hmc, k_hi, k_hi, k_hi, 1.0, prof)
    np.testing.assert_allclose(B_lo, B_hi[:2], rtol = 1e-4)


def test_low_mem_batches_match(cosmo, hmc, monkeypatch):
    rng  = np.random.default_rng(0)
    k1   = np.geomspace(1e-3, 10, 250)
    k2   = k1 * rng.uniform(1, 2, k1.size)
    k3   = (k2 - k1) + 2 * k1 * rng.uniform(0.05, 0.95, k1.size)
    kw   = dict(halo_bias_2 = bfg.utils.HaloBias2Lazeyras16(hmc.halo_bias),
                suppress_1h = lambda a : 0.03, suppress_2h = lambda a : 0.03)
    prof = _nfw()
    B    = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k2, k3, [0.5, 1.0], prof, low_mem = False, **kw)
    dB   = bfg.utils.halomod_bispectrum_response(cosmo, hmc, k1, k2, k3, [0.5, 1.0], prof, halo_bias_2 = kw['halo_bias_2'])

    #Batches of 40 triangles, so the last batch is incomplete
    monkeypatch.setattr(bfg.utils.halomodel, '_LOW_MEM_SIZE', 40 * hmc._mass.size)
    Blm  = bfg.utils.halomod_bispectrum(cosmo, hmc, k1, k2, k3, [0.5, 1.0], prof, **kw)
    np.testing.assert_allclose(Blm, B, rtol = 1e-12)
    assert np.shape(bfg.utils.halomod_bispectrum(cosmo, hmc, 0.1, 0.1, 0.1, 1.0, prof)) == ()
    dBlm = bfg.utils.halomod_bispectrum_response(cosmo, hmc, k1, k2, k3, [0.5, 1.0], prof, halo_bias_2 = kw['halo_bias_2'])
    np.testing.assert_allclose(dBlm, dB, rtol = 1e-12)

    #Wavenumbers beyond the anchors, for a profile that uses CCL's FFTLog, whose grid depends on their range
    k    = np.geomspace(1e-6, 1e3, 60)
    fft  = ccl.halos.HaloProfileNFW(mass_def = prof.mass_def, concentration = prof.concentration, fourier_analytic = False)
    for f in (bfg.utils.halomod_bispectrum, bfg.utils.halomod_bispectrum_response):
        Bk = f(cosmo, hmc, k, k, k, 1.0, fft)
        with monkeypatch.context() as mp:
            mp.setattr(bfg.utils.halomodel, '_LOW_MEM_SIZE', 10**8)
            np.testing.assert_allclose(Bk, f(cosmo, hmc, k, k, k, 1.0, fft), rtol = 1e-12)

    #Many triangles with a few different wavenumbers: these are only split in the mass integrals
    q    = np.array(list(itertools.product(np.linspace(1, 2, 6), repeat = 3))).T
    B    = bfg.utils.halomod_bispectrum(cosmo, hmc, *q, 1.0, prof)
    np.testing.assert_allclose([bfg.utils.halomod_bispectrum(cosmo, hmc, *t, 1.0, prof) for t in q.T[::25]], B[::25], rtol = 1e-10)


def test_large_scale_bias(cosmo, hmc):
    a = np.array([0.5, 1.0])
    np.testing.assert_allclose(bfg.utils.halomod_large_scale_bias(cosmo, hmc, a, _nfw()), 1, rtol = 1e-3)

    #For pressure, the same as pyccl when the anchor wavenumbers are requested too
    prs = ccl.halos.HaloProfilePressureGNFW(mass_def = ccl.halos.massdef.MassDef200c)
    ref = [ccl.halos.halomod_bias_1pt(cosmo, hmc, np.array([1e-4, 1e-2, 1e2]), aa, prs)[1] for aa in a]
    np.testing.assert_allclose(bfg.utils.halomod_large_scale_bias(cosmo, hmc, a, prs), ref, rtol = 1e-10)
    assert np.ndim(bfg.utils.halomod_large_scale_bias(cosmo, hmc, 1.0, prs)) == 0

    #Steep matter profiles, for which CCL's FFTLog is inaccurate at very small wavenumbers
    par  = {**bpar_S25, 'r_steps' : 200}
    rho  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    DMB  = bfg.Profiles.Schneider25.DarkMatterBaryon(twohalo = bfg.Profiles.misc.Zeros(), **par) / rho
    DMB.update_precision_fftlog(padding_lo_fftlog = 1e-8, padding_hi_fftlog = 1e8, n_per_decade = 1000)
    Mtot = bfg.Profiles.misc.Mdelta_to_Mtot(bfg.Profiles.Schneider25.DarkMatter(**par), r_min = 1e-6, r_max = 1e2, N_int = 500)
    flex = bfg.utils.FlexibleHMCalculator(mass_function = 'Tinker08', halo_bias = 'Tinker10', mass_def = ccl.halos.massdef.MassDef200c,
                                          log10M_min = 9, log10M_max = 16, nM = 48, halo_m_to_mtot = Mtot)
    np.testing.assert_allclose(bfg.utils.halomod_large_scale_bias(cosmo, flex, a, DMB), 1, atol = 0.03)


def test_calculator_follows_parameter_updates(cosmo):
    #M_tot depends on the profile parameters, so its counterterms must not be reused after an update at the same a
    def setup(epsilon):
        DM   = bfg.Profiles.Schneider19.DarkMatter(**{**bpar_S19, 'epsilon' : epsilon}, r_steps = 200)
        Mtot = bfg.Profiles.misc.Mdelta_to_Mtot(DM, r_min = 1e-6, r_max = 1e2, N_int = 200)
        DM.update_precision_fftlog(padding_lo_fftlog = 1e-8, padding_hi_fftlog = 1e8, n_per_decade = 200)
        flex = bfg.utils.FlexibleHMCalculator(mass_function = 'Tinker08', halo_bias = 'Tinker10', mass_def = ccl.halos.massdef.MassDef200c,
                                              log10M_min = 9, log10M_max = 16, nM = 32, halo_m_to_mtot = Mtot)
        return DM, flex

    rho = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    k   = np.array([0.01, 0.1, 1.0])
    B   = lambda DM, flex : bfg.utils.halomod_bispectrum(cosmo, flex, k, k, k, 1.0, DM / rho)

    DM, flex = setup(4)
    old      = B(DM, flex)
    DM.set_parameter('epsilon', 2.5)
    new      = B(DM, flex)
    np.testing.assert_allclose(new, B(*setup(2.5)), rtol = 1e-10)
    assert np.abs(old / new - 1).max() > 0.01


def test_smooth_transition(cosmo, hmc):
    prof = _nfw()
    k    = np.array([0.05, 0.3, 1.0, 20.0])
    a    = np.array([0.6, 1.0])
    T    = _terms(cosmo, hmc, k, k, k, a, prof)
    alph = lambda a_ : 0.8 + 0.5 * a_
    B    = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, a, prof, smooth_transition = alph)
    for ia, aa in enumerate(a):
        ref = (T['1h'][ia]**alph(aa) + T['2h'][ia]**alph(aa) + T['3h'][ia]**alph(aa))**(1 / alph(aa))
        np.testing.assert_allclose(B[ia], ref, rtol = 1e-12)

    #alpha = 1 is the plain sum; alpha > 1 lowers the prediction; single-term regimes are unchanged
    B1 = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof, smooth_transition = lambda a_ : 1.0)
    B0 = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof)
    B2 = bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof, smooth_transition = lambda a_ : 1.5)
    np.testing.assert_allclose(B1, B0, rtol = 1e-12)
    assert np.all(B2 <= B0)
    np.testing.assert_allclose(B2[-1], B0[-1], rtol = 1e-2)     # k = 20: 1-halo dominated

    with pytest.raises(ValueError):
        bfg.utils.halomod_bispectrum(cosmo, hmc, k, k, k, 1.0, prof, smooth_transition = alph, get_3h = False)


#Reference output of bihalofit.c at z = 0, in h-units: k1, k2, k3 [h/Mpc], B [(Mpc/h)^6]
BIHALOFIT_REF = np.array([
    [1.0000000000e-02, 1.0000000000e-02, 1.0000000000e-02, 6.6393583919e+08],
    [3.1656885093e-01, 3.1656885093e-01, 3.1656885093e-01, 6.3654929824e+06],
    [1.0021583738e+01, 1.0021583738e+01, 1.0021583738e+01, 1.0242623604e+03],
    [2.7695914903e-01, 2.7695914903e-01, 2.0000000000e-02, 6.7806870521e+07],
    [8.4978124098e+00, 8.4978124098e+00, 2.0000000000e-02, 4.3053928578e+05],
    [6.5183634487e-01, 3.2591817243e-01, 3.2591820503e-01, 6.6852656372e+06],
    [1.1767734468e-01, 1.7651601702e-01, 2.3535468937e-01, 2.8165556132e+07],
    [8.4978124098e+00, 1.2746718615e+01, 1.6995624820e+01, 5.2815329263e+02],
])


#Same triangles at z = 1. The reference code's growth factor ignores radiation, which CCL includes (~0.1% in D).
BIHALOFIT_REF_Z1 = np.array([9.4084976912e+07, 3.9107639703e+05, 6.9974262466e+01, 7.4694159345e+06,
                             4.3280285035e+04, 5.6030559401e+05, 3.3756432178e+06, 3.3852456524e+01])


def test_bihalofit_matches_reference_code(cosmo):
    h = cosmo['h']
    k1, k2, k3 = BIHALOFIT_REF[:, :3].T * h
    B = bfg.utils.bispectrum_bihalofit(cosmo, k1, k2, k3, [0.5, 1.0]) * h**6
    np.testing.assert_allclose(B[1], BIHALOFIT_REF[:, 3], rtol = 1e-3)
    np.testing.assert_allclose(B[0], BIHALOFIT_REF_Z1, rtol = 2e-3)

    #Beyond z = 10 the reference code returns the tree-level bispectrum
    np.testing.assert_allclose(bfg.utils.bispectrum_bihalofit(cosmo, k1, k2, k3, 0.05),
                               bfg.utils.bispectrum_tree(cosmo, k1, k2, k3, 0.05), rtol = 1e-12)


def test_bihalofit_approaches_tree_level(cosmo):
    k  = np.array([5e-3, 1e-2])
    for a in [0.5, 1.0]:
        ratio = bfg.utils.bispectrum_bihalofit(cosmo, k, k, k, a) / bfg.utils.bispectrum_tree(cosmo, k, k, k, a)
        np.testing.assert_allclose(ratio, 1, rtol = 3e-2)
