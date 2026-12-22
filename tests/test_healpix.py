"""Fast HEALPix runner tests.

Test index:
    test_baryonification_returns_zero_map_unchanged: checks zero-map shortcut.
    test_painting_skips_halos_smaller_than_a_pixel: checks halos with no pixels in their cutout.
    test_split_join_preserves_runner_settings: checks split runners inherit the painting settings.
    test_anisotropic_painting_assigns_all_tracer_to_single_halo: checks tracer/mass units in PaintProfilesAnisShell.
    test_baryonification_moves_mass_inward_and_conserves_it: checks BaryonifyShell end to end (undisplaced pixels exact).
    test_split_join_does_not_create_empty_splits: checks catalogs that do not fill every job.
    test_anisotropic_painting_background_includes_pixel_size: checks the background's pixel-area factor.
    test_runners_do_not_depend_on_batching_or_n_jobs: checks batched/per-halo evaluation and threads agree exactly.
    test_map_scans_match_numpy: checks the compiled zero-map check, non-zero pixel search and moved-pixel split.
    test_shell_projection_depth_warning: checks the warning when proj_cutoff is not half the shell thickness.
    test_corrections_recover_exact_model_halo: checks the corrections remove whole-pixel transport errors.
    test_corrections_recover_overlapping_halos: checks the corrected map of two overlapping halos vs a brute-force transport.
    test_cross_term_conserves_mass: checks the cross term adds no net mass, for 3D and projected-only pairs.
    test_core_radii_crossover: checks the halos' core radius (one-halo / two-halo-excess crossover) on analytic tables.
    test_corrections_extra_properties: checks the corrections with extra halo properties (warning, median per table node).
    test_displacement_pairs_match_batch: checks the model's pair reader equals its batched readout, in the runner too.
    test_cubic_deposit_weights: checks the cubic deposit's weights (sum 1, exact at pixel centres, bilinear near the poles).
    test_cubic_deposit_keeps_small_scale_power: checks the bilinear deposit smooths a rotated field and the cubic one does not.
    test_option_validation: checks the deposit tied to use_corrections, and removed options.
    test_edge_flux_line_integral: the cross term's edge flux (_edge_flux) vs a brute-force line integral of a cuspy profile.
    test_parallel_deposit_chunks_never_share_pixels: checks the in-place deposit chunks run at once never share pixels.
    test_invalid_halos_raise: checks halos with a non-finite property or at z = 0 raise a clear error.
    test_corrections_need_consistent_profiles: checks the one-halo profile is a DMO component, and n_jobs-independent corrections.
    test_pixel_window_checks: checks the pixel-window rules (whole pixel: convolved profiles; corrections: unconvolved).
"""

import warnings

import numpy as np
from BaryonForge.Runners import _kernels
from numba import njit
import healpy as hp
import pyccl as ccl
import pytest

import BaryonForge as bfg
from BaryonForge.Profiles.Base import BaseBFGProfiles


def _cosmology():
    return ccl.Cosmology(
        Omega_c=0.26,
        Omega_b=0.04,
        h=0.7,
        sigma8=0.8,
        n_s=0.96,
        matter_power_spectrum="linear",
    )


class GaussianProfile(BaseBFGProfiles):
    """Gaussian of width 0.3 Mpc, with an analytic projection."""

    def _real(self, cosmo, r, M, a):
        r_use = np.atleast_1d(r)
        m_use = np.atleast_1d(M)
        result = (m_use[:, None] / 1.0e14) * np.exp(-r_use[None, :]**2 / 2 / 0.3**2)
        if np.ndim(r) == 0:
            result = np.squeeze(result, axis=-1)
        if np.ndim(M) == 0:
            result = np.squeeze(result, axis=0)
        return result

    def projected(self, cosmo, r, M, a):
        return np.sqrt(2 * np.pi) * 0.3 * self._real(cosmo, r, M, a)


def test_baryonification_returns_zero_map_unchanged():
    """A zero input map should bypass profile calculations."""
    cosmology = _cosmology()
    cosmology_parameters = bfg.utils.build_cosmodict(cosmology)
    catalog = bfg.HaloLightConeCatalog(
        [0.0], [0.0], [1.0e14], [0.5], cosmology_parameters.copy()
    )
    shell = bfg.LightconeShell(
        np.zeros(hp.nside2npix(1)),
        cosmo=cosmology_parameters.copy(),
    )

    runner = bfg.BaryonifyShell(
        catalog, shell, epsilon_max=10, model=None, verbose=False
    )
    result = runner.process()

    np.testing.assert_array_equal(result, shell.map)


def test_painting_skips_halos_smaller_than_a_pixel():
    """A halo whose cutout contains no pixel centers contributes nothing (and must not crash)."""
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    catalog = bfg.HaloLightConeCatalog(
        np.array([10.0]), np.array([10.0]), np.array([1.0e12]), np.array([1.0]), cosmology_parameters.copy()
    )
    shell = bfg.LightconeShell(
        np.zeros(hp.nside2npix(8)), cosmo=cosmology_parameters.copy(), redshift=1.0
    )
    gas = bfg.Profiles.Schneider19.Gas(
        theta_ej=4, theta_co=0.1, M_c=1e14, mu_beta=0.4, eta=0.3, eta_delta=0.3, tau=-1.5, tau_delta=0,
        A=0.045, M1=3e11, epsilon_h=0.015, a=0.3, n=2, epsilon=4, p=0.3, q=0.707, gamma=2, delta=7,
        r_steps=64, cutoff=20, proj_cutoff=20,
    )
    result = bfg.PaintProfilesShell(catalog, shell, epsilon_max=1, model=gas, verbose=False).process()
    np.testing.assert_array_equal(result, 0)


def test_split_join_preserves_runner_settings():
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    catalog = bfg.HaloLightConeCatalog(
        np.array([10.0, 50.0]), np.array([10.0, -20.0]), np.array([1.0e14, 1.0e14]),
        np.array([0.3, 0.3]), cosmology_parameters.copy()
    )
    shell = bfg.LightconeShell(
        np.zeros(hp.nside2npix(16)), cosmo=cosmology_parameters.copy(), redshift=0.3
    )
    runner = bfg.PaintProfilesShell(
        catalog, shell, epsilon_max=20, model=GaussianProfile(), include_pixel_size=True, verbose=False
    )
    split = bfg.utils.SplitJoinParallel(runner, njobs=2)

    for sub_runner in split.Runner_list:
        assert sub_runner.include_pixel_size
        assert sub_runner.LightconeShell.redshift == shell.redshift

    joined = np.sum([sub_runner.process() for sub_runner in split.Runner_list], axis=0)
    np.testing.assert_allclose(joined, runner.process())


def test_anisotropic_painting_assigns_all_tracer_to_single_halo():
    """With one halo that dominates the mass budget, every pixel's tracer belongs to that halo."""
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    catalog = bfg.HaloLightConeCatalog(
        np.array([10.0]), np.array([10.0]), np.array([1.0e14]), np.array([0.3]), cosmology_parameters.copy()
    )
    NSIDE = 64
    shell = bfg.LightconeShell(
        np.ones(hp.nside2npix(NSIDE)), cosmo=cosmology_parameters.copy(), redshift=0.3
    )
    #Huge mass normalization, so the halo exceeds the mean density and no background is assigned
    tracer = bfg.Profiles.misc.ComovingToPhysical(GaussianProfile(proj_cutoff=10) * 1e30, factor=-3)
    runner = bfg.PaintProfilesAnisShell(
        catalog, shell, epsilon_max=5, model=bfg.Profiles.misc.Identity(),
        Tracer_model=tracer, Mtot_model=tracer, background_val=1, global_tracer_fraction=1,
        verbose=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = runner.process()

    vec = hp.ang2vec(10.0, 10.0, lonlat=True)
    center = hp.vec2pix(NSIDE, *vec)
    assert result[center] == pytest.approx(1, rel=1e-6)


def test_split_join_does_not_create_empty_splits():
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    rng = np.random.default_rng(4)
    catalog = bfg.HaloLightConeCatalog(
        rng.uniform(0, 90, 5), rng.uniform(-30, 30, 5), np.full(5, 1.0e14), np.full(5, 0.3),
        cosmology_parameters.copy()
    )
    shell = bfg.LightconeShell(np.zeros(hp.nside2npix(16)), cosmo=cosmology_parameters.copy(), redshift=0.3)
    runner = bfg.PaintProfilesShell(catalog, shell, epsilon_max=20, model=GaussianProfile(), verbose=False)

    # 5 halos over 4 jobs: 2 halos per split, so only 3 splits hold halos
    split = bfg.utils.SplitJoinParallel(runner, njobs=4)
    assert all(len(sub_runner.HaloLightConeCatalog.cat) > 0 for sub_runner in split.Runner_list)
    joined = np.sum([sub_runner.process() for sub_runner in split.Runner_list], axis=0)
    np.testing.assert_allclose(joined, runner.process())


def test_anisotropic_painting_background_includes_pixel_size():
    """The background term gets the same pixel-area factor as the halo terms."""
    cosmology = _cosmology()
    cosmology_parameters = bfg.utils.build_cosmodict(cosmology)
    catalog = bfg.HaloLightConeCatalog(
        np.array([10.0]), np.array([10.0]), np.array([1.0e14]), np.array([0.3]), cosmology_parameters.copy()
    )
    NSIDE = 64
    tracer = bfg.Profiles.misc.ComovingToPhysical(GaussianProfile(proj_cutoff=10) * 1e10, factor=-3)
    results = {}
    for include_pixel_size in (False, True):
        shell = bfg.LightconeShell(np.ones(hp.nside2npix(NSIDE)), cosmo=cosmology_parameters.copy(), redshift=0.3)
        runner = bfg.PaintProfilesAnisShell(
            catalog, shell, epsilon_max=5, model=bfg.Profiles.misc.Identity(),
            Tracer_model=tracer, Mtot_model=tracer, background_val=1, global_tracer_fraction=1,
            include_pixel_size=include_pixel_size, verbose=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[include_pixel_size] = runner.process()

    far = hp.vec2pix(NSIDE, *hp.ang2vec(100.0, -40.0, lonlat=True))
    D_A = ccl.angular_diameter_distance(cosmology, 1 / 1.3)
    assert results[False][far] > 0
    assert results[True][far] / results[False][far] == pytest.approx(hp.nside2pixarea(NSIDE) * D_A**2, rel=1e-6)


class InwardDisplacement:
    """Comoving displacement of -1.5 Mpc within 6 comoving Mpc of the halo."""

    def displacement(self, r, M, a):
        return np.where(np.atleast_1d(r) < 6, -1.5, 0.0)


def test_baryonification_moves_mass_inward_and_conserves_it():
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    NSIDE = 1024  # ~1.2 comoving Mpc pixels at z = 0.3
    catalog = bfg.HaloLightConeCatalog([30.0], [10.0], [1e15], [0.3], cosmology_parameters.copy())
    original = np.ones(hp.nside2npix(NSIDE))
    shell = bfg.LightconeShell(map=original, cosmo=cosmology_parameters.copy(), redshift=0.3)
    result = bfg.BaryonifyShell(catalog, shell, epsilon_max=5, model=InwardDisplacement(), verbose=False).process()

    assert result.sum() == pytest.approx(original.sum())
    disc = hp.query_disc(NSIDE, hp.ang2vec(30.0, 10.0, lonlat=True), np.radians(8 / 60))
    assert result[disc].sum() > 1.5 * original[disc].sum()
    far = hp.query_disc(NSIDE, hp.ang2vec(60.0, -20.0, lonlat=True), np.radians(8 / 60))
    np.testing.assert_array_equal(result[far], original[far])  # Pixels no halo displaces keep their values exactly


class ScalingDisplacement:
    """Displacement that depends on radius, mass and scale factor, evaluated halo by halo."""

    def displacement(self, r, M, a):
        return -0.5 * (M / 1e14)**(1 / 3) * np.exp(-np.atleast_1d(r) / (2 * a))


class ScalingDisplacementBatched(ScalingDisplacement):
    """The same displacement through the batched readout that tabulated models provide (each halo's radii
    are evaluated with the per-halo formula, so the runners' bookkeeping can be checked exactly)."""

    def _displacement_batch(self, r, halo, M, a):
        out = np.empty(r.size)
        for h in np.unique(halo):
            out[halo == h] = self.displacement(r[halo == h], M[h], a[h])
        return out


class PerHaloOnly:
    """Hides the batched readout of a profile, so the runners call it halo by halo."""

    def __init__(self, profile):
        self.profile = profile
        self.mass_def = profile.mass_def

    def projected(self, cosmo, r, M, a):
        return self.profile.projected(cosmo, r, M, a)


def test_runners_do_not_depend_on_batching_or_n_jobs():
    """Batched and per-halo model evaluation, and any number of threads, give bit-identical maps."""
    cosmology = _cosmology()
    cosmology_parameters = bfg.utils.build_cosmodict(cosmology)
    rng = np.random.default_rng(3)
    N, NSIDE = 40, 64
    catalog = bfg.HaloLightConeCatalog(rng.uniform(0, 360, N), rng.uniform(-60, 60, N), 10**rng.uniform(13, 15, N),
                                       rng.uniform(0.2, 0.5, N), cosmology_parameters.copy())
    counts = rng.poisson(5, hp.nside2npix(NSIDE)).astype(float)

    def baryonify(model, n_jobs):
        shell = bfg.LightconeShell(map=counts, cosmo=cosmology_parameters.copy())
        return bfg.BaryonifyShell(catalog, shell, epsilon_max=5, model=model, verbose=False, n_jobs=n_jobs).process()

    reference = baryonify(ScalingDisplacement(), 1)
    np.testing.assert_array_equal(baryonify(ScalingDisplacementBatched(), 1), reference)
    np.testing.assert_array_equal(baryonify(ScalingDisplacementBatched(), 3), reference)
    assert reference.sum() == pytest.approx(counts.sum())

    table = bfg.utils.TabulatedProfile(GaussianProfile(), cosmology)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table.setup_interpolator(z_min=0.1, z_max=0.6, N_samples_z=4, M_min=1e12, M_max=1e16, N_samples_Mass=8,
                                 R_min=1e-3, R_max=50, N_samples_R=64, verbose=False)

    def paint(model, n_jobs):
        shell = bfg.LightconeShell(map=np.zeros_like(counts), cosmo=cosmology_parameters.copy())
        return bfg.PaintProfilesShell(catalog, shell, epsilon_max=5, model=model, verbose=False,
                                      include_pixel_size=True, n_jobs=n_jobs).process()

    reference = paint(PerHaloOnly(table), 1)
    assert reference.sum() > 0
    np.testing.assert_array_equal(paint(table, 1), reference)
    np.testing.assert_array_equal(paint(table, 3), reference)

    def paint_anisotropic(model, n_jobs):
        shell = bfg.LightconeShell(map=counts, cosmo=cosmology_parameters.copy(), redshift=0.35)
        return bfg.PaintProfilesAnisShell(catalog, shell, epsilon_max=5, model=model, Tracer_model=model,
                                          Mtot_model=table, background_val=1.0, global_tracer_fraction=0.1,
                                          verbose=False, n_jobs=n_jobs).process()

    reference = paint_anisotropic(PerHaloOnly(table), 1)
    np.testing.assert_array_equal(paint_anisotropic(table, 1), reference)
    np.testing.assert_array_equal(paint_anisotropic(table, 3), reference)


def test_map_scans_match_numpy():
    """The compiled map scans of BaryonifyShell give exactly the numpy expressions they replace."""
    from BaryonForge.Runners._chunks import _all_close_to_zero, _nonzero
    from BaryonForge.Runners.HealpixRunner import _split_moved

    for values in (np.zeros(50), np.full(50, 1e-9), np.r_[np.zeros(49), 2e-8], np.r_[np.zeros(49), np.nan],
                   np.r_[-1e-8, np.zeros(49)], np.r_[np.inf, np.zeros(49)], np.arange(50.0)):
        assert _all_close_to_zero(values) == np.allclose(values, 0)

    rng = np.random.default_rng(7)
    values = rng.normal(size=10_001) * (rng.random(10_001) < 0.3)
    values[[3, 7]] = np.nan, -0.0
    for n_threads in (1, 3, 8):
        np.testing.assert_array_equal(_nonzero(values, n_threads), np.flatnonzero(values))
    np.testing.assert_array_equal(_nonzero(np.zeros(5), 3), np.zeros(0, dtype=np.int64))

    offsets = rng.normal(size=(2000, 3)) * (rng.random((2000, 1)) < 0.5)
    offsets[5] = (0.0, np.nan, 0.0)
    counts = rng.poisson(3, 2000).astype(np.float32)
    pix = np.sort(rng.choice(2000, 700, replace=False))
    moved, off, moved_values, fixed, fixed_values = _split_moved(pix, offsets, counts)
    mask = np.any(offsets[pix] != 0, axis=1)
    for got, expected in ((moved, pix[mask]), (off, offsets[pix][mask]), (moved_values, counts[pix[mask]]),
                          (fixed, pix[~mask]), (fixed_values, counts[pix[~mask]])):
        np.testing.assert_array_equal(got, expected)
        assert got.dtype == expected.dtype


def test_shell_projection_depth_warning():
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    cosmo   = _cosmology()
    catalog = bfg.HaloLightConeCatalog([30.0], [10.0], [1e15], [0.3], cosmology_parameters.copy())
    shell   = bfg.LightconeShell(map=np.ones(hp.nside2npix(64)), cosmo=cosmology_parameters.copy(), z_min=0.25, z_max=0.35)
    L       = np.diff(ccl.comoving_radial_distance(cosmo, 1 / (1 + np.array([0.25, 0.35]))))[0]

    runner = bfg.BaryonifyShell(catalog, shell, epsilon_max=5, model=GaussianProfile(proj_cutoff = 1000), verbose=False)
    with pytest.warns(UserWarning, match = "proj_cutoff"):
        runner._check_projection_depth(cosmo)

    runner = bfg.BaryonifyShell(catalog, shell, epsilon_max=5, model=GaussianProfile(proj_cutoff = L / 2), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        runner._check_projection_depth(cosmo)


class FloorGaussian(BaseBFGProfiles):
    """Projected profile: a Gaussian of mass M and width `width` (comoving Mpc) on a uniform floor (Msun / Mpc^2)."""

    def __init__(self, width, floor, **kwargs):
        self.width, self.floor = width, floor
        super().__init__(**kwargs)

    def _real(self, cosmo, r, M, a):
        r_use, m_use = np.atleast_1d(r), np.atleast_1d(M)
        out = np.broadcast_to(m_use[:, None] / (2*np.pi)**1.5 / self.width**3 * np.exp(-r_use[None, :]**2/2/self.width**2), (m_use.size, r_use.size))
        if np.ndim(r) == 0: out = np.squeeze(out, axis=-1)
        if np.ndim(M) == 0: out = np.squeeze(out, axis=0)
        return out

    def projected(self, cosmo, r, M, a):
        r_use, m_use = np.atleast_1d(r), np.atleast_1d(M)
        out = m_use[:, None] / (2*np.pi*self.width**2) * np.exp(-r_use[None, :]**2/2/self.width**2) + self.floor
        if np.ndim(r) == 0: out = np.squeeze(out, axis=-1)
        if np.ndim(M) == 0: out = np.squeeze(out, axis=0)
        return out


def test_corrections_recover_exact_model_halo():
    #A halo smaller than 4 pixels (polar quadrature) and a larger one (sub-pixel samples): the own term removes most of
    #the whole-pixel transport error of the exact model halo
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    NSIDE, M = 512, 1e15
    for z_h, z_lo, z_hi in ((0.3, 0.28, 0.32), (0.05, 0.04, 0.06)):
        chi_lo, chi_hi = ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([z_lo, z_hi])))
        chi_h  = ccl.comoving_radial_distance(cosmo, 1/(1 + z_h))
        #Floor chosen so the map's total mass is the shell's mean mass (the runner converts model masses with it)
        rho_m  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
        floor  = (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3) - M) / (4*np.pi*chi_h**2)
        DMO, DMB = FloorGaussian(1.5, floor), FloorGaussian(2.5, floor)
        DMO.DarkMatter = FloorGaussian(1.5, 0.0)                           #the one-halo part (the cross term vanishes here)
        for P in (DMO, DMB, DMO.DarkMatter): P.set_parameter('proj_cutoff', (chi_hi - chi_lo)/2)

        def pixel_mass(profile, level = 5):
            pix   = hp.query_disc(NSIDE, hp.ang2vec(30.0, 10.0, lonlat=True), 20.0 / chi_h)
            n     = 4**level
            child = (hp.ring2nest(NSIDE, pix)[:, None] * n + np.arange(n)[None, :]).ravel()
            cv    = np.stack(hp.pix2vec(NSIDE * 2**level, child, nest=True), axis=1)
            R     = np.arccos(np.clip(cv @ hp.ang2vec(30.0, 10.0, lonlat=True), -1, 1)) * chi_h
            out   = np.full(hp.nside2npix(NSIDE), floor) * (4*np.pi/hp.nside2npix(NSIDE)) * chi_h**2
            out[pix] = profile.projected(cosmo, R, M, 1/(1 + z_h)).reshape(pix.size, n).mean(axis=1) * (4*np.pi/hp.nside2npix(NSIDE)) * chi_h**2
            return out

        original, exact = pixel_mass(DMO), pixel_mass(DMB)
        Disp = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=4)
        Disp.setup_interpolator(z_min=z_h - 0.04, z_max=z_h + 0.04, N_samples_z=3, M_min=M/1.2, M_max=M*1.2, N_samples_Mass=3,
                                R_min=1e-3, R_max=60, N_samples_R=600, verbose=False)
        catalog = bfg.HaloLightConeCatalog([30.0], [10.0], [M], [z_h], params.copy())

        def run(deposit=None, **kw):
            shell = bfg.LightconeShell(map=original, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                R = bfg.BaryonifyShell(catalog, shell, epsilon_max=4, model=Disp, verbose=False, **kw)
                if deposit: R._deposit = deposit                           #(internal) the bilinear deposit with the corrections
                return R.process()

        near  = hp.query_disc(NSIDE, hp.ang2vec(30.0, 10.0, lonlat=True), 8.0 / chi_h)
        err   = lambda m: np.abs(m[near] - exact[near]).sum()
        plain = err(run())
        corr  = err(run(use_corrections=True))                             #cubic deposit
        bil   = err(run(use_corrections=True, deposit='bilinear'))         #the correction uses the map's deposit
        print('z', z_h, 'plain', plain, 'corrected', corr, 'corrected (bilinear deposit)', bil)
        assert corr < 0.03 * plain                                         #about 0.018 (z = 0.3) and 0.004 (z = 0.05)
        assert bil < 0.03 * plain


def test_corrections_recover_overlapping_halos():
    #Two halos 3 Mpc apart on the sky (about a pixel). The exact map: every pixel is split into 4^5 sub-pixels, each is moved by
    #the sum of the two halos' displacements, and they are binned back into pixels. The cross term is needed to recover it: about
    #0.15 of the whole-pixel transport's error is left with it, and 0.46 without it. The push is gentle (1.5 -> 1.7 Mpc), as the
    #cross term is approximate for strong, overlapping ones
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    NSIDE, M, z_h, level   = 512, 1e15, 0.3, 5
    a, z_lo, z_hi          = 1/(1 + z_h), 0.28, 0.32
    chi_lo, chi_hi, chi_h  = ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([z_lo, z_hi, z_h])))
    rho_m  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    floor  = (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3) - 2*M) / (4*np.pi*chi_h**2)
    DMO, DMB = FloorGaussian(1.5, floor), FloorGaussian(1.7, floor)
    DMO.DarkMatter = FloorGaussian(1.5, 0.0)                               #the one-halo part used by the cross term
    for P in (DMO, DMB, DMO.DarkMatter): P.set_parameter('proj_cutoff', (chi_hi - chi_lo)/2)
    Disp = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=4)
    Disp.setup_interpolator(z_min=0.25, z_max=0.35, N_samples_z=3, M_min=M/1.2, M_max=M*1.2, N_samples_Mass=3,
                            R_min=1e-3, R_max=60, N_samples_R=600, verbose=False)

    ras   = [30.0, 30.0 + np.degrees(3.0 / chi_h)]
    hvec  = [hp.ang2vec(ra, 10.0, lonlat=True) for ra in ras]
    cut   = 4 * ccl.halos.massdef.MassDef200c.get_radius(cosmo, M, a) / a  #the runner's cutout, comoving
    pix   = hp.query_disc(NSIDE, hvec[0], (cut + 15.0) / chi_h)
    n     = 4**level
    child = (hp.ring2nest(NSIDE, pix)[:, None] * n + np.arange(n)[None, :]).ravel()
    vec   = np.stack(hp.pix2vec(NSIDE * 2**level, child, nest=True), axis=1)
    area  = 4*np.pi/hp.nside2npix(NSIDE) * chi_h**2
    mass, moved = np.full(child.size, floor * area / n), vec.copy()
    for h in hvec:
        theta  = np.arccos(np.clip(vec @ h, -1, 1))
        R      = theta * chi_h
        mass  += DMO.DarkMatter.projected(cosmo, R, M, a) * area / n
        away   = vec * np.cos(theta)[:, None] - h                          #the direction on the sky away from the halo
        push   = np.where(R < cut, Disp.displacement(np.maximum(R, 1e-3), M, a), 0) / chi_h
        moved += push[:, None] * away / np.linalg.norm(away, axis=1)[:, None]
    original      = np.full(hp.nside2npix(NSIDE), floor * area)
    original[pix] = mass.reshape(pix.size, n).sum(axis=1)
    exact         = original.copy()
    exact[pix]    = 0
    exact        += np.bincount(hp.vec2pix(NSIDE, *moved.T), mass, exact.size)

    def run(**kw):
        cat   = bfg.HaloLightConeCatalog(ras, [10.0, 10.0], [M, M], [z_h, z_h], params.copy())
        shell = bfg.LightconeShell(map=original, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=Disp, verbose=False, **kw).process()

    near  = hp.query_disc(NSIDE, hvec[0] + hvec[1], 9.5 / chi_h)
    err   = lambda m: np.abs(m[near] - exact[near]).sum()
    plain, corr = err(run()), err(run(use_corrections=True))
    print('plain', plain, 'corrected', corr, 'ratio', corr / plain)
    assert corr < 0.2 * plain


def test_cross_term_conserves_mass():
    #The cross term and the background's whole-pixel terms are mass conserving, so the net mass of the correction of a
    #pair of overlapping halos is the sum of the halos' own terms, each as if alone (on the same map: same units and
    #background), both for a pair near each other in 3D and for one that only overlaps on the sky
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    NSIDE, M, z_h = 256, 1e15, 0.3
    z_lo, z_hi    = 0.28, 0.32
    chi_lo, chi_hi = ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([z_lo, z_hi])))
    chi_h  = ccl.comoving_radial_distance(cosmo, 1/(1 + z_h))
    rho_m  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    floor  = (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3) - 2*M) / (4*np.pi*chi_h**2)
    DMO, DMB = FloorGaussian(1.5, floor), FloorGaussian(2.5, floor)
    DMO.DarkMatter = FloorGaussian(1.5, 0.0)                               #the one-halo part used by the cross term
    for P in (DMO, DMB, DMO.DarkMatter): P.set_parameter('proj_cutoff', (chi_hi - chi_lo)/2)
    Disp = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=4)
    Disp.setup_interpolator(z_min=0.25, z_max=0.35, N_samples_z=3, M_min=M/1.2, M_max=M*1.2, N_samples_Mass=3,
                            R_min=1e-3, R_max=60, N_samples_R=600, verbose=False)
    ras  = [30.0, 30.0 + np.degrees(3.0 / chi_h)]                          #3 Mpc apart on the sky: overlapping cutouts
    base = np.full(hp.nside2npix(NSIDE), floor * (4*np.pi/hp.nside2npix(NSIDE)) * chi_h**2)
    vec  = np.stack(hp.pix2vec(NSIDE, np.arange(base.size)), axis = 1)
    dmo  = base.copy()
    for ra in ras:
        R    = np.arccos(np.clip(vec @ hp.ang2vec(ra, 10.0, lonlat=True), -1, 1)) * chi_h
        dmo += M / (2*np.pi*1.5**2) * np.exp(-R**2/2/1.5**2) * (4*np.pi/base.size) * chi_h**2
    def run(idx, zs, deposit):
        cat   = bfg.HaloLightConeCatalog([ras[i] for i in idx], [10.0] * len(idx), [M] * len(idx), [zs[i] for i in idx], params.copy())
        shell = bfg.LightconeShell(map=dmo, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            R = bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=Disp, verbose=False, use_corrections=True)
            R._deposit = deposit                                            #(internal) both deposits' kernels
            out = R.process()
        assert np.isfinite(out).all()
        return R.correction_net_mass, out
    for zs in ([z_h, z_h], [0.285, 0.315]):                                #near in 3D; ~110 Mpc apart along the line of sight
        for dep in ('bilinear', 'cubic'):
            pair = run([0, 1], zs, dep)[0]
            assert abs(pair - run([0], zs, dep)[0] - run([1], zs, dep)[0]) < 1e-9 * dmo.sum()


def test_cubic_deposit_weights():
    #The cubic weights sum to 1, reproduce a pixel at its own centre (weight 1), and are the bilinear ones near the poles: where the
    #stencil would reach the first ring (4 pixels), i.e. above the third ring, |z| > 1 - 3 / NSIDE^2
    NSIDE = 32
    rt    = _kernels.hp_ring_tables(NSIDE)
    rng   = np.random.default_rng(3)
    cp, cw, bp, bw = np.empty(16, np.int64), np.empty(16), np.empty(4, np.int64), np.empty(4)
    v     = rng.normal(size=(2000, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    for x, y, z in v:
        _kernels.hp_interp_cubic(NSIDE, x, y, z, *rt, cp, cw)
        assert abs(cw.sum() - 1) < 1e-12
    z_cap = 1 - 3 / NSIDE**2
    for z in rng.choice([-1, 1], 400) * (1 - rng.uniform(0, 3 * (1 - z_cap), 400)):
        f = rng.uniform(0, 2 * np.pi); s = np.sqrt(1 - z * z)
        x, y = s * np.cos(f), s * np.sin(f)
        _kernels.hp_interp_cubic(NSIDE, x, y, z, *rt, cp, cw)
        assert abs(cw.sum() - 1) < 1e-12
        if abs(z) > z_cap:
            _kernels.hp_interp_tab(NSIDE, x, y, z, *rt, bp, bw, True)
            assert np.array_equal(cp[:4], bp) and np.allclose(cw[:4], bw) and np.all(cw[4:] == 0)
        else:
            assert np.count_nonzero(cw) > 4
    for p in rng.integers(0, hp.nside2npix(NSIDE), 300):
        x, y, z = hp.pix2vec(NSIDE, p)
        _kernels.hp_interp_cubic(NSIDE, x, y, z, *rt, cp, cw)
        assert abs(cw[cp == p].sum() - 1) < 1e-9


def test_cubic_deposit_keeps_small_scale_power():
    #A band-limited field moved by a rotation about the z axis by a third of a pixel (which keeps its power spectrum): the bilinear
    #deposit smooths it (loses power up to the pixel scale), the cubic deposit keeps the power; both conserve the mass
    NSIDE = 64
    np.random.seed(1)
    cl    = np.zeros(2 * NSIDE + 1); cl[2:] = np.arange(2, 2 * NSIDE + 1)**-1.0
    m     = hp.synfast(cl, NSIDE, lmax = 2 * NSIDE) + 10.0
    pix   = np.arange(m.size)
    v     = np.stack(hp.pix2vec(NSIDE, pix), axis=1)
    a     = 0.3 * hp.nside2resol(NSIDE)
    vr    = v @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    off   = np.ascontiguousarray(vr - v)

    th, ph   = hp.vec2ang(vr)
    bp, bw   = hp.get_interp_weights(NSIDE, th, ph)
    bilinear = np.zeros(m.size); np.add.at(bilinear, bp.T.ravel(), (bw.T * m[:, None]).ravel())
    cp, cw   = np.empty((m.size, 16), np.int64), np.empty((m.size, 16))
    _kernels._map_weights_cubic(NSIDE, pix, off, *_kernels.hp_ring_tables(NSIDE), cp, cw)
    cubic    = np.zeros(m.size); np.add.at(cubic, cp.ravel(), (cw * m[:, None]).ravel())

    for out in (bilinear, cubic): assert abs(out.sum() / m.sum() - 1) < 1e-12
    c0  = hp.anafast(m - 10.0, lmax = 2 * NSIDE)
    sel = slice(NSIDE // 2, NSIDE)
    rb  = (hp.anafast(bilinear - 10.0, lmax = 2 * NSIDE) / c0)[sel].mean() - 1
    rc  = (hp.anafast(cubic - 10.0, lmax = 2 * NSIDE) / c0)[sel].mean() - 1
    print('power change, ell NSIDE/2 - NSIDE: bilinear', rb, 'cubic', rc)
    assert rb < -0.02
    assert abs(rc) < 0.2 * abs(rb)


def test_option_validation():
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    shell  = bfg.LightconeShell(map=np.ones(hp.nside2npix(8)), cosmo=params.copy())
    cat    = bfg.HaloLightConeCatalog([30.0], [10.0], [1e14], [0.3], params.copy())
    make   = lambda **kw: bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=None, verbose=False, **kw)
    assert make()._deposit == 'bilinear'                                   #the whole-pixel transport
    shell_e = bfg.LightconeShell(map=np.ones(hp.nside2npix(8)), cosmo=params.copy(), z_min=0.28, z_max=0.32)
    with pytest.raises(ValueError):                                         #the corrections need a Baryonification2D model
        bfg.BaryonifyShell(cat, shell_e, epsilon_max=4, model=None, verbose=False, use_corrections=True)
    for removed in ('subpixel_tracers', 'model_correction', 'correction_level', 'correction_cross_level', 'deposit', 'correction_subpixels'):
        with pytest.raises(TypeError):
            make(**{removed: True})


def test_edge_flux_line_integral():
    #The cross term's mass crossing a pixel edge (_edge_flux: ring-mean densities times the edge's exact length in each ring, along
    #the edge shifted by half the move) vs a brute-force line integral, for a cuspy profile exp(-r/2)/r and pixels of side 1
    #within 4 of its centre: within a few percent per edge and one percent in total
    du, dln, r0 = 0.5, 0.1, 1e-3
    nlog  = int(np.ceil(np.log(du / dln / r0) / dln))
    edges = np.concatenate([[0.0], r0 * np.exp(dln * np.arange(nlog + 1))])
    edges = np.concatenate([edges, edges[-1] + du * np.arange(1, 40)])
    mr    = np.zeros((edges.size - 1, 4))
    mr[:, 3] = np.diff(4 * np.pi * (1 - np.exp(-edges / 2)))           #the exact ring masses
    rng   = np.random.default_rng(0)
    got, ref = [], []
    for _ in range(200):
        c, th = rng.uniform(-4, 4, 2), rng.uniform(0, np.pi / 2)
        R  = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        sq = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]]) @ R.T + c
        d  = rng.normal(0, 0.02, 2)
        for e in range(4):
            got.append(_kernels._edge_flux(sq[:, 0].copy(), sq[:, 1].copy(), e, d[0], d[1], edges, mr, edges.size - 1))
            A, B = sq[e] - d / 2, sq[(e + 1) % 4] - d / 2
            t    = (B - A) / np.linalg.norm(B - A)
            n    = np.array([t[1], -t[0]]) * np.sign(np.dot([t[1], -t[0]], (A + B) / 2 - c))   #outward
            x    = A + (np.arange(20000) + 0.5)[:, None] / 20000 * (B - A)
            r    = np.linalg.norm(x, axis = 1)
            ref.append(np.dot(n, d) * np.mean(np.exp(-r / 2) / r) * np.linalg.norm(B - A))
    got, ref = np.array(got), np.array(ref)
    assert np.sum(np.abs(got - ref)) < 0.01 * np.sum(np.abs(ref))
    assert np.median(np.abs(got - ref) / np.abs(ref)) < 0.01


def test_core_radii_crossover():
    #A one-halo profile A exp(-x^2 / 2 s^2) (x = r / R200c) over a constant two-halo excess B and a mean column b: the core radius is
    #s sqrt(2 ln(A / B)), per (mass, z) node (here growing with mass) and bilinear between nodes; without the excess, the cutout
    from BaryonForge.Runners.HealpixRunner import _core_radii
    lnxg = np.linspace(np.log(1e-3), np.log(4.2), 400)
    lnMg, zg = np.log(np.array([1e13, 1e14, 1e15])), np.array([0.2, 0.4])
    sg, A, B, b = np.array([0.5, 0.6, 0.7]), 1e15, 1e13, 3e13
    one = A * np.exp(-np.exp(2 * lnxg)[None, None, :] / 2 / sg[:, None, None]**2) * np.ones((1, zg.size, 1)) + 1e-30
    exact = sg * np.sqrt(2 * np.log(A / B))
    tab1h, tabd = np.log(one), np.log(one + B + b)
    got = _core_radii(lnMg, zg, lnxg, tabd, tab1h, b, lnMg, np.array([0.2, 0.3, 0.4]), 4.0)
    np.testing.assert_allclose(got, exact, rtol = 2e-3)
    mid = _core_radii(lnMg, zg, lnxg, tabd, tab1h, b, np.array([0.5 * (lnMg[0] + lnMg[1])]), np.array([0.3]), 4.0)
    np.testing.assert_allclose(mid, 0.5 * (exact[0] + exact[1]), rtol = 2e-3)
    np.testing.assert_array_equal(_core_radii(lnMg, zg, lnxg, np.log(one + b), tab1h, b, lnMg, np.full(3, 0.3), 4.0), 4.0)


class DummyFloorGaussian(FloorGaussian):
    """FloorGaussian with an extra parameter `dummy` that does not change it (an extra halo property for the model's table)."""

    def __init__(self, width, floor, dummy = 1.0, **kwargs):
        self.dummy = dummy
        super().__init__(width, floor, **kwargs)


def test_corrections_extra_properties():
    #A model tabulated with an extra halo property: the model correction warns that it depends on mass and redshift only, builds its
    #tables at the median property of the halos near each node, restores the profiles' parameters, and (the property here not
    #changing the profiles) gives the map of the same model without the property. The node medians, and the catalog median where a
    #node has no halos
    from BaryonForge.Runners.HealpixRunner import BaryonifyShell as BS
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    NSIDE, M, z_h = 128, 1e15, 0.3
    z_lo, z_hi    = 0.28, 0.32
    chi_lo, chi_hi = ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([z_lo, z_hi])))
    chi_h  = ccl.comoving_radial_distance(cosmo, 1/(1 + z_h))
    rho_m  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    floor  = (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3) - 2*M) / (4*np.pi*chi_h**2)
    def model(cls, **other):
        DMO, DMB = cls(1.5, floor), cls(2.5, floor)
        DMO.DarkMatter = cls(1.5, 0.0)
        for P in (DMO, DMB, DMO.DarkMatter): P.set_parameter('proj_cutoff', (chi_hi - chi_lo)/2)
        D = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=4)
        D.setup_interpolator(z_min=0.25, z_max=0.35, N_samples_z=3, M_min=M/1.2, M_max=M*1.2, N_samples_Mass=3,
                             R_min=1e-3, R_max=60, N_samples_R=600, verbose=False, **other)
        return D
    ras  = [30.0, 30.0 + np.degrees(3.0 / chi_h)]
    vec  = np.stack(hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE))), axis = 1)
    dmo  = np.full(vec.shape[0], floor * (4*np.pi/vec.shape[0]) * chi_h**2)
    for ra in ras:
        R    = np.arccos(np.clip(vec @ hp.ang2vec(ra, 10.0, lonlat=True), -1, 1)) * chi_h
        dmo += M / (2*np.pi*1.5**2) * np.exp(-R**2/2/1.5**2) * (4*np.pi/vec.shape[0]) * chi_h**2
    def run(D, **cols):
        cat   = bfg.HaloLightConeCatalog(ras, [10.0, 10.0], [M, M], [z_h, z_h], params.copy(), **cols)
        shell = bfg.LightconeShell(map=dmo, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
        return bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=D, verbose=False, use_corrections=True).process()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plain = run(model(FloorGaussian))
    Dd = model(DummyFloorGaussian, other_params = {'dummy': [0.5, 1.0, 1.5]})
    with pytest.warns(UserWarning, match = 'halo mass and redshift only'):
        extra = run(Dd, dummy = np.array([0.7, 1.3]))
    np.testing.assert_allclose(extra, plain, rtol = 0, atol = 1e-9 * dmo.max())
    assert Dd.DMO.dummy == 1.0 and Dd.DMO.DarkMatter.dummy == 1.0
    H = {'M': np.array([1e13, 1.1e13, 1e14, 1e14]), 'a': np.full(4, 1/1.3), 'other': {'dummy': np.array([1.0, 3.0, 7.0, 9.0])}}
    med = BS._node_medians(None, H, ['dummy'], np.log(np.array([1e13, 1e14, 1e15])), np.array([0.3, 0.4]))['dummy']
    np.testing.assert_allclose(med[:, 0], [2.0, 8.0, 5.0])
    np.testing.assert_allclose(med[:, 1], 5.0)


def test_displacement_pairs_match_batch():
    #The model's pair reader (table coordinates once per catalog, one kernel per call) gives exactly the batched readout,
    #including radii at 0 and beyond the cutoff, and BaryonifyShell gives the same map with it as with the batched readout
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    DMO, DMB = FloorGaussian(1.5, 1e12), FloorGaussian(2.5, 1e12)
    DMO.DarkMatter = FloorGaussian(1.5, 0.0)
    for P in (DMO, DMB, DMO.DarkMatter): P.set_parameter('proj_cutoff', 50.0)
    Disp = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=4)
    Disp.setup_interpolator(z_min=0.2, z_max=0.4, N_samples_z=3, M_min=1e13, M_max=1e15, N_samples_Mass=4,
                            R_min=1e-3, R_max=60, N_samples_R=300, verbose=False)

    rng   = np.random.default_rng(5)
    M, a  = 10**rng.uniform(13.2, 14.8, 30), 1/(1 + rng.uniform(0.22, 0.38, 30))
    read  = Disp._displacement_pairs(M, a)
    hsel  = np.array([3, 7, 8, 21, 29])
    halo  = np.repeat(np.arange(hsel.size), 40)
    r     = rng.uniform(0, 12, halo.size); r[::17] = 0.0
    np.testing.assert_array_equal(read(r, halo, hsel), Disp._displacement_batch(r, halo, M[hsel], a[hsel]))

    NSIDE   = 128
    catalog = bfg.HaloLightConeCatalog(rng.uniform(20, 40, 12), rng.uniform(0, 20, 12), 10**rng.uniform(13.2, 14.8, 12),
                                       rng.uniform(0.25, 0.35, 12), params.copy())
    counts  = rng.poisson(20, hp.nside2npix(NSIDE)).astype(float)

    def run(use_reader):
        shell  = bfg.LightconeShell(map=counts, cosmo=params.copy())
        runner = bfg.BaryonifyShell(catalog, shell, epsilon_max=4, model=Disp, verbose=False)
        if not use_reader: runner._displacement_reader = lambda H, keys: None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return runner.process()

    np.testing.assert_array_equal(run(True), run(False))


def test_parallel_deposit_chunks_never_share_pixels():
    #A halo on the equator pulling the pixels within 0.6 rad towards it by up to ~10 pixels (more than the rings that a fixed
    #chunk of 64 NSIDE pixels spans): the deposit chunks (_deposit_chunks) k and k + 2, which run at once, never deposit into
    #the same pixel (a zero weight still adds), for both deposits, while the fixed chunks would
    from BaryonForge.Runners.HealpixRunner import _deposit_chunks
    NSIDE = 64
    pix   = np.arange(hp.nside2npix(NSIDE))
    v     = np.stack(hp.pix2vec(NSIDE, pix), axis = 1)
    c     = np.array([1.0, 0.0, 0.0])
    th    = np.arccos(np.clip(v @ c, -1, 1))
    t     = c[None, :] - (v @ c)[:, None] * v                              #towards the halo, along the sphere
    t    /= np.maximum(np.linalg.norm(t, axis = 1), 1e-300)[:, None]
    move  = np.where(th < 0.6, np.minimum(10 * hp.nside2resol(NSIDE), 0.9 * th), 0.0)
    new   = v + move[:, None] * t
    off   = np.ascontiguousarray(new / np.linalg.norm(new, axis = 1)[:, None] - v)
    rt    = _kernels.hp_ring_tables(NSIDE)

    def targets(chunk, cubic):
        if cubic:
            cp, cw = np.empty((chunk.size, 16), np.int64), np.empty((chunk.size, 16))
            _kernels._map_weights_cubic(NSIDE, chunk, off, *rt, cp, cw)
        else:
            th, ph = hp.vec2ang(v[chunk] + off[chunk])
            cp     = hp.get_interp_weights(NSIDE, th, ph)[0].T
        return set(cp.ravel())

    def shared(chunks, cubic):
        t = [targets(c, cubic) for c in chunks]
        return any(t[k] & t[k + 2] for k in range(len(t) - 2))

    for cubic in (False, True):
        chunks = _deposit_chunks(pix, NSIDE, np.linalg.norm(off, axis = 1).max(), cubic, min_size = 0)
        assert len(chunks) >= 3 and not shared(chunks, cubic)
        assert shared(np.array_split(pix, pix.size // (64 * NSIDE)), cubic)


def test_invalid_halos_raise():
    #A halo with a non-finite mass, or at the observer (z = 0: its cutout would be the whole sky), raises a clear error
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    shell  = bfg.LightconeShell(map=np.ones(hp.nside2npix(16)), cosmo=params.copy())
    for M, z in ((np.nan, 0.3), (1e14, 0.0)):
        cat = bfg.HaloLightConeCatalog([30.0], [10.0], [M], [z], params.copy())
        with pytest.raises(ValueError, match = 'non-finite'):
            bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=GaussianProfile(), verbose=False).process()


def test_corrections_need_consistent_profiles():
    #The corrections' one-halo profile (DMO.DarkMatter) must be a component of the DMO profile, and their result must not
    #depend on n_jobs, also for a map whose sums are not exact in floating point
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    NSIDE, M, z_h  = 128, 1e15, 0.3
    z_lo, z_hi     = 0.28, 0.32
    chi_lo, chi_hi = ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([z_lo, z_hi])))
    chi_h  = ccl.comoving_radial_distance(cosmo, 1/(1 + z_h))
    rho_m  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
    floor  = (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3) - M) / (4*np.pi*chi_h**2)
    vec    = np.stack(hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE))), axis = 1)
    R      = np.arccos(np.clip(vec @ hp.ang2vec(30.0, 10.0, lonlat=True), -1, 1)) * chi_h
    dmo    = (floor + M / (2*np.pi*1.5**2) * np.exp(-R**2/2/1.5**2)) * (4*np.pi/vec.shape[0]) * chi_h**2
    dmo   *= 1 + 1e-3 * np.random.default_rng(2).normal(size = dmo.size)       #(not exact sums)
    cat    = bfg.HaloLightConeCatalog([30.0], [10.0], [M], [z_h], params.copy())

    def run(width_1h, n_jobs = 1):
        DMO, DMB = FloorGaussian(1.5, floor), FloorGaussian(2.5, floor)
        DMO.DarkMatter = FloorGaussian(width_1h, 0.0)
        for P in (DMO, DMB, DMO.DarkMatter): P.set_parameter('proj_cutoff', (chi_hi - chi_lo)/2)
        D = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=4)
        D.setup_interpolator(z_min=0.25, z_max=0.35, N_samples_z=3, M_min=M/1.2, M_max=M*1.2, N_samples_Mass=3,
                             R_min=1e-3, R_max=60, N_samples_R=600, verbose=False)
        shell = bfg.LightconeShell(map=dmo, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=D, verbose=False, n_jobs=n_jobs, use_corrections=True).process()

    with pytest.raises(ValueError, match = 'one-halo component'):
        run(0.5)                                                                #(denser than the DMO profile at its centre)
    assert np.array_equal(run(1.5), run(1.5, n_jobs = 3))


def test_pixel_window_checks():
    #The whole-pixel transport should use profiles convolved with the pixel window (a warning otherwise, or for another NSIDE); the
    #corrections integrate the unconvolved profiles over the pixels, so ConvolvedProfile is an error there (it applies the window twice)
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    NSIDE  = 64
    shell  = bfg.LightconeShell(map=np.ones(hp.nside2npix(NSIDE)), cosmo=params.copy(), z_min=0.28, z_max=0.32)
    cat    = bfg.HaloLightConeCatalog([30.0], [10.0], [1e14], [0.3], params.copy())
    DMO, DMB = FloorGaussian(1.5, 0.0), FloorGaussian(2.5, 0.0)
    DMO.DarkMatter = FloorGaussian(1.5, 0.0)
    model  = lambda pix: bfg.Baryonification2D(*[(bfg.ConvolvedProfile(P, pix) if pix else P) for P in (DMO, DMB)], cosmo=cosmo, epsilon_max=4)
    make   = lambda D, **kw: bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=D, verbose=False, **kw)

    with pytest.raises(ValueError, match = 'ConvolvedProfile'):
        make(model(bfg.HealPixel(NSIDE)), use_corrections=True)
    with pytest.warns(UserWarning, match = 'pixel window'):
        make(model(None))
    with pytest.warns(UserWarning, match = r'HealPixel\(32\)'):
        make(model(bfg.HealPixel(32)))

    D, D0 = model(bfg.HealPixel(NSIDE)), model(None)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        make(D)                                                             #the whole-pixel transport with the pixel window
        make(D0, use_corrections=True)                                      #the corrections with unconvolved profiles
