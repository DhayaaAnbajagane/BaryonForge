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
    test_subpixel_tracers_structure: checks tracer counts (16 / 4 / 1), mass split, and profile weighting.
    test_subpixel_tracers_null_and_conservation: checks zero displacement is exact, and mass is conserved.
    test_subpixel_tracers_match_high_resolution: checks tracers are closer than whole pixels to a 4x NSIDE reference.
    test_subpixel_tracer_levels_structure: checks configurable rings/levels (eg. 64 / 16 / 4 tracers) and validation.
    test_deeper_and_wider_tracers_converge: checks deeper / wider subdivisions get closer to finer references.
    test_model_correction_recovers_exact_model_halo: checks the model correction removes whole-pixel transport errors.
    test_cross_term_conserves_mass: checks the cross term adds no net mass, for 3D and projected-only pairs.
    test_core_radii_crossover: checks the halos' core radius (one-halo / two-halo-excess crossover) on analytic tables.
    test_model_correction_extra_properties: checks the correction with extra halo properties (warning, median per table node).
    test_displacement_pairs_match_batch: checks the model's pair reader equals its batched readout, in the runner too.
    test_cubic_deposit_weights: checks the cubic deposit's weights (sum 1, exact at pixel centres, bilinear near the poles).
    test_cubic_deposit_keeps_small_scale_power: checks the bilinear deposit smooths a rotated field and the cubic one does not.
    test_deposit_option_validation: checks invalid deposit settings are refused.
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


class SmallOutwardDisplacement:
    """Sub-pixel radial displacement, 0.2 r exp(-r / 1 Mpc), varying strongly within a pixel near the halo center."""

    def displacement(self, r, M, a):
        r = np.atleast_1d(r)
        return 0.2 * r * np.exp(-r / 1.0)


class ZeroDisplacement:
    def displacement(self, r, M, a):
        return np.zeros_like(np.atleast_1d(r), dtype = float)


def _tracer_runner(NSIDE, original, model, **kwargs):
    cosmology_parameters = bfg.utils.build_cosmodict(_cosmology())
    catalog = bfg.HaloLightConeCatalog([30.0], [10.0], [1e15], [0.3], cosmology_parameters.copy())
    shell   = bfg.LightconeShell(map=original, cosmo=cosmology_parameters.copy(), redshift=0.3)
    return bfg.BaryonifyShell(catalog, shell, epsilon_max=5, model=model, verbose=False, **kwargs)


def test_subpixel_tracers_structure():
    NSIDE    = 256
    original = np.random.default_rng(3).uniform(1, 2, hp.nside2npix(NSIDE))
    center   = hp.ang2pix(NSIDE, 30.0, 10.0, lonlat=True)
    nbrs     = hp.get_all_neighbours(NSIDE, center)

    for profile in [None, GaussianProfile()]:
        runner = _tracer_runner(NSIDE, original, ZeroDisplacement(), subpixel_tracers=True, tracer_profile=profile)
        cosmo  = _cosmology()
        D_a    = lambda z: ccl.angular_diameter_distance(cosmo, 1/(1 + np.asarray(z)))
        H      = runner._halo_table(cosmo, D_a, [])
        start, count, parent, vec, mass = runner._tracers(cosmo, H, NSIDE, original)

        assert count[center] == 16 and np.all(count[nbrs] == 4) and np.sum(count > 0) == 9
        np.testing.assert_allclose(np.bincount(parent, weights = mass, minlength = original.size)[count > 0], original[count > 0])
        #Tracers lie inside their parent pixel
        np.testing.assert_array_equal(hp.vec2pix(NSIDE, *vec.T), parent)

        w = mass[start[center]:start[center] + 16] / original[center]
        if profile is None:
            np.testing.assert_allclose(w, 1/16)
        else: #The Gaussian (width 0.3 Mpc, below the ~0.9 Mpc pixel) puts more mass in tracers nearer the halo center
            sep = np.arccos(np.clip(vec[start[center]:start[center] + 16] @ hp.ang2vec(30.0, 10.0, lonlat=True), -1, 1))
            near = sep <= np.median(sep)
            assert w[near].sum() > 1.5 * w[~near].sum()


def test_subpixel_tracers_null_and_conservation():
    NSIDE    = 512
    original = np.random.default_rng(4).uniform(1, 2, hp.nside2npix(NSIDE))
    still = _tracer_runner(NSIDE, original, ZeroDisplacement(), subpixel_tracers=True, tracer_profile=GaussianProfile()).process()
    #Not bit-exact: inside a cutout, a zero displacement still gives ~1e-17 unit-vector offsets (normalization), and
    #healpy's bilinear weights at a pixel center leak ~1e-10, as for the whole-pixel method
    np.testing.assert_allclose(still, original, rtol = 1e-8, atol = 0)

    moved = _tracer_runner(NSIDE, original, SmallOutwardDisplacement(), subpixel_tracers=True, tracer_profile=GaussianProfile()).process()
    assert moved.sum() == pytest.approx(original.sum(), rel = 1e-12)
    assert np.any(moved != original)


def test_subpixel_tracers_match_high_resolution():
    #A uniform map, so equal tracer weights match the mass distribution within each pixel exactly
    NSIDE    = 512
    original = np.ones(hp.nside2npix(NSIDE))
    plain    = _tracer_runner(NSIDE, original, SmallOutwardDisplacement()).process()
    tracers  = _tracer_runner(NSIDE, original, SmallOutwardDisplacement(), subpixel_tracers=True).process()

    #Reference: the same displacement applied at 4x the resolution, with the mass summed back to NSIDE
    fine      = _tracer_runner(4*NSIDE, hp.ud_grade(original, 4*NSIDE, power=-2), SmallOutwardDisplacement()).process()
    reference = hp.ud_grade(fine, NSIDE, power=-2)

    center = hp.ang2pix(NSIDE, 30.0, 10.0, lonlat=True)
    near   = np.concatenate([[center], hp.get_all_neighbours(NSIDE, center)])
    err_tracers = np.abs(tracers[near] - reference[near]).sum()
    err_plain   = np.abs(plain[near]   - reference[near]).sum()
    assert err_tracers < 0.5 * err_plain


def test_subpixel_tracer_levels_structure():
    NSIDE    = 256
    original = np.random.default_rng(5).uniform(1, 2, hp.nside2npix(NSIDE))
    center   = hp.ang2pix(NSIDE, 30.0, 10.0, lonlat=True)
    ring1    = hp.get_all_neighbours(NSIDE, center)
    region2  = np.unique(np.concatenate([[center], ring1, hp.get_all_neighbours(NSIDE, ring1).ravel()]))
    ring2    = np.setdiff1d(region2, np.concatenate([[center], ring1]))

    runner = _tracer_runner(NSIDE, original, ZeroDisplacement(), subpixel_tracers=True, tracer_levels=(3, 2, 1))
    cosmo  = _cosmology()
    D_a    = lambda z: ccl.angular_diameter_distance(cosmo, 1/(1 + np.asarray(z)))
    H      = runner._halo_table(cosmo, D_a, [])
    start, count, parent, vec, mass = runner._tracers(cosmo, H, NSIDE, original)
    assert count[center] == 64 and np.all(count[ring1] == 16) and np.all(count[ring2] == 4)
    assert np.sum(count > 0) == region2.size
    np.testing.assert_allclose(np.bincount(parent, weights = mass, minlength = original.size)[count > 0], original[count > 0])
    np.testing.assert_array_equal(hp.vec2pix(NSIDE, *vec.T), parent)

    for bad in [(1, 2), (0,), (), (2, -1)]:
        with pytest.raises(ValueError):
            _tracer_runner(NSIDE, original, ZeroDisplacement(), subpixel_tracers=True, tracer_levels=bad)


class BroadOutwardDisplacement:
    """Radial displacement 0.2 r exp(-r / 3 Mpc), still varying within the pixels two rings from the halo center."""

    def displacement(self, r, M, a):
        r = np.atleast_1d(r)
        return 0.2 * r * np.exp(-r / 3.0)


def test_deeper_and_wider_tracers_converge():
    def error(NSIDE, factor, levels, model):
        original  = np.ones(hp.nside2npix(NSIDE))
        fine      = _tracer_runner(factor*NSIDE, hp.ud_grade(original, factor*NSIDE, power=-2), model).process()
        reference = hp.ud_grade(fine, NSIDE, power=-2)
        center    = hp.ang2pix(NSIDE, 30.0, 10.0, lonlat=True)
        ring1     = hp.get_all_neighbours(NSIDE, center)
        near      = np.unique(np.concatenate([[center], ring1, hp.get_all_neighbours(NSIDE, ring1).ravel()]))
        out = {}
        for L in levels:
            m = _tracer_runner(NSIDE, original, model, subpixel_tracers=True, tracer_levels=L).process() if L else \
                _tracer_runner(NSIDE, original, model).process()
            out[L] = np.abs(m[near] - reference[near]).sum()
        print(NSIDE, factor, type(model).__name__, out)
        return out

    #Wider: with a displacement that varies within the second ring, subdividing it brings the map closer to the 4x reference
    wide = error(512, 4, [None, (2, 1), (2, 1, 1)], BroadOutwardDisplacement())
    assert wide[(2, 1, 1)] < wide[(2, 1)] < wide[None]
    #Deeper: 8x / 4x subdivision is closer to the 8x reference than 4x / 2x
    deep = error(256, 8, [None, (2, 1), (3, 2)], SmallOutwardDisplacement())
    assert deep[(3, 2)] < deep[(2, 1)] < deep[None]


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


def test_model_correction_recovers_exact_model_halo():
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

        def run(**kw):
            shell = bfg.LightconeShell(map=original, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                return bfg.BaryonifyShell(catalog, shell, epsilon_max=4, model=Disp, verbose=False, **kw).process()

        near  = hp.query_disc(NSIDE, hp.ang2vec(30.0, 10.0, lonlat=True), 8.0 / chi_h)
        err   = lambda m: np.abs(m[near] - exact[near]).sum()
        plain = err(run())
        corr  = err(run(model_correction=True))
        cubic = err(run(model_correction=True, deposit='cubic'))   #the correction uses the map's deposit
        print('z', z_h, 'plain', plain, 'corrected', corr, 'corrected (cubic deposit)', cubic)
        assert corr < 0.1 * plain
        assert cubic < 0.1 * plain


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
    def run(idx, zs, **kw):
        cat   = bfg.HaloLightConeCatalog([ras[i] for i in idx], [10.0] * len(idx), [M] * len(idx), [zs[i] for i in idx], params.copy())
        shell = bfg.LightconeShell(map=dmo, cosmo=params.copy(), z_min=z_lo, z_max=z_hi)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            R = bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=Disp, verbose=False, model_correction=True, correction_level=2, **kw)
            out = R.process()
        assert np.isfinite(out).all()
        return R.correction_net_mass, out
    for zs in ([z_h, z_h], [0.285, 0.315]):                                #near in 3D; ~110 Mpc apart along the line of sight
        for dep in ('bilinear', 'cubic'):
            pair = run([0, 1], zs, deposit=dep)[0]
            assert abs(pair - run([0], zs, deposit=dep)[0] - run([1], zs, deposit=dep)[0]) < 1e-9 * dmo.sum()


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


def test_deposit_option_validation():
    cosmo  = _cosmology()
    params = bfg.utils.build_cosmodict(cosmo)
    shell  = bfg.LightconeShell(map=np.ones(hp.nside2npix(8)), cosmo=params.copy())
    cat    = bfg.HaloLightConeCatalog([30.0], [10.0], [1e14], [0.3], params.copy())
    with pytest.raises(ValueError):
        bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=None, verbose=False, deposit='quartic')
    with pytest.raises(ValueError):
        bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=None, verbose=False, deposit='cubic', subpixel_tracers=True)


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


def test_model_correction_extra_properties():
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
        return bfg.BaryonifyShell(cat, shell, epsilon_max=4, model=D, verbose=False, model_correction=True, correction_level=2).process()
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
