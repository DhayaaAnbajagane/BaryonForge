"""BaryonifyShell with the corrections (2D) vs a stored BaryonifySnapshot result (3D), on 1/8 of the sky of a FLAMINGO shell,
for three feedback models.

tests/data/flamingo_cap_z0.4.npz was made with the recipe of examples/23_Shell_vs_Snapshot.ipynb at NSIDE = 512: the FLAMINGO
L1_m9 Planck_DMO snapshot at z = 0.4, with 0.1% of the particles and the halos of M200c > 1e13 Msun, in a shell of z = 0.375 - 0.425.
    dmo, diff_*   : particle counts of the pixels in the cap (RING order), and their change in the 3D result of each model
    mean, radius  : mean counts per pixel of the full shell (used outside the cap), radius of the cap (radians, centred on ra = 45, dec = 0)
    halos, limits : ra, dec, z, log10(M200c) of the halos in the cap as 16-bit integers between `limits`
    info          : JSON text with all the settings of the 3D runs: the model parameters (used below), cosmology, simulation files, versions,
                    and the commit of BaryonForge's main branch whose model gives exactly these results. To read it:
                    print(np.load('tests/data/flamingo_cap_z0.4.npz')['info'])
If the profiles change on purpose, the file must be remade.

Models: no AGN (not a fit: almost no gas ejection, so matter contracts), and the fits of Kovac et al. (2026) to the fiducial FLAMINGO run
and to the one with cluster gas fractions 8 sigma lower.
FLAMINGO: Schaye et al. (2023), Kugel et al. (2023); data release: Helly et al. (2026), thanks to the Virgo Consortium.
"""

import json
import os

import healpy as hp
import numpy as np
import pyccl as ccl
import pytest

import BaryonForge as bfg

FILE = os.path.join(os.path.dirname(__file__), 'data', 'flamingo_cap_z0.4.npz')


@pytest.mark.parametrize('name', ['noagn', 'fiducial', 'fgas_m8sigma'])
def test_corrected_shell_matches_flamingo_snapshot(name):
    data  = np.load(FILE)
    info  = json.loads(str(data['info']))
    cdict = info['cosmology']
    NSIDE, z_min, z_max = (info['shell'][k] for k in ('NSIDE', 'z_min', 'z_max'))
    cosmo = ccl.Cosmology(Omega_c=cdict['Omega_m'] - cdict['Omega_b'], Omega_b=cdict['Omega_b'], h=cdict['h'],
                          sigma8=cdict['sigma8'], n_s=cdict['n_s'], matter_power_spectrum='linear')

    centre, radius, mean = hp.ang2vec(45.0, 0.0, lonlat=True), float(data['radius']), float(data['mean'])
    pix      = np.sort(hp.query_disc(NSIDE, centre, radius))
    dmo      = np.full(hp.nside2npix(NSIDE), mean)
    dmo[pix] = data['dmo']
    snapshot = dmo.copy()
    snapshot[pix] += data['diff_' + name]
    lo, hi   = data['limits'].T
    ra, dec, z, logM = data['halos'] / 65535 * (hi - lo)[:, None] + lo[:, None]

    chi  = ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([z_min, z_max])))
    bpar = dict(info['models'][name]['params'], proj_cutoff=(chi[1] - chi[0])/2)
    DMO   = bfg.Profiles.Schneider25.DarkMatterOnly(**bpar)
    DMB   = bfg.Profiles.Schneider25.DarkMatterBaryon(**bpar)
    Model = bfg.Baryonification2D(DMO, DMB, cosmo=cosmo, epsilon_max=info['epsilon_max'])
    Model.setup_interpolator(z_min=z_min - 0.005, z_max=z_max + 0.005, N_samples_z=2, z_linear_sampling=True,
                             M_min=5e12, M_max=1.5*10**logM.max(), N_samples_Mass=10, R_min=1e-4, R_max=80, N_samples_R=300, verbose=False)

    Halos = bfg.HaloLightConeCatalog(ra, dec, 10**logM, z, cosmo=cdict)
    Shell = bfg.LightconeShell(map=dmo, cosmo=cdict, z_min=z_min, z_max=z_max)
    shell = bfg.BaryonifyShell(Halos, Shell, epsilon_max=info['epsilon_max'], model=Model, verbose=False, use_corrections=True).process()

    #Spectra in bins of ell, 3 degrees away from the cap's edge (the snapshot also has the halos beyond it)
    inside = np.zeros(dmo.size)
    inside[hp.query_disc(NSIDE, centre, radius - np.radians(3))] = 1
    ell    = np.arange(2*NSIDE + 1)
    edges  = np.array([60, 100, 200, 450, 580, 780, 900, 2*NSIDE])

    def spectrum(m):
        Cl = hp.anafast((m/mean - 1) * inside, lmax=2*NSIDE, iter=0)
        return np.histogram(ell, edges, weights=(2*ell + 1)*Cl)[0] / np.histogram(ell, edges, weights=2*ell + 1)[0]

    diff = 100 * (spectrum(shell) - spectrum(snapshot)) / spectrum(dmo)
    print(name, '2D - 3D [%]', np.round(diff, 3))
    #With the corrections this is at most 0.14 for the no-AGN model and 0.09 for the others. Without them (use_corrections=False) it reaches
    #4.5 (no AGN), 0.3 (fiducial), 0.75 (-8 sigma), and 6.8, 1.0, 1.9 if the corrections are not applied to their unconvolved profiles
    assert np.all(np.abs(diff) < (0.25 if name == 'noagn' else 0.15))
