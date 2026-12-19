import numpy as np
import pyccl as ccl
from scipy.integrate import simpson
from .halomodel import _check_triangles, _K_ANCHORS

__all__ = ['bin_averaged_bispectrum', 'angular_bispectrum']


def _check_bins(bins, name):
    #Bins are [lo, hi) intervals, with shape (2,) for a single bin or (N_bins, 2)
    bins = np.atleast_2d(np.asarray(bins, dtype = float))
    if (bins.ndim != 2) or (bins.shape[1] != 2):
        raise ValueError(f"{name} must have shape (2,) or (N_bins, 2).")
    if np.any(bins[:, 0] < 0) or np.any(bins[:, 1] <= bins[:, 0]):
        raise ValueError(f"{name} must satisfy 0 <= lo < hi for every bin.")
    return bins


def _continuum_triangles(b1, b2, b3, n_quad):
    #Gauss-Legendre quadrature of int dk1 dk2 dk3 k1 k2 k3 over the bin, where the k3
    #interval is clipped to the triangle inequality |k1 - k2| <= k3 <= k1 + k2.
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = (x + 1) / 2, w / 2

    k1 = b1[0] + (b1[1] - b1[0]) * x
    k2 = b2[0] + (b2[1] - b2[0]) * x
    k1, k2 = np.meshgrid(k1, k2, indexing = 'ij')
    w12    = np.outer(w * (b1[1] - b1[0]), w * (b2[1] - b2[0]))

    lo = np.maximum(b3[0], np.abs(k1 - k2))
    hi = np.minimum(b3[1], k1 + k2)
    ok = hi > lo

    k1, k2, w12, lo, hi = k1[ok], k2[ok], w12[ok], lo[ok], hi[ok]
    k3  = lo[:, None] + (hi - lo)[:, None] * x[None, :]
    wt  = w12[:, None] * (hi - lo)[:, None] * w[None, :] * k1[:, None] * k2[:, None] * k3
    k1, k2 = [np.broadcast_to(k[:, None], k3.shape) for k in (k1, k2)]

    return k1.ravel(), k2.ravel(), k3.ravel(), wt.ravel()


class _ShellSampler(object):
    #Uniform sampling of integer vectors n with lo <= |n| < hi (in units of the fundamental mode).
    #Each (nx, ny) column contains a known number of valid nz, so a column is drawn with probability
    #proportional to that count, and then nz uniformly within the column.

    def __init__(self, lo, hi):

        #Slightly lower the squared radii so that lo is inclusive and hi exclusive, despite round-off
        Rlo2, Rhi2 = lo**2 * (1 - 1e-10), hi**2 * (1 - 1e-10)
        nmax   = int(np.ceil(hi))
        ax     = np.arange(-nmax, nmax + 1)
        nx, ny = [n.ravel() for n in np.meshgrid(ax, ax, indexing = 'ij')]
        n2     = nx**2 + ny**2

        #Largest nz >= 0 with n2 + nz^2 < Rhi2, and smallest nz >= 0 with n2 + nz^2 >= Rlo2
        zmax = np.floor(np.sqrt(np.clip(Rhi2 - n2, 0, None))).astype(int)
        zmax = np.where(n2 + zmax**2 >= Rhi2, zmax - 1, zmax)
        zmin = np.ceil(np.sqrt(np.clip(Rlo2 - n2, 0, None))).astype(int)
        zmin = np.where(n2 + (zmin - 1)**2 >= Rlo2, zmin - 1, zmin)
        zmin = np.clip(zmin, 0, None)

        Nz   = np.clip(zmax - zmin + 1, 0, None)
        cnt  = np.where(zmin == 0, 2 * Nz - 1, 2 * Nz)
        cnt  = np.clip(cnt, 0, None)
        keep = cnt > 0

        if not np.any(keep):
            raise ValueError(f"No modes with {lo} <= |k|/k_f < {hi}.")

        self.nx, self.ny, self.zmin, self.zmax = nx[keep], ny[keep], zmin[keep], zmax[keep]
        self.cdf = np.cumsum(cnt[keep]) / np.sum(cnt[keep])


    def __call__(self, rng, size):

        c  = np.searchsorted(self.cdf, rng.random(size), side = 'right')
        c  = np.minimum(c, self.cdf.size - 1)
        z0 = self.zmin[c]
        Nz = self.zmax[c] - z0 + 1
        r  = np.floor(rng.random(size) * np.where(z0 == 0, 2 * Nz - 1, 2 * Nz)).astype(int)

        #Columns that include nz = 0 have nz in [-zmax, zmax]. Others have +/- [zmin, zmax].
        nz = np.where(z0 == 0, r - self.zmax[c], np.where(r < Nz, 1, -1) * (z0 + r % Nz))
        return np.stack([self.nx[c], self.ny[c], nz], axis = -1)


def _discrete_triangles(b1, b2, b3, kf, n_samples, rng, max_draws):
    #Uniform samples of the closed triangles (q1, q2, q3 = -q1 - q2) of integer wavevectors,
    #by drawing q1 and q2 uniformly from their shells and keeping those with q3 in its shell.
    s1, s2 = _ShellSampler(*(b1 / kf)), _ShellSampler(*(b2 / kf))
    Rlo2, Rhi2 = (b3[0] / kf)**2 * (1 - 1e-10), (b3[1] / kf)**2 * (1 - 1e-10)

    out, Nacc, Ndraw = [], 0, 0
    while (Nacc < n_samples) and (Ndraw < max_draws):
        size = min(max(4 * n_samples, 100_000), max_draws - Ndraw)
        q1   = s1(rng, size)
        q2   = s2(rng, size)
        q3   = np.sum((q1 + q2)**2, axis = -1)
        ok   = (q3 >= Rlo2) & (q3 < Rhi2)
        out.append(np.stack([np.sum(q1[ok]**2, axis = -1), np.sum(q2[ok]**2, axis = -1), q3[ok]]))
        Nacc  += np.sum(ok)
        Ndraw += size

    if Nacc == 0:
        raise ValueError(f"No closed triangles found for the bin {b1}, {b2}, {b3} after {Ndraw} draws.")

    k1, k2, k3 = np.sqrt(np.concatenate(out, axis = -1)[:, :n_samples]) * kf
    return k1, k2, k3, np.ones_like(k1)


def bin_averaged_bispectrum(b_of_k, k1_bins, k2_bins, k3_bins, *, method = 'continuum',
                            n_quad = 8, boxsize = None, n_samples = 2000, seed = None,
                            max_draws = 100_000_000):

    """Averages a bispectrum over triangle bins, as measured by bispectrum estimators
    that sum over all closed triangles :math:`\\mathbf{q}_1 + \\mathbf{q}_2 + \\mathbf{q}_3 = 0`
    with :math:`q_i` in the bin :math:`[k_{i, \\rm lo}, k_{i, \\rm hi})`,

    .. math::
       \\bar{B} = \\frac{\\sum_{\\rm triangles} B(q_1, q_2, q_3)}{N_{\\rm triangles}}.

    Two methods are available:

    - ``'continuum'``: the infinite-volume limit, where the density of triangles is
      :math:`8\\pi^2 k_1 k_2 k_3\\,dk_1\\,dk_2\\,dk_3`. The average is computed with Gauss-Legendre
      quadrature in :math:`k_1, k_2` and in :math:`k_3`, with the :math:`k_3` interval clipped
      to the triangle inequality, :math:`|k_1 - k_2| \\leq k_3 \\leq k_1 + k_2`.
    - ``'discrete'``: the average over the discrete modes :math:`\\mathbf{q} = k_f\\mathbf{n}` of a
      periodic box of side ``boxsize``, with :math:`k_f = 2\\pi/L` and integer :math:`\\mathbf{n}`,
      as measured by FFT-based estimators. The average is estimated from ``n_samples`` triangles
      drawn uniformly (with replacement) from all closed triangles in the bin, so it converges to
      the exact discrete average. This matters for bins with few modes, e.g. near the fundamental
      mode. The bins should be below the Nyquist frequency of the estimator's grid. The memory
      and time of the sampler grow as :math:`(k_{\\rm hi}/k_f)^2`, and the two methods agree
      once the bins contain many modes, so use ``'continuum'`` on small scales.

    Parameters
    ----------
    b_of_k : callable
        the bispectrum, with signature ``b_of_k(k1, k2, k3)`` for 1D arrays of triangle sides in
        comoving :math:`{\\rm Mpc}^{-1}`. The output can have any shape, as long as its last axis
        runs over the triangles, e.g.
        ``lambda k1, k2, k3 : halomod_bispectrum(cosmo, hmc, k1, k2, k3, a, prof, low_mem = True)``.
        All samples of all bins are passed in a single call.
    k1_bins, k2_bins, k3_bins : array_like
        the edges :math:`[k_{\\rm lo}, k_{\\rm hi})` of each leg, in comoving :math:`{\\rm Mpc}^{-1}`,
        with shape ``(N_bins, 2)``, or ``(2,)`` for a single bin.
    method : str
        either ``'continuum'`` (default) or ``'discrete'``.
    n_quad : int
        number of Gauss-Legendre nodes along each of the three sides, for the ``'continuum'`` method.
        Default is 8.
    boxsize : float
        side of the box in comoving Mpc, required for the ``'discrete'`` method.
    n_samples : int
        number of triangles sampled per bin for the ``'discrete'`` method. Default is 2000.
    seed : int or None
        seed of the random number generator for the ``'discrete'`` method.
    max_draws : int
        maximum number of candidate triangles drawn per bin for the ``'discrete'`` method.
        If fewer than ``n_samples`` triangles are accepted, the average uses the accepted ones,
        and an error is raised if there are none.

    Returns
    -------
    B : ndarray
        the bin-averaged bispectrum, with the shape of the output of ``b_of_k`` except that
        its last axis runs over the ``N_bins`` bins. Passing
        ``b_of_k = lambda k1, k2, k3 : np.stack([k1, k2, k3])`` returns the mean
        triangle sides of each bin.
    """

    bins = [_check_bins(b, n) for b, n in zip([k1_bins, k2_bins, k3_bins], ['k1_bins', 'k2_bins', 'k3_bins'])]
    bins = np.broadcast_arrays(*bins)
    Nbin = bins[0].shape[0]

    if method == 'continuum':
        samples = [_continuum_triangles(bins[0][i], bins[1][i], bins[2][i], n_quad) for i in range(Nbin)]
        empty   = [i for i in range(Nbin) if samples[i][0].size == 0]
        if len(empty) > 0:
            raise ValueError(f"Bins {empty} contain no closed triangles.")

    elif method == 'discrete':
        if boxsize is None:
            raise ValueError("boxsize is required for method = 'discrete'.")
        kf  = 2 * np.pi / boxsize
        rng = np.random.default_rng(seed)
        samples = [_discrete_triangles(bins[0][i], bins[1][i], bins[2][i], kf, n_samples, rng, max_draws) for i in range(Nbin)]

    else:
        raise ValueError(f"method must be 'continuum' or 'discrete', not '{method}'.")

    k1, k2, k3, w = [np.concatenate([s[j] for s in samples]) for j in range(4)]
    ind = np.repeat(np.arange(Nbin), [s[0].size for s in samples])

    B   = np.asarray(b_of_k(k1, k2, k3))
    out = np.zeros(B.shape[:-1] + (Nbin,))
    for i in range(Nbin):
        m = ind == i
        out[..., i] = np.sum(B[..., m] * w[m], axis = -1) / np.sum(w[m])

    return out


def _limber_weight(tracer, ell, chi, a):
    #The tracer's factor in the Limber integrand at (ell, chi), following pyccl's angular_cl:
    #sum over the tracer's contributions of kernel(chi) * f_ell(ell) * transfer(k, a),
    #with k = (ell + 1/2)/chi, and an extra (ell + 1/2)^-2 for contributions with der_bessel = -1.
    L   = ell + 0.5
    K   = tracer.get_kernel(chi)
    f   = tracer.get_f_ell(ell)
    T   = tracer.get_transfer(np.log(L / chi), a)
    der = tracer.get_bessel_derivative()

    out = 0
    for c in range(len(der)):
        g   = 1 / L**2 if der[c] == -1 else 1
        out = out + K[c] * f[c] * T[c] * g
    return out


def angular_bispectrum(cosmo, tracer1, tracer2, tracer3, ell1, ell2, ell3, b_of_k_a, *,
                       chi_min = None, chi_max = None, n_chi = 256):

    """Computes the angular (harmonic-space) bispectrum of three tracers in the
    Limber approximation, following the conventions of :func:`pyccl.cells.angular_cl`,

    .. math::
       b_{\\ell_1\\ell_2\\ell_3} = \\int \\frac{d\\chi}{\\chi^4}\\,
       \\prod_{i = 1}^{3} W_i(\\ell_i, \\chi)\\;B\\left(k_i = \\frac{\\ell_i + 1/2}{\\chi}, a(\\chi)\\right),

    where :math:`W_i` is the same factor that tracer :math:`i` contributes to the power spectrum,
    :math:`C_\\ell = \\int d\\chi/\\chi^2\\,W_1 W_2\\,P`. That is, each of the tracer's contributions
    gives its radial kernel, times its :math:`\\ell`-dependent prefactor (``get_f_ell``) and
    its transfer function at :math:`(k_i, a)`, and contributions with ``der_bessel = -1``
    (e.g. weak lensing) are further divided by :math:`(\\ell_i + 1/2)^2`.
    Here :math:`b_{\\ell_1\\ell_2\\ell_3}` is the reduced (or flat-sky) bispectrum. The full-sky,
    angle-averaged bispectrum is
    :math:`B_{\\ell_1\\ell_2\\ell_3} = \\sqrt{(2\\ell_1 + 1)(2\\ell_2 + 1)(2\\ell_3 + 1)/4\\pi}
    \\begin{pmatrix}\\ell_1 & \\ell_2 & \\ell_3\\\\ 0 & 0 & 0\\end{pmatrix} b_{\\ell_1\\ell_2\\ell_3}`.

    The 3D bispectrum must be in the units expected by the tracers, as for the power spectrum
    used in :func:`pyccl.cells.angular_cl`. For example, the matter bispectrum is used with
    lensing or number-count tracers, and :class:`pyccl.tracers.tSZTracer` expects the physical
    electron pressure in :math:`{\\rm eV\\,cm^{-3}}`.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    tracer1, tracer2, tracer3 : :class:`~pyccl.tracers.Tracer`
        the tracers of the legs with multipoles ``ell1``, ``ell2`` and ``ell3``. These follow the
        order of the profiles in the 3D bispectrum, e.g. ``prof``, ``prof2`` and ``prof3`` in
        :func:`~BaryonForge.utils.halomodel.halomod_bispectrum`.
    ell1, ell2, ell3 : float or array_like
        multipoles of the triangles, one entry per triangle. They must form closed triangles.
    b_of_k_a : callable
        the 3D bispectrum, with signature ``b_of_k_a(k1, k2, k3, a)`` for 1D arrays of triangle
        sides in comoving :math:`{\\rm Mpc}^{-1}` and a scalar scale factor, returning an array
        with one entry per triangle, e.g.
        ``lambda k1, k2, k3, a : halomod_bispectrum(cosmo, hmc, k1, k2, k3, a, prof)``.
        It is called once for every :math:`\\chi` sample.
    chi_min, chi_max : float or None
        integration range in comoving Mpc. By default, ``chi_min`` is the smallest ``chi_min`` of the
        three tracers, but at least :math:`(\\ell_{\\rm min} + 1/2) / (100\\,{\\rm Mpc}^{-1})`, and
        ``chi_max`` is the smallest ``chi_max`` of the three tracers (the product of the kernels
        vanishes beyond it). Set ``chi_max`` to exclude redshifts where ``b_of_k_a`` is not valid
        (e.g. the halo model at the very high redshifts of the CMB lensing kernel).
    n_chi : int
        number of samples of the integral, which uses Simpson's rule on a logarithmic grid in
        :math:`\\chi`. Default is 256.

    Returns
    -------
    b : float or ndarray
        reduced angular bispectrum, one entry per triangle.
    """

    L1, L2, L3 = _check_triangles(ell1, ell2, ell3)
    tracers    = [tracer1, tracer2, tracer3]
    ells       = [L1, L2, L3]

    if chi_min is None:
        #Kernels vanish below their chi_min, but the tracer's chi_min can be large for kernels
        #that are small (yet non-zero) at low chi. So use the smallest one, which is always safe.
        chis    = [t.chi_min for t in tracers if t.chi_min is not None]
        chi_min = max([min(chis + [np.inf]), (np.min(ells) + 0.5) / _K_ANCHORS[1]])
    if chi_max is None:
        chis    = [t.chi_max for t in tracers if t.chi_max is not None]
        if len(chis) == 0:
            raise ValueError("chi_max must be provided if none of the tracers have a finite kernel range.")
        chi_max = min(chis)
    if chi_max <= chi_min:
        raise ValueError(f"chi_max = {chi_max} must be larger than chi_min = {chi_min}.")

    chi = np.geomspace(chi_min, chi_max, n_chi)
    a   = ccl.scale_factor_of_chi(cosmo, chi)

    integrand = np.zeros([n_chi, L1.size])
    for j in range(n_chi):
        k = [(L + 0.5) / chi[j] for L in ells]
        W = [_limber_weight(t, L, chi[j], a[j]) for t, L in zip(tracers, ells)]
        B = np.reshape(b_of_k_a(k[0], k[1], k[2], a[j]), L1.size)
        integrand[j] = W[0] * W[1] * W[2] * B / chi[j]**4

    #Integrate in ln(chi), so dchi = chi * dln(chi)
    out = simpson(integrand * chi[:, None], x = np.log(chi), axis = 0)

    if (np.ndim(ell1) == 0) and (np.ndim(ell2) == 0) and (np.ndim(ell3) == 0):
        out = out[0]
    return out
