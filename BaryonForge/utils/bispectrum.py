import numbers
import itertools
from contextlib import contextmanager
import numpy as np
import pyccl as ccl
from numba import njit
from scipy.fft import fht
from scipy.signal import lfilter
from scipy.integrate import simpson, trapezoid
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix, diags
from .halomodel import (_check_triangles, _squeeze_output, _Btree, _K_ANCHORS, _in_batches, _fourier_profiles,
                        _integrate_legs, _integrator_b2, halomod_bispectrum)

__all__ = ['triangle_bins', 'bin_averaged_bispectrum', 'angular_bispectrum',
           'bin_averaged_angular_bispectrum', 'angular_bispectrum_cov_G', 'angular_bispectrum_cov_NG',
           'halomod_bispectrum_response', 'angular_bispectrum_cov_SSC']

#Default largest wavenumber [1/Mpc] of the Limber integral at the smallest multipole (sets the default chi_min)
_K_MAX_LIMBER = 1e2

#The Limber integrals neglect the kernels, and their product, below this fraction of their maximum. This is evaluated at
#_N_CHI_RANGE distances (see _limber_grid)
_KERNEL_TOL, _N_CHI_RANGE = 1e-6, 20_000

#Wavenumber [1/Mpc] above which the non-Limber calculation tapers the kernels, and the distance below which it neglects the
#integrand, as a fraction of the largest taper scale of the three legs (see _FKEMBispectrum)
_K_SAFE, _X_CUT = 10, 0.2

#Number of consecutive values of the smallest multipole with a small correction for l_limber = 'auto' to stop
_N_SMALL = 3

#Number of scale factors at which the large-scale amplitudes (b_lin) are evaluated and interpolated
_N_A_BLIN = 64


def triangle_bins(edges, ordered = True, multipoles = False):

    """All triplets of bins, from a single set of bin edges, that contain closed triangles.
    The bins are :math:`[e_n, e_{n+1})`, and a triplet of bins is kept if some triangle with sides
    in those bins closes, i.e. :math:`{\\rm lo}_a < {\\rm hi}_b + {\\rm hi}_c` for every leg :math:`a`.
    For multipoles, a triplet of bins is kept if it contains a closed triangle of integer multipoles
    with an even sum (otherwise the full-sky bispectrum vanishes).
    The output can be passed as the ``k1_bins, k2_bins, k3_bins`` of :func:`bin_averaged_bispectrum` or the
    ``l1_bins, l2_bins, l3_bins`` of :func:`bin_averaged_angular_bispectrum` and of the covariances
    (:func:`angular_bispectrum_cov_G`, :func:`angular_bispectrum_cov_NG` and :func:`angular_bispectrum_cov_SSC`).

    Parameters
    ----------
    edges : array_like
        increasing bin edges (wavenumbers or multipoles), with ``N + 1`` entries for ``N`` bins.
    ordered : bool
        if ``True`` (default), only triplets with bin indices :math:`n_1 \\leq n_2 \\leq n_3`
        (e.g. for an auto-bispectrum). Otherwise, all orderings (e.g. for cross-bispectra).
    multipoles : bool
        if ``True``, the edges are multipoles, and the bins are tested for integer triangles with an
        even sum (as needed by :func:`bin_averaged_angular_bispectrum` and :func:`angular_bispectrum_cov_G`).
        Default is ``False`` (wavenumbers).

    Returns
    -------
    bins1, bins2, bins3 : ndarray
        the edges ``[lo, hi)`` of the three legs, each with shape ``(N_triangles, 2)``.
    """

    edges = np.asarray(edges, dtype = float)
    if (edges.ndim != 1) or (edges.size < 2) or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be a 1D, increasing array with at least two entries.")

    lo, hi = edges[:-1], edges[1:]
    out    = []
    for n in itertools.product(range(lo.size), repeat = 3):
        if ordered and not (n[0] <= n[1] <= n[2]): continue
        if multipoles:
            keep = _has_angular_triangle(*[np.ceil(x[list(n)]).astype(int) for x in (lo, hi)])
        else:
            #With a tolerance, so that round-off does not keep bins that only touch
            keep = all(lo[n[a]] < (hi[n[b]] + hi[n[c]]) * (1 - 1e-10) for a, b, c in [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
        if keep: out.append(n)

    n = np.array(out, dtype = int).reshape(-1, 3)
    return tuple(np.stack([lo[n[:, i]], hi[n[:, i]]], axis = 1) for i in range(3))


@njit(nogil = True, cache = True)
def _l3_range(l1, l2, lo3, hi3):
    #The first and last l3 in [lo3, hi3) that close a triangle and have an even l1 + l2 + l3 (none if last < first)
    first = max(lo3, abs(l1 - l2))
    last  = min(hi3 - 1, l1 + l2)
    return first + (l1 + l2 + first) % 2, last - (l1 + l2 + last) % 2


@njit(nogil = True, cache = True)
def _has_angular_triangle(lo, hi):
    #Whether the bins (lo <= l < hi) contain integer multipoles that close and have an even sum
    for l1 in range(lo[0], hi[0]):
        for l2 in range(lo[1], hi[1]):
            first, last = _l3_range(l1, l2, lo[2], hi[2])
            if first <= last: return True
    return False


def _check_bins(bins, name):
    #Bins are [lo, hi) intervals, with shape (2,) for a single bin or (N_bins, 2)
    bins = np.atleast_2d(np.asarray(bins, dtype = float))
    if (bins.ndim != 2) or (bins.shape[1] != 2):
        raise ValueError(f"{name} must have shape (2,) or (N_bins, 2).")
    if np.any(bins[:, 0] < 0) or np.any(bins[:, 1] <= bins[:, 0]):
        raise ValueError(f"{name} must satisfy 0 <= lo < hi for every bin.")
    return bins


def _continuum_triangles(b1, b2, b3, n_quad):
    #Gauss-Legendre quadrature of int dk1 dk2 dk3 k1 k2 k3 over the bin. The k3 interval is clipped to the triangle
    #inequality |k1 - k2| <= k3 <= k1 + k2, and those of k1 and k2 to the values for which some k3 in the bin closes.
    x, w = np.polynomial.legendre.leggauss(n_quad)
    x, w = (x + 1) / 2, w / 2

    lo = max(b1[0], b3[0] - b2[1], b2[0] - b3[1])
    hi = max(min(b1[1], b2[1] + b3[1]), lo)
    k1 = (lo + (hi - lo) * x)[:, None]
    w1 = (w * (hi - lo))[:, None]

    lo  = np.maximum(b2[0], np.maximum(b3[0] - k1, k1 - b3[1]))
    hi  = np.maximum(np.minimum(b2[1], k1 + b3[1]), lo)
    k2  = lo + (hi - lo) * x
    w12 = w1 * (hi - lo) * w
    k1  = np.broadcast_to(k1, k2.shape)

    lo = np.maximum(b3[0], np.abs(k1 - k2))
    hi = np.minimum(b3[1], k1 + k2)
    ok = (hi > lo) & (w12 > 0)

    k1, k2, w12, lo, hi = k1[ok], k2[ok], w12[ok], lo[ok], hi[ok]
    k3  = lo[:, None] + (hi - lo)[:, None] * x[None, :]
    wt  = w12[:, None] * (hi - lo)[:, None] * w[None, :] * k1[:, None] * k2[:, None] * k3
    k1, k2 = [np.broadcast_to(k[:, None], k3.shape) for k in (k1, k2)]

    return k1.ravel(), k2.ravel(), k3.ravel(), wt.ravel()


class _ShellSampler(object):
    #Uniform sampling of integer vectors n with lo <= |n| < hi (in units of the fundamental mode),
    #excluding n = 0. Each (nx, ny) column contains a known number of valid nz, so a column is drawn
    #with probability proportional to that count, and then nz uniformly within the column.

    def __init__(self, lo, hi):

        #Slightly lower the squared radii so that lo is inclusive and hi exclusive, despite round-off.
        #The lower bound is at least 1/2, which excludes the k = 0 mode (as FFT estimators do).
        Rlo2, Rhi2 = max(lo**2 * (1 - 1e-10), 0.5), hi**2 * (1 - 1e-10)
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
    Rlo2, Rhi2 = max((b3[0] / kf)**2 * (1 - 1e-10), 0.5), (b3[1] / kf)**2 * (1 - 1e-10)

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
      quadrature in :math:`k_1, k_2` and in :math:`k_3`, with the intervals clipped to the triangle
      inequality, :math:`|k_1 - k_2| \\leq k_3 \\leq k_1 + k_2`.
    - ``'discrete'``: the average over the discrete modes :math:`\\mathbf{q} = k_f\\mathbf{n}` of a
      periodic box of side ``boxsize``, with :math:`k_f = 2\\pi/L` and integer :math:`\\mathbf{n}`,
      as measured by FFT-based estimators. The average is estimated from ``n_samples`` triangles
      drawn uniformly (with replacement) from all closed triangles in the bin, so it converges to
      the exact discrete average. This matters for bins with few modes, e.g. near the fundamental
      mode. The :math:`\\mathbf{q} = 0` mode is excluded, and the bins should be below the Nyquist
      frequency of the estimator's grid. The memory and time of the sampler grow as
      :math:`(k_{\\rm hi}/k_f)^2`, and the two methods agree once the bins contain many modes,
      so use ``'continuum'`` on small scales.

    Parameters
    ----------
    b_of_k : callable
        the bispectrum, with signature ``b_of_k(k1, k2, k3)`` for 1D arrays of triangle sides in
        comoving :math:`{\\rm Mpc}^{-1}`. The output can have any shape, as long as its last axis
        runs over the triangles, e.g.
        ``lambda k1, k2, k3 : halomod_bispectrum(cosmo, hmc, k1, k2, k3, a, prof)``.
        All samples of all bins are passed in a single call.
    k1_bins, k2_bins, k3_bins : array_like
        the edges :math:`[k_{\\rm lo}, k_{\\rm hi})` of each leg, in comoving :math:`{\\rm Mpc}^{-1}`,
        with shape ``(N_bins, 2)``, or ``(2,)`` for a single bin.
    method : str
        either ``'continuum'`` (default) or ``'discrete'``.
    n_quad : int
        number of Gauss-Legendre nodes along each of the three sides, for the ``'continuum'`` method.
        Default is 8, for which the error is below 0.5% for 3 to 10 logarithmic bins per decade. It is below 0.1% for 16
        nodes.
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


def _limber_factors(tracer, ell, chi, a):
    #For each contribution to a tracer, what multiplies its radial kernel in the Limber integrand at (ell, chi), following
    #pyccl's angular_cl: f_ell(ell) * transfer(k, a), with k = (ell + 1/2)/chi, and an extra (ell + 1/2)^-2 for der_bessel = -1
    L   = ell + 0.5
    der = np.array(tracer.get_bessel_derivative())
    if np.any(np.isin(der, [1, 2])):
        raise ValueError("Tracer contributions with der_bessel = 1 or 2 (e.g. redshift-space distortions) are not supported. "
                         "Use has_rsd = False for number counts.")
    return tracer.get_f_ell(ell) * tracer.get_transfer(np.log(L / chi), a) * np.where(der[:, None] == -1, 1 / L**2, 1)


def _limber_weight(tracer, ell, chi, a):
    #The tracer's factor in the Limber integrand at (ell, chi), the sum over its contributions
    K, F = tracer.get_kernel(chi), _limber_factors(tracer, ell, chi, a)
    if len(K) != len(F):
        raise ValueError("Tracer contributions without a radial kernel are not supported.")
    return np.sum(K[:, None] * F, axis = 0)


def _limber_quadrature(chi):
    #The weights of int dchi, for Simpson's rule on a logarithmic grid
    return simpson(np.eye(chi.size), x = np.log(chi), axis = 0) * chi


def _limber_grid(cosmo, terms, ell_min, ell_max, chi_min, chi_max, n_chi):
    """The distances and quadrature weights of the Limber integrals.

    terms : list of (tracers, power). Each is an integral of the product of the kernels of the tracers, times chi^-power
        and a 3D spectrum. The grid is accurate for all of them.
    ell_min, ell_max : the range of the multipoles.

    If both bounds are given, this is a single logarithmic grid. Otherwise, the range is split where the kernel of any
    contribution of any tracer starts or ends, so that broad kernels (lensing, magnification) and narrow ones (density,
    intrinsic alignments) are all resolved. Each contribution has at least n_chi samples across its own kernel."""

    tracers = list({id(t) : t for ts, _ in terms for t in ts}.values())
    single  = (chi_min is not None) and (chi_max is not None)
    if (chi_min is not None) and (chi_min <= 0):
        raise ValueError("chi_min must be positive.")
    if chi_min is None:
        chis    = [t.chi_min for t in tracers if t.chi_min is not None]
        chi_min = max(min(chis, default = 0), (ell_min + 0.5) / _K_MAX_LIMBER)
    if chi_max is None:
        chis = [[t.chi_max for t in ts if t.chi_max is not None] for ts, _ in terms]
        if any(len(c) == 0 for c in chis):
            raise ValueError("chi_max must be provided if none of the tracers have a finite kernel range.")
        chi_max = max(min(c) for c in chis)
    if chi_max <= chi_min:
        raise ValueError(f"chi_max = {chi_max} must be larger than chi_min = {chi_min}.")

    def log_grid(lo, hi, n):
        chi = np.geomspace(lo, hi, n)
        return chi, _limber_quadrature(chi)

    if single: return log_grid(chi_min, chi_max, n_chi)

    chi  = np.linspace(chi_min, chi_max, _N_CHI_RANGE)
    K    = {id(t) : np.abs(t.get_kernel(chi)) for t in tracers}
    norm = {i : np.maximum(np.max(k, axis = 1, keepdims = True), 1e-300) for i, k in K.items()}

    #The size of each tracer for a few multipoles, (N_ell, N_chi). The kernels alone are not enough, since the contributions to
    #a tracer (e.g. shear and intrinsic alignments) can have different units. The other factors are smooth in chi.
    ells = np.geomspace(ell_min, ell_max, 3)
    x    = np.geomspace(chi_min, chi_max, 64)
    size = {}
    for t in tracers:
        F = np.abs([_limber_factors(t, ells, xi, a) for xi, a in zip(x, ccl.scale_factor_of_chi(cosmo, x))])
        size[id(t)] = np.array([sum(k * np.interp(chi, x, F[:, c, n]) for c, k in enumerate(K[id(t)]))
                                for n in range(ells.size)])

    #Where the product of the tracers is not negligible, with or without the chi^-power, since the 3D spectrum can compensate
    #for it. Below the distance where k = 1/Mpc for the smallest multipole, all legs are within halos, and the spectrum falls
    #at least as fast as k^-power.
    keep = np.zeros(chi.size, dtype = bool)
    for ts, power in terms:
        fac = (np.maximum(chi, ell_min + 0.5) / chi_max)**(-float(power))
        for n in range(ells.size):
            W = np.prod([size[id(t)][n] / max(np.max(size[id(t)][n]), 1e-300) for t in ts], axis = 0)
            for w in (W, W * fac): keep |= w > _KERNEL_TOL * np.max(w)
    if not np.any(keep): return log_grid(chi_min, chi_max, n_chi)
    ind    = np.flatnonzero(keep)
    lo, hi = chi[max(ind[0] - 1, 0)], chi[min(ind[-1] + 1, chi.size - 1)]

    def edge(t, c, out, inside):
        #Bisection for the distance where a kernel becomes negligible, so that sharp edges are at the edge of a segment
        for _ in range(40):
            mid = (out + inside) / 2
            if np.abs(t.get_kernel(mid)[c]) > _KERNEL_TOL * norm[id(t)][c, 0]: inside = mid
            else: out = mid
        return inside

    #The range of each contribution, within the one of the integral
    support = []
    for t in tracers:
        for c, k in enumerate(K[id(t)]):
            i = np.flatnonzero(k > _KERNEL_TOL * norm[id(t)][c])
            if i.size == 0: continue
            x = chi[0]  if i[0] == 0              else edge(t, c, chi[i[0] - 1], chi[i[0]])
            y = chi[-1] if i[-1] == chi.size - 1  else edge(t, c, chi[i[-1] + 1], chi[i[-1]])
            if min(y, hi) > max(x, lo): support.append((max(x, lo), min(y, hi)))

    nodes = np.unique([lo, hi] + [x for r in support for x in r])
    nodes = nodes[np.r_[True, np.diff(nodes) > 1e-6 * nodes[1:]]]
    grid  = []
    for x, y in zip(nodes[:-1], nodes[1:]):
        i, j = np.searchsorted(chi, [x, y])
        if not np.any(keep[max(i - 1, 0):j + 1]): continue
        #The spacing is set by the narrowest of the contributions in this segment
        width = min([np.log(r[1] / r[0]) for r in support if r[0] < (x + y) / 2 < r[1]], default = np.log(hi / lo))
        n     = max(int(np.ceil(n_chi * np.log(y / x) / width - 1e-6)), 5)
        #The kernels can be zero exactly at their edges
        grid.append(log_grid(x * (1 + 1e-9), y * (1 - 1e-9), n))
    return tuple(np.concatenate(g) for g in zip(*grid))


def _limber_projections(cosmo, integrals, chi, w):
    #The Limber integrals of 3D bispectra, given as a list of (tracers, multipoles, b_of_k_a), for the distances and weights of
    #_limber_grid. The loop over distances is the outer one, so integrals with the same profiles can share cached evaluations.
    out = [np.zeros(ells[0].size) for _, ells, _ in integrals]
    for x, wx, a in zip(chi, w, ccl.scale_factor_of_chi(cosmo, chi)):
        for n, (tracers, ells, b_of_k_a) in enumerate(integrals):
            W = np.prod([_limber_weight(t, L, x, a) for t, L in zip(tracers, ells)], axis = 0)
            if not np.any(W): continue
            with _explain_ccl_error(a):
                B = np.reshape(b_of_k_a(*[(L + 0.5) / x for L in ells], a), ells[0].size)
            out[n] += wx * W * B / x**4
    return out


@contextmanager
def _explain_ccl_error(a):
    #CCL's errors do not say that the redshift is the likely problem (e.g. for the halo model and CMB lensing)
    try:
        yield
    except ccl.CCLError as e:
        raise ValueError(f"The 3D spectra could not be computed at z = {1 / a - 1:.1f}. If they are not valid at this "
                         "redshift, exclude it with chi_max.") from e


class _FKEMBispectrum(object):
    """Exact (full-sky, non-Limber) and Limber projections of the tree-level matter bispectrum,
    whose difference is the non-Limber correction in :func:`angular_bispectrum`.

    For a general bispectrum, the reduced angular bispectrum is

        b = (2/pi)^3 int x^2 dx prod_i [int dk_i k_i^2 j_li(k_i x) T_i(k_i)] B(k_1, k_2, k_3),

    where T_i(k) = int dchi W_i(chi) j_li(k chi) is the transform of the kernel of leg i (with
    j_l(z)/z^2 for der_bessel = -1). The tree-level bispectrum is a sum of three terms
    2 F_2(k_a, k_b) P(k_a) P(k_b) D_a D_b D_c^2, with

        2 F_2 = 10/7 + (k_a.k_b)(1/k_a^2 + 1/k_b^2) + 4/7 (k_a.k_b)^2 / (k_a^2 k_b^2).

    The k_c integral then collapses to u_c(x) = (2/pi) int dk k^2 j_lc(kx) T_c(k), which is
    W_c D^2 / x^2 for der_bessel = 0 (Bessel closure) and a Green's function integral for
    der_bessel = -1. The dot products become gradients of the radial functions
    F^L[q](x) = (2/pi) int dk k^(2 + q) P(k) T(k) j_L(kx), and their projection onto the
    multipoles gives, for each term,

        int x^2 dx u_c [10/7 F_a F_b - 5/7 (Gamma(F_a[0], F_b[-2]) + Gamma(F_a[-2], F_b[0]))
                        + 2/7 L_c Gamma(F_a[-2], F_b[-2])],

    with Gamma(f, g) = f'g' + (l_f(l_f + 1) + l_g(l_g + 1) - l_c(l_c + 1))/2 (f/x)(g/x) and the radial
    Laplacian L_c. Derivatives and 1/x are evaluated with the Bessel recurrences (orders L +- 1),
    and L_c with the product rule and L_L F^L[q] = -F^L[q + 2], so everything is a sum of products
    of Hankel transforms (computed with FFTLog), without numerical derivatives.

    A leg whose field has a large-scale amplitude b(a) (b = 1 for matter) has its kernel multiplied by
    b(a(chi)), so the projected bispectrum is that of b_1 b_2 b_3 B_tree, with each amplitude at the
    distance of its own leg.

    The kernels are multiplied by (chi/chi_t)^4 / [1 + (chi/chi_t)^4], with
    chi_t = max(chi_min, (l + 1/2) / _K_SAFE), in both the exact and the Limber projections. This removes
    the low-chi region where the modes are beyond the FFTLog range, and where the Limber approximation
    is accurate anyway, so the difference between the two projections is unaffected. Both integrals start at _X_CUT times
    the largest chi_t of the three legs. The integrand is negligible at smaller distances, but the numerical error of the
    Hankel transforms is not if the multipoles are very different.
    """

    #Largest number of legs whose radial functions (about 1 MB each) are kept
    MAX_CACHE = 1000

    def __init__(self, cosmo, tracers, p_of_k_a_lin, chi_min, n_grid):

        self.cosmo   = cosmo
        self.chi_min = chi_min
        self.pk2d    = cosmo.parse_pk(p_of_k_a_lin)

        #Log-spaced grid in chi (and x), with the reciprocal grid in k (k_c = 1/r_c)
        rmin, rmax = 1e-2, 1e6
        self.N   = n_grid
        self.dln = np.log(rmax / rmin) / n_grid
        j   = np.arange(n_grid) - (n_grid - 1) / 2
        lnc = 0.5 * np.log(rmin * rmax)
        self.r  = np.exp(lnc + j * self.dln)
        self.k  = np.exp(-lnc + j * self.dln)
        self.pk = self.pk2d(self.k, 1.0)

        chi_hi = []
        for t in tracers:
            if t.chi_max is None:
                raise ValueError("The non-Limber calculation requires tracers with a finite chi_max.")
            if np.any(np.isin(t.get_bessel_derivative(), [1, 2])):
                raise ValueError("The non-Limber calculation only supports tracer contributions with "
                                 "der_bessel = 0 or -1 (e.g. no redshift-space distortions).")
            chi_hi.append(t.chi_max)

        #Growth factor within the range of the kernels, and the range of the x integrals
        inside = self.r <= max(chi_hi)
        self.D = np.zeros(self.N)
        self.D[inside] = ccl.growth_factor(cosmo, ccl.scale_factor_of_chi(cosmo, self.r[inside]))
        self.xmask = self.r <= 2 * max(chi_hi)

        self.kernels = {}
        self.cache   = {}


    def _taper_scale(self, ell):
        return max(self.chi_min, (ell + 0.5) / _K_SAFE)


    def _integrate(self, f, ells):
        #int dln(x) f, without the distances where the kernel of the leg with the largest multipole is suppressed
        x = self.r[self.xmask]
        return trapezoid(np.where(x > _X_CUT * self._taper_scale(max(ells)), f, 0), dx = self.dln)


    def _hankel(self, f, ell, forward = True):
        #int dr f(r) j_ell(k r) on the reciprocal grid, for f on r (forward) or on k (backward)
        x_in, x_out = (self.r, self.k) if forward else (self.k, self.r)
        return np.sqrt(np.pi / (2 * x_out)) * fht(f * x_in**-0.5, self.dln, ell + 0.5) / x_out


    def _kernel(self, tracer, b = None):
        #Kernel contributions on the grid, times the transfer function (which must not depend on k)
        #and the large-scale amplitude b(a) of the leg's field (sampled and interpolated in ln a)
        key = (id(tracer), id(b))
        if key not in self.kernels:
            der = np.array(tracer.get_bessel_derivative())
            lo  = 0 if tracer.chi_min is None else tracer.chi_min
            m   = (self.r >= lo) & (self.r <= tracer.chi_max)
            K   = np.zeros([der.size, self.N])
            K[:, m] = tracer.get_kernel(self.r[m])

            a  = ccl.scale_factor_of_chi(self.cosmo, self.r[m])
            T1 = np.array(tracer.get_transfer(np.log(1e-3), a)).reshape(der.size, -1)
            T2 = np.array(tracer.get_transfer(np.log(1e0),  a)).reshape(der.size, -1)
            if not np.allclose(T1, T2, rtol = 1e-6, atol = 0):
                raise ValueError("The non-Limber calculation requires transfer functions that do not depend on k.")
            K[:, m] *= T1

            if b is not None:
                a_s = np.exp(np.linspace(np.log(a.min()), np.log(a.max()), _N_A_BLIN))
                b_s = np.array([np.squeeze(b(aa)) for aa in a_s], dtype = float)
                K[:, m] *= CubicSpline(np.log(a_s), b_s)(np.log(a))

            self.kernels[key] = (K, der, (tracer, b)) #Keep references, so their ids stay unique
        return self.kernels[key][:2]


    def _green(self, w, ell):
        #u(x) = int dchi w(chi) r_<^ell / [(2 ell + 1) r_>^(ell + 1)] = [A(x) + B(x)] / [(2 ell + 1) x], with
        #A(x) = int_0^x dchi w (chi/x)^ell and B(x) = int_x^inf dchi w (x/chi)^(ell + 1). Both obey recursions on
        #the uniform log grid, and over each step, w * chi is taken as linear in ln(chi) while the power law is
        #integrated exactly (a trapezoid rule is inaccurate once ell * dln is not small).
        r, h = self.r, self.dln
        g    = w * r
        def steps(n):
            #int_0^h [g_near + (g_far - g_near) t/h] exp(-n t) dt = c_near g_near + c_far g_far
            E0 = -np.expm1(-n * h) / n
            E1 = (1 - np.exp(-n * h) * (1 + n * h)) / n**2
            return np.exp(-n * h), E0 - E1 / h, E1 / h
        rho, cn, cf = steps(ell)
        A = lfilter([1], [1, -rho], cn * g + cf * np.r_[0, g[:-1]])
        rho, cn, cf = steps(ell + 1)
        B = lfilter([1], [1, -rho], (cn * g + cf * np.r_[g[1:], 0])[::-1])[::-1]
        return (A + B) / r / (2 * ell + 1)


    def leg(self, tracer, ell, b = None):
        """Radial functions of a leg at integer multipole ell, with large-scale amplitude b(a)."""
        key = (id(tracer), id(b), ell)
        if key in self.cache:
            self.cache[key] = self.cache.pop(key) #The most recently used ones are last
            return self.cache[key]

        K, der = self._kernel(tracer, b)
        f   = tracer.get_f_ell(np.array([float(ell)]))[:, 0]
        cht = self._taper_scale(ell)
        tap = (self.r / cht)**4 / (1 + (self.r / cht)**4)
        x   = self.r

        T, u, W = 0, 0, 0
        for c in range(der.size):
            w = f[c] * K[c] * tap
            if der[c] == 0:
                T = T + self._hankel(w * self.D, ell)
                u = u + w * self.D**2 / x**2
                W = W + w
            else:
                #j_l(z)/z^2 = [(j_{l-2} + j_l)/(2l - 1) + (j_l + j_{l+2})/(2l + 3)]/(2l + 1)
                H = {L : self._hankel(w * self.D, L) for L in (ell - 2, ell, ell + 2)}
                T = T + ((H[ell - 2] + H[ell]) / (2 * ell - 1) + (H[ell] + H[ell + 2]) / (2 * ell + 3)) / (2 * ell + 1)
                u = u + self._green(w * self.D**2 / x**2, ell)
                W = W + w / (ell + 0.5)**2

        PT = self.pk * T
        F  = {}
        for L, q in [(ell, 0), (ell - 1, -1), (ell + 1, -1), (ell - 1, 1), (ell + 1, 1), (ell - 2, 0), (ell + 2, 0)]:
            F[(L, q)] = (2 / np.pi * self._hankel(self.k**(2 + q) * PT, L, forward = False))[self.xmask]

        out = dict(F = F, u = u[self.xmask], W = W[self.xmask])
        if len(self.cache) >= self.MAX_CACHE: del self.cache[next(iter(self.cache))]
        self.cache[key] = out
        return out


    @staticmethod
    def _coeffs(L):
        #f' = sum_s alpha_s F^{L+s}[q+1] and f/x = sum_s beta_s F^{L+s}[q+1], for f = F^L[q] and s = -1, +1
        return {-1 : L / (2 * L + 1), 1 : -(L + 1) / (2 * L + 1)}, {-1 : 1 / (2 * L + 1), 1 : 1 / (2 * L + 1)}


    def _gamma(self, Fa, La, qa, Fb, Lb, qb, lc):
        #Gamma(f, g) for f = F_a^{La}[qa] and g = F_b^{Lb}[qb]
        aa, ba = self._coeffs(La)
        ab, bb = self._coeffs(Lb)
        mu  = 0.5 * (La * (La + 1) + Lb * (Lb + 1) - lc * (lc + 1))
        out = 0
        for s in (-1, 1):
            for t in (-1, 1):
                out = out + (aa[s] * ab[t] + mu * ba[s] * bb[t]) * Fa[(La + s, qa + 1)] * Fb[(Lb + t, qb + 1)]
        return out


    def _Lgamma(self, Fa, La, qa, Fb, Lb, qb, lc):
        #L_c Gamma(f, g), with L_c[uv] = (L_u u) v + u (L_v v) + 2 Gamma(u, v) and L_L F^L[q] = -F^L[q + 2]
        aa, ba = self._coeffs(La)
        ab, bb = self._coeffs(Lb)
        mu  = 0.5 * (La * (La + 1) + Lb * (Lb + 1) - lc * (lc + 1))
        out = 0
        for s in (-1, 1):
            for t in (-1, 1):
                u, v = (La + s, qa + 1), (Lb + t, qb + 1)
                out  = out + (aa[s] * ab[t] + mu * ba[s] * bb[t]) * (
                        - Fa[(u[0], u[1] + 2)] * Fb[v] - Fa[u] * Fb[(v[0], v[1] + 2)]
                        + 2 * self._gamma(Fa, u[0], u[1], Fb, v[0], v[1], lc))
        return out


    def exact(self, tracers, ells, b_lin = (None, None, None)):
        """Exact reduced bispectrum of the tree-level bispectrum for one triangle."""
        x   = self.r[self.xmask]
        out = 0
        for a, b, c in [(1, 2, 0), (0, 2, 1), (0, 1, 2)]:
            la, lb, lc = ells[a], ells[b], ells[c]
            Fa = self.leg(tracers[a], la, b_lin[a])['F']
            Fb = self.leg(tracers[b], lb, b_lin[b])['F']
            uc = self.leg(tracers[c], lc, b_lin[c])['u']
            R  = (10/7 * Fa[(la, 0)] * Fb[(lb, 0)]
                  - 5/7 * (self._gamma(Fa, la, 0, Fb, lb, -2, lc) + self._gamma(Fa, la, -2, Fb, lb, 0, lc))
                  + 2/7 * self._Lgamma(Fa, la, -2, Fb, lb, -2, lc))
            out = out + self._integrate(x**3 * uc * R, ells)
        return out


    def limber(self, tracers, ells, b_lin = (None, None, None)):
        """Limber reduced bispectrum of the same tree-level bispectrum and (tapered) kernels."""
        x  = self.r[self.xmask]
        D2 = self.D[self.xmask]**2
        k  = [(l + 0.5) / x for l in ells]
        P  = [self.pk2d(kk, 1.0) * D2 for kk in k]
        W  = [self.leg(t, l, b)['W'] for t, l, b in zip(tracers, ells, b_lin)]
        return self._integrate(W[0] * W[1] * W[2] * _Btree(*k, *P) / x**3, ells)


def angular_bispectrum(cosmo, tracer1, tracer2, tracer3, ell1, ell2, ell3, b_of_k_a, *,
                       chi_min = None, chi_max = None, n_chi = 256,
                       l_limber = -1, limber_max_error = 0.01,
                       p_of_k_a_lin = 'linear', b_lin = None, fkem_chi_min = 1, fkem_Nchi = 2**14,
                       return_meta = False):

    """Computes the angular (harmonic-space) bispectrum of three tracers in the
    Limber approximation, with an optional non-Limber correction for small multipoles,
    following the conventions of :func:`pyccl.cells.angular_cl`,

    .. math::
       b_{\\ell_1\\ell_2\\ell_3} = \\int \\frac{d\\chi}{\\chi^4}\\,
       \\prod_{i = 1}^{3} W_i(\\ell_i, \\chi)\\;B\\left(k_i = \\frac{\\ell_i + 1/2}{\\chi}, a(\\chi)\\right),

    where :math:`W_i` is the same factor that tracer :math:`i` contributes to the power spectrum,
    :math:`C_\\ell = \\int d\\chi/\\chi^2\\,W_1 W_2\\,P`. That is, each of the tracer's contributions
    gives its radial kernel, times its :math:`\\ell`-dependent prefactor (``get_f_ell``) and
    its transfer function at :math:`(k_i, a)`, and contributions with ``der_bessel = -1``
    (e.g. weak lensing) are further divided by :math:`(\\ell_i + 1/2)^2`. Contributions with ``der_bessel`` of 1 or 2
    (redshift-space distortions) are not supported, and raise an error.
    Here :math:`b_{\\ell_1\\ell_2\\ell_3}` is the reduced (or flat-sky) bispectrum. The full-sky,
    angle-averaged bispectrum is
    :math:`B_{\\ell_1\\ell_2\\ell_3} = \\sqrt{(2\\ell_1 + 1)(2\\ell_2 + 1)(2\\ell_3 + 1)/4\\pi}
    \\begin{pmatrix}\\ell_1 & \\ell_2 & \\ell_3\\\\ 0 & 0 & 0\\end{pmatrix} b_{\\ell_1\\ell_2\\ell_3}`.

    The Limber approximation is inaccurate for triangles with a small multipole, especially for narrow
    kernels. As for the power spectrum in :func:`pyccl.cells.angular_cl` (the ``'FKEM'`` method), triangles
    whose smallest multipole is below ``l_limber`` receive a non-Limber correction,

    .. math::
       b_{\\ell_1\\ell_2\\ell_3} = b^{\\rm Limber}_{\\ell_1\\ell_2\\ell_3}[B] +
       b^{\\rm exact}_{\\ell_1\\ell_2\\ell_3}[B_{\\rm tree}] - b^{\\rm Limber}_{\\ell_1\\ell_2\\ell_3}[B_{\\rm tree}],

    where :math:`B_{\\rm tree}` is the tree-level matter bispectrum of the linear power spectrum
    ``p_of_k_a_lin`` (see :func:`~BaryonForge.utils.halomodel.bispectrum_tree`), which dominates on the
    large scales where the Limber approximation fails. Its exact full-sky projection accounts for the
    unequal-time growth of each leg, :math:`D(\\chi_a) D(\\chi_b) D(\\chi_c)^2` for the term with
    :math:`F_2(\\mathbf{k}_a, \\mathbf{k}_b)`, and is computed with FFTLog. The correction requires
    integer multipoles :math:`\\geq 2`, tracer contributions with ``der_bessel`` of 0 or -1 (e.g. number counts
    without redshift-space distortions, weak lensing, CMB lensing, tSZ), and transfer functions that do not
    depend on :math:`k`. By default, every leg traces the matter field on large scales (as for weak lensing, or
    number counts with the bias in the kernel). For other fields, such as the pressure probed by the tSZ effect,
    pass the large-scale amplitude of each field with ``b_lin``, so that
    :math:`B_{\\rm tree} \\rightarrow b_1 b_2 b_3 B_{\\rm tree}`, with each :math:`b_i` evaluated at the distance of
    its own leg. For halo-model bispectra, use :func:`pyccl.halos.halomod_bias_1pt` at a small wavenumber
    (see ``b_lin``), which gives the large-scale limit of the 3-halo term. The second-order bias terms are not
    included in the correction.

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
        It is called once for every :math:`\\chi` sample where the kernels do not vanish.
    chi_min, chi_max : float or None
        integration range of the Limber integral in comoving Mpc. The default is the range where the product of the
        kernels of the three tracers is not negligible (larger than :math:`10^{-6}` of its maximum), with ``chi_min`` at
        least :math:`(\\ell_{\\rm min} + 1/2) / (100\\,{\\rm Mpc}^{-1})`. Unless both are given, the range is split where the
        contributions to the tracers (e.g. density and magnification) start and end, so that each one is resolved.
        Set ``chi_max`` to exclude redshifts where ``b_of_k_a`` is not valid (e.g. the halo model at the very high redshifts
        of the CMB lensing kernel). The non-Limber correction always uses the full kernels, so it should not be combined with
        a ``chi_max`` that removes a significant part of them.
    n_chi : int
        number of samples of the integral across the kernel of each contribution to the tracers, for Simpson's rule on
        logarithmic grids in :math:`\\chi`. The total number is larger if the kernels have different ranges. Default is 256.
        If both ``chi_min`` and ``chi_max`` are given, it is the number of samples of a single grid, so the range should not
        be much wider than the narrowest kernel.
    l_limber : int, float or 'auto'
        triangles whose smallest multipole is below ``l_limber`` receive the non-Limber correction.
        If ``'auto'``, the triangles are corrected in increasing order of their smallest multipole, until the
        correction of all the triangles with the same smallest multipole is smaller than ``limber_max_error`` (relative
        to the Limber result) for three consecutive values of it; the remaining triangles use the Limber approximation.
        Default is -1 (Limber for all triangles).
        With tSZ or any other field that is not matter, ``b_lin`` is also needed, otherwise the result is wrong.
    limber_max_error : float
        the fractional size of the non-Limber correction below which ``l_limber = 'auto'`` stops. The correction usually
        decreases with the smallest multipole, but it also depends on the others, so this is not a strict bound on the
        error of the triangles that are not corrected.
    p_of_k_a_lin : str or :class:`~pyccl.pk2d.Pk2D`
        linear power spectrum for the non-Limber correction, used at :math:`a = 1` and scaled with the
        linear growth factor. Default is ``'linear'``.
    b_lin : callable, list of callables, or None
        the large-scale amplitudes :math:`b_i(a)` of the fields of the three legs, for the non-Limber correction.
        Either one callable for all legs, or a list of three (with ``None`` for matter, :math:`b = 1`), e.g.
        ``[None, None, lambda a : ccl.halos.halomod_bias_1pt(cosmo, hmc, [1e-4, 1e-2, 1e2], a, prof3)[..., 1]]`` for
        two matter legs and a pressure leg. This is the amplitude at :math:`k = 0.01\\,{\\rm Mpc}^{-1}`. The other two
        wavenumbers are not used, but must be included since CCL's FFTLog is inaccurate for a single wavenumber.
        Each function is evaluated at 64 scale factors spanning its leg's kernel and interpolated, so it may be
        expensive. Use ``None`` for CMB lensing, since the halo model is not valid over its whole kernel. Default is
        ``None`` (all legs are matter).
    fkem_chi_min : float
        the kernels in the non-Limber correction are smoothly suppressed below
        :math:`\\chi_t = {\\rm max}[{\\tt fkem\\_chi\\_min}, (\\ell + 1/2) / (10\\,{\\rm Mpc}^{-1})]`, in comoving Mpc,
        in both its exact and Limber parts, so this only removes the region where the Limber approximation
        is accurate. Default is 1. With three tSZ legs and :math:`\\ell = 2`, the low redshifts matter more, and the
        correction changes by about 10% for smaller values (0.25 is converged).
    fkem_Nchi : int
        number of samples of the logarithmic grid (from :math:`10^{-2}` to :math:`10^6` Mpc) used by FFTLog in
        the non-Limber correction. Default is :math:`2^{14}`. A kernel with sharp edges that is only :math:`0.01` wide in
        redshift has errors of about 3%, which decrease slowly with this number.
    return_meta : bool
        if ``True``, also return a dictionary with the ``l_limber`` that was used. For ``'auto'``, this is the largest
        value of the smallest multipole that was corrected (so for the same result, pass this value plus one).

    Returns
    -------
    b : float or ndarray
        reduced angular bispectrum, one entry per triangle.
    meta : dict
        only if ``return_meta`` is ``True``.
    """

    L1, L2, L3 = _check_triangles(ell1, ell2, ell3)
    tracers    = [tracer1, tracer2, tracer3]
    ells       = [L1, L2, L3]

    #As in pyccl.angular_cl, l_limber is a number or 'auto'
    if isinstance(l_limber, str):
        if l_limber != 'auto':
            raise ValueError(f"l_limber must be a number or 'auto', not '{l_limber}'.")
    elif not isinstance(l_limber, numbers.Real):
        raise ValueError(f"l_limber must be a number or 'auto', not {l_limber!r}.")

    if (b_lin is None) or callable(b_lin):
        b_lin = [b_lin] * 3
    if (len(b_lin) != 3) or any((b is not None) and (not callable(b)) for b in b_lin):
        raise ValueError("b_lin must be None, a callable, or a list of three callables (or None).")

    chi, w = _limber_grid(cosmo, [(tracers, 4)], np.min(ells), np.max(ells), chi_min, chi_max, n_chi)
    out,   = _limber_projections(cosmo, [(tracers, ells, b_of_k_a)], chi, w)

    #Non-Limber correction for the triangles with a small multipole
    lmin = np.min(ells, axis = 0)
    if l_limber == 'auto':
        order = np.argsort(lmin, kind = 'stable')
    elif l_limber > 0:
        order = np.flatnonzero(lmin < l_limber)
    else:
        order = []

    l_used = l_limber
    if len(order) > 0:
        fkem = _FKEMBispectrum(cosmo, tracers, p_of_k_a_lin, fkem_chi_min, fkem_Nchi)
        small, n_small = True, 0
        for n, i in enumerate(order):
            #Only the triangles that are corrected need integer multipoles
            e = np.array([L[i] for L in ells])
            if np.any(np.abs(e - np.round(e)) > 1e-8) or np.any(e < 2):
                raise ValueError(f"The non-Limber correction requires integer multipoles >= 2, not {tuple(e)}.")
            e    = [int(round(l)) for l in e]
            corr = fkem.exact(tracers, e, b_lin) - fkem.limber(tracers, e, b_lin)
            small  = small and (np.abs(corr) < limber_max_error * np.abs(out[i]))
            out[i] += corr

            #With 'auto', stop once the corrections are small for all of the triangles with the same smallest multipole, for
            #several consecutive values of it, since the correction can change sign
            if (l_limber == 'auto') and ((n == len(order) - 1) or (lmin[order[n + 1]] > lmin[i])):
                l_used  = lmin[i]
                n_small = n_small + 1 if small else 0
                if n_small == _N_SMALL: break
                small   = True

    if (np.ndim(ell1) == 0) and (np.ndim(ell2) == 0) and (np.ndim(ell3) == 0):
        out = out[0]
    if return_meta:
        return out, {'l_limber' : l_used}
    return out


def _c_wigner(n_max):
    #c(n) = (2n)!/(n! 2^n)^2, for n = 0, ..., n_max. See _wigner3j_000_sq
    n = np.arange(1, n_max + 1)
    return np.cumprod(np.r_[1, 1 - 1 / (2 * n)])


def _wigner3j_000_sq(l1, l2, l3):
    #The squared Wigner 3j symbol (l1 l2 l3; 0 0 0) for integer multipoles, which vanishes unless
    #l1 + l2 + l3 is even and the multipoles close a triangle (e.g. Edmonds 1957, eq. 3.7.17).
    l1, l2, l3 = [np.asarray(l, dtype = int) for l in (l1, l2, l3)]
    g  = (l1 + l2 + l3) // 2
    ok = ((l1 + l2 + l3) % 2 == 0) & (l3 >= np.abs(l1 - l2)) & (l3 <= l1 + l2)
    #In terms of c(n) = (2n)!/(n! 2^n)^2, it is c(g - l1) c(g - l2) c(g - l3) / [(2g + 1) c(g)], with g = (l1 + l2 + l3)/2
    c  = _c_wigner(np.max(g, initial = 0))
    l1, l2, l3 = [np.where(ok, l, 0) for l in (l1, l2, l3)]
    g  = np.where(ok, g, 0)
    return np.where(ok, c[g - l1] * c[g - l2] * c[g - l3] / ((2 * g + 1) * c[g]), 0.0)


@njit(nogil = True, cache = True)
def _sum_modes(lo, hi, c, f1, f2, f3):
    """The sum of N f1(l1) f2(l2) f3(l3) over the triplets with lo <= l < hi, for every l1, without storing the triplets.
    Here c is c(n) of _wigner3j_000_sq. Also returns the number of triplets and their largest multipole."""
    out, size, lmax = np.zeros(max(hi[0] - lo[0], 0)), 0, 0
    for l1 in range(lo[0], hi[0]):
        for l2 in range(lo[1], hi[1]):
            first, last = _l3_range(l1, l2, lo[2], hi[2])
            if last < first: continue
            size += (last - first) // 2 + 1
            lmax  = max(lmax, l1, l2, last)
            row   = 0.0
            for l3 in range(first, last + 1, 2):
                g    = (l1 + l2 + l3) // 2
                row += (2 * l3 + 1) * f3[l3] * c[g - l1] * c[g - l2] * c[g - l3] / ((2 * g + 1) * c[g])
            out[l1 - lo[0]] += (2 * l1 + 1) * (2 * l2 + 1) * f1[l1] * f2[l2] * row
    return out / (4 * np.pi), size, lmax


@njit(nogil = True, cache = True)
def _find_modes(lo, hi, c, l1s, x):
    """For every l1 and x, the first triplet with this l1 for which the cumulative sum of N exceeds x. Both arrays must be
    sorted, by l1 and then x."""
    out, n = np.zeros((x.size, 3), dtype = np.int64), 0
    while n < x.size:
        l1, total = l1s[n], 0.0
        for l2 in range(lo[1], hi[1]):
            first, last = _l3_range(l1, l2, lo[2], hi[2])
            for l3 in range(first, last + 1, 2):
                g      = (l1 + l2 + l3) // 2
                total += ((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4 * np.pi)
                          * c[g - l1] * c[g - l2] * c[g - l3] / ((2 * g + 1) * c[g]))
                m = (l1, l2, l3)
                while (n < x.size) and (l1s[n] == l1) and (x[n] < total):
                    out[n, 0], out[n, 1], out[n, 2] = m
                    n += 1
            if (n == x.size) or (l1s[n] != l1): break
        #Round-off in the total
        while (n < x.size) and (l1s[n] == l1):
            out[n, 0], out[n, 1], out[n, 2] = m
            n += 1
    return out


class _AngularTriplets(object):
    """The integer triplets (l1, l2, l3) in a bin (each with lo <= l < hi) that close and have an even sum, and their number
    of full-sky modes N = (2 l1 + 1)(2 l2 + 1)(2 l3 + 1)/(4 pi) (l1 l2 l3; 0 0 0)^2.

    A wide bin at large multipoles has too many triplets (10^9 or more) to keep in memory, so they are never stored. Sums and
    random draws use compiled loops, and the list of triplets is given in blocks."""

    #Approximate number of (l1, l2, l3) in each block
    SIZE = 200_000

    def __init__(self, b1, b2, b3):

        self.lo, self.hi = [np.array([int(np.ceil(b[i])) for b in (b1, b2, b3)]) for i in range(2)]
        self.c = _c_wigner(np.sum(self.hi) // 2)
        one    = np.ones(np.max(self.hi))

        #The sum of N for every l1, the number of triplets, and the largest multipole
        self.sums, self.size, self.lmax = _sum_modes(self.lo, self.hi, self.c, one, one, one)
        self.sum = np.sum(self.sums)


    def weighted_sum(self, f1, f2, f3, lo, hi):
        """The sum of N f1(l1) f2(l2) f3(l3) over the triplets that are also within lo <= l < hi, for three functions given
        as arrays for l = 0, 1, ..."""
        lo, hi = np.maximum(self.lo, np.ceil(lo).astype(int)), np.minimum(self.hi, np.ceil(hi).astype(int))
        if np.any(hi <= lo): return 0
        return np.sum(_sum_modes(lo, hi, self.c, f1, f2, f3)[0])


    def blocks(self):
        """The triplets, with shape (N_triplets, 3), and their number of modes, in blocks of l1."""
        n = max(1, self.SIZE // max(np.prod(self.hi[1:] - self.lo[1:]), 1))
        for i in range(self.lo[0], self.hi[0], n):
            ax = [np.arange(i, min(i + n, self.hi[0])), *[np.arange(self.lo[x], self.hi[x]) for x in (1, 2)]]
            L  = np.meshgrid(*ax, indexing = 'ij', sparse = True)
            ok = ((L[0] + L[1] + L[2]) % 2 == 0) & (L[2] >= np.abs(L[0] - L[1])) & (L[2] <= L[0] + L[1])
            t  = np.stack([a[n] for a, n in zip(ax, np.nonzero(ok))], axis = -1)
            yield t, (2.0 * t[:, 0] + 1) * (2 * t[:, 1] + 1) * (2 * t[:, 2] + 1) / (4 * np.pi) * _wigner3j_000_sq(*t.T)


    def draw(self, n, rng):
        """n random triplets, with replacement and a probability proportional to N."""
        cdf = np.cumsum(self.sums)
        x   = rng.random(n) * self.sum
        i   = np.minimum(np.searchsorted(cdf, x, side = 'right'), np.flatnonzero(self.sums)[-1])
        x   = x - np.r_[0, cdf][i]
        o   = np.lexsort([x, i])
        out = np.zeros([n, 3], dtype = int)
        out[o] = _find_modes(self.lo, self.hi, self.c, self.lo[0] + i[o], x[o])
        return out


def _check_angular_bins(l1_bins, l2_bins, l3_bins):
    bins = [_check_bins(b, n) for b, n in zip([l1_bins, l2_bins, l3_bins], ['l1_bins', 'l2_bins', 'l3_bins'])]
    bins = np.broadcast_arrays(*bins)
    if np.any(np.stack(bins)[..., 0] < 1):
        raise ValueError("Multipole bins must start at ell >= 1.")
    return bins


def _bin_triplets(bins):
    #The triplets of every bin and their number of modes
    out   = [_AngularTriplets(*[b[i] for b in bins]) for i in range(bins[0].shape[0])]
    empty = [i for i, trip in enumerate(out) if trip.size == 0]
    if len(empty) > 0:
        raise ValueError(f"Bins {empty} contain no closed multipole triangles with an even sum.")
    return out


def _triplet_blocks(triplets, max_triplets, rng):
    #The triplets of all bins in blocks, as (triplets, bin index, weight), with weights that sum to 1 in each bin.
    #Bins with more than max_triplets triplets are replaced by that many mode-weighted random draws.
    out, size = [], 0
    for i, trip in enumerate(triplets):
        if (max_triplets is not None) and (trip.size > max_triplets):
            new = [(trip.draw(max_triplets, rng), np.full(max_triplets, 1 / max_triplets))]
        else:
            new = ((t, N / trip.sum) for t, N in trip.blocks())
        for t, w in new:
            #Small blocks are merged
            if (size > 0) and (size + w.size > trip.SIZE):
                yield [np.concatenate(x) for x in zip(*out)]
                out, size = [], 0
            out.append((t, np.full(w.size, i), w))
            size += w.size
    yield [np.concatenate(x) for x in zip(*out)]


def _sample_triplets(triplets, max_triplets, rng):
    #All of the blocks of _triplet_blocks
    return tuple(np.concatenate(x) for x in zip(*_triplet_blocks(triplets, max_triplets, rng)))


def bin_averaged_angular_bispectrum(b_of_ell, l1_bins, l2_bins, l3_bins, *, max_triplets = None, seed = None):

    """Averages an angular bispectrum over bins of multipole triangles, weighting each triplet by its
    number of full-sky modes,

    .. math::
       \\bar{b}_{\\rm bin} = \\frac{\\sum_{\\ell_1\\ell_2\\ell_3 \\in {\\rm bin}} N_{\\ell_1\\ell_2\\ell_3}\\,b_{\\ell_1\\ell_2\\ell_3}}
       {\\sum_{\\ell_1\\ell_2\\ell_3 \\in {\\rm bin}} N_{\\ell_1\\ell_2\\ell_3}}, \\qquad
       N_{\\ell_1\\ell_2\\ell_3} = \\frac{(2\\ell_1 + 1)(2\\ell_2 + 1)(2\\ell_3 + 1)}{4\\pi}
       \\begin{pmatrix}\\ell_1 & \\ell_2 & \\ell_3\\\\ 0 & 0 & 0\\end{pmatrix}^2,

    where the sums run over the integer multipoles in the bin, :math:`{\\rm lo}_i \\leq \\ell_i < {\\rm hi}_i`, that
    close a triangle and have an even sum (the full-sky bispectrum vanishes otherwise). This is the expectation
    value of the binned estimator
    :math:`\\hat{b}_{\\rm bin} = \\int d\\hat{n}\\,T_1(\\hat{n})\\,T_2(\\hat{n})\\,T_3(\\hat{n}) / \\sum N`, where :math:`T_i` is the
    map of leg :math:`i` filtered to the multipoles of its bin, and its Gaussian covariance is given by
    :func:`angular_bispectrum_cov_G`.

    Parameters
    ----------
    b_of_ell : callable
        the reduced angular bispectrum, with signature ``b_of_ell(l1, l2, l3)`` for 1D arrays of integer
        multipoles, returning an array whose last axis runs over the triplets, e.g.
        ``lambda l1, l2, l3 : angular_bispectrum(cosmo, t1, t2, t3, l1, l2, l3, b_of_k_a)``.
        The triplets of all bins are passed in a single call, unless there are more than about :math:`10^5`.
    l1_bins, l2_bins, l3_bins : array_like
        the edges :math:`[\\ell_{\\rm lo}, \\ell_{\\rm hi})` of each leg, with shape ``(N_bins, 2)``, or ``(2,)``
        for a single bin (see :func:`triangle_bins` with ``multipoles = True``). The bins must start at
        :math:`\\ell \\geq 1`.
    max_triplets : int or None
        if a bin has more triplets than this, the average is estimated from ``max_triplets`` triplets drawn
        (with replacement) with probability proportional to :math:`N_{\\ell_1\\ell_2\\ell_3}`. This limits the
        number of evaluations of ``b_of_ell`` for wide bins. Default is ``None`` (all triplets).
    seed : int or None
        seed of the random number generator, for ``max_triplets``.

    Returns
    -------
    b : ndarray
        the bin-averaged bispectrum, with the shape of the output of ``b_of_ell`` except that its last
        axis runs over the ``N_bins`` bins.
    """

    bins = _check_angular_bins(l1_bins, l2_bins, l3_bins)
    Nbin = bins[0].shape[0]

    out = 0
    for t, ind, w in _triplet_blocks(_bin_triplets(bins), max_triplets, np.random.default_rng(seed)):
        b   = np.asarray(b_of_ell(*t.T.astype(float)))
        out = out + np.stack([np.sum(b[..., m] * w[m], axis = -1) for m in (ind == i for i in range(Nbin))], axis = -1)

    return out


def _covariance_bins(l1_bins, l2_bins, l3_bins, l1_bins_b, l2_bins_b, l3_bins_b):
    #The multipole bins of the two bispectra, and whether the second set defaults to the first
    binsA = _check_angular_bins(l1_bins, l2_bins, l3_bins)
    if (l1_bins_b is None) and (l2_bins_b is None) and (l3_bins_b is None):
        return binsA, binsA, True
    binsB = [a if b is None else b for a, b in zip([l1_bins, l2_bins, l3_bins], [l1_bins_b, l2_bins_b, l3_bins_b])]
    return binsA, _check_angular_bins(*binsB), False


def _check_cls(cls, lmax):
    #Power spectra between the legs of the two bispectra, up to the largest multipole in the bins
    cls = np.asarray(cls, dtype = float)
    if (cls.ndim != 3) or (cls.shape[:2] != (3, 3)):
        raise ValueError("cls must have shape (3, 3, ell_max + 1).")
    if cls.shape[-1] <= lmax:
        raise ValueError(f"cls must extend to ell = {lmax}, the largest multipole in the bins.")
    return cls


def angular_bispectrum_cov_G(cls, l1_bins, l2_bins, l3_bins, *, l1_bins_b = None, l2_bins_b = None, l3_bins_b = None,
                             fsky = 1.0):

    """Gaussian covariance of binned angular bispectra (see :func:`bin_averaged_angular_bispectrum`),

    .. math::
       {\\rm Cov}(\\hat{b}_A, \\hat{b}'_B) = \\frac{1}{f_{\\rm sky}\\,W_A W_B} \\sum_{\\ell_1\\ell_2\\ell_3 \\in A}
       N_{\\ell_1\\ell_2\\ell_3} \\sum_{\\sigma} \\left[\\sigma(\\ell_1\\ell_2\\ell_3) \\in B\\right]
       C^{1\\sigma_1}_{\\ell_1} C^{2\\sigma_2}_{\\ell_2} C^{3\\sigma_3}_{\\ell_3},

    where :math:`W = \\sum N` over the triplets of each bin, and :math:`\\sigma` runs over the six ways of pairing
    the legs of the first bispectrum with those of the second: leg :math:`i` of the first, with multipole
    :math:`\\ell_i`, is paired with leg :math:`\\sigma_i` of the second, which then has multipole :math:`\\ell_i`.
    Each pairing contributes if the resulting triplet is in bin :math:`B` of the second bispectrum, with the
    power spectra :math:`C^{ij}` between the paired legs. For an auto-bispectrum and a single triplet, this is
    :math:`\\Delta\\,C_{\\ell_1}C_{\\ell_2}C_{\\ell_3}/(f_{\\rm sky} N_{\\ell_1\\ell_2\\ell_3})`, with :math:`\\Delta = 1, 2, 6` for
    scalene, isosceles and equilateral triangles. The power spectra should include noise. This is the
    disconnected (Gaussian) part of the covariance, with the usual :math:`1/f_{\\rm sky}` scaling for partial skies. The
    other parts are given by :func:`angular_bispectrum_cov_NG` and :func:`angular_bispectrum_cov_SSC`.

    Parameters
    ----------
    cls : array_like
        the total angular power spectra (including noise) with shape ``(3, 3, ell_max + 1)``, where
        ``cls[i, j]`` is the spectrum between leg ``i`` of the first bispectrum and leg ``j`` of the second,
        for :math:`\\ell = 0, \\ldots, \\ell_{\\rm max}`. For an auto-covariance, this is the matrix of spectra of the
        three tracers, e.g. ``[[angular_cl(cosmo, ti, tj, ell) + noise_ij for tj in tracers] for ti in tracers]``.
    l1_bins, l2_bins, l3_bins : array_like
        the multipole bins of the first bispectrum, with shape ``(N_bins, 2)`` (see :func:`triangle_bins` with
        ``multipoles = True``).
    l1_bins_b, l2_bins_b, l3_bins_b : array_like or None
        the multipole bins of the second bispectrum. Default to those of the first.
    fsky : float
        sky fraction. Default is 1.

    Returns
    -------
    cov : ndarray
        the covariance of the bin-averaged reduced bispectra, with shape ``(N_bins, N_bins_b)``.
    """

    binsA, binsB, _ = _covariance_bins(l1_bins, l2_bins, l3_bins, l1_bins_b, l2_bins_b, l3_bins_b)

    tripA  = _bin_triplets(binsA)
    tripB  = tripA if binsB is binsA else _bin_triplets(binsB)
    WA, WB = [np.array([t.sum for t in trip]) for trip in (tripA, tripB)]
    cls = _check_cls(cls, max(t.lmax for t in tripA + tripB))

    loB = np.stack([b[:, 0] for b in binsB], axis = 1)
    hiB = np.stack([b[:, 1] for b in binsB], axis = 1)

    cov = np.zeros([len(tripA), len(tripB)])
    for (a, trip), p in itertools.product(enumerate(tripA), itertools.permutations(range(3))):
        #Leg i of the first bispectrum is paired with leg p[i] of the second, which then has multipole l_i
        lo, hi = loB[:, list(p)], hiB[:, list(p)]
        for b in np.flatnonzero(np.all((lo < trip.hi) & (hi > trip.lo), axis = 1)):
            cov[a, b] += trip.weighted_sum(*[cls[i, p[i]] for i in range(3)], lo[b], hi[b])

    return cov / np.outer(WA, WB) / fsky


def _per_leg(x, name):
    #One object for all three legs, or one per leg
    x = list(x) if isinstance(x, (list, tuple)) else [x] * 3
    if len(x) != 3:
        raise ValueError(f"{name} must be a single object, or a list of three (one per leg).")
    return x


def _tree_trispectrum_kernels(kx, ky):
    """The kernels of the tree-level trispectrum for four 2D vectors that sum to zero,

        T = sum_{pairs q} P(q) sum_{c, d} K2[c, d] P(k_c) P(k_d) + sum_n K3[n] prod_{m != n} P(k_m),

    with q = k_0 + k_1, k_0 + k_2, k_0 + k_3, and c, d one vector from each of the two pairs. Here K2 = 4 F_2 F_2 and
    K3 = 6 F_3, with the kernels of standard perturbation theory (e.g. Bernardeau+2002, Eqs. 43-45). They do not depend on the
    overall scale of the vectors. Returns a list of (|q|, {(c, d) : K2}) for the three q, and the list of K3."""

    dot  = lambda i, j : kx[i] * kx[j] + ky[i] * ky[j]
    D    = {(i, j) : dot(i, j) for i, j in itertools.combinations_with_replacement(range(4), 2)}
    D.update({(j, i) : D[(i, j)] for i, j in list(D)})
    F2   = lambda mu, a, b : 5/7 + mu * (1 / a + 1 / b) / 2 + 2/7 * mu**2 / (a * b)
    G2   = lambda mu, a, b : 3/7 + mu * (1 / a + 1 / b) / 2 + 4/7 * mu**2 / (a * b)

    #Everything depends on q^2 = |k_i + k_j|^2, which is the same for a pair and for the other two vectors. For collapsed
    #configurations (q = 0) all of the terms with 1/q^2 vanish: F_2(k, -k) = 0, or P(q) vanishes faster in the F_2 F_2 terms
    pairs = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    q2, zero = {}, {}
    for p, r in pairs:
        q  = (kx[p[0]] + kx[p[1]])**2 + (ky[p[0]] + ky[p[1]])**2
        z  = q < 1e-20 * D[(p[0], p[0])]
        for pair in (p, r, p[::-1], r[::-1]): q2[pair], zero[pair] = np.where(z, 1.0, q), z

    K2 = []
    for p, r in pairs:
        #F_2(-k_c, q) with q = k_c + k_e, for each vector c of a pair and the other one, e
        f = {c : F2(-(D[(c, c)] + D[(c, e)]), D[(c, c)], q2[(c, e)]) for c, e in (p, p[::-1], r, r[::-1])}
        K2.append((np.sqrt(np.where(zero[p], 0.0, q2[p])),
                   {(c, d) : np.where(zero[p], 0.0, 4 * f[c] * f[d]) for c in p for d in r}))

    K3 = []
    for n in range(4):
        #F_3 is a sum over which vector, a, couples to the other two, whose sum is q = k_b + k_c. The total is a + q = -k_n
        out = 0
        for a in [i for i in range(4) if i != n]:
            b, c  = [i for i in range(4) if i not in (n, a)]
            q     = q2[(b, c)]
            args  = (D[(b, c)], D[(b, b)], D[(c, c)])
            aq    = D[(a, b)] + D[(a, c)]
            alpha = -D[(n, a)] / D[(a, a)]
            alphq = -(D[(n, b)] + D[(n, c)]) / q
            beta  = D[(n, n)] * aq / (2 * D[(a, a)] * q)
            out   = out + np.where(zero[(b, c)], 0.0, 7 * alpha * F2(*args) + G2(*args) * (7 * alphq + 4 * beta))
        K3.append(6 * out / 54)
    return K2, K3


class _BispectrumCovNG(object):
    """The halo model ingredients and the terms of :func:`angular_bispectrum_cov_NG`.

    Every leg appears exactly once in each term, so its Fourier profile is multiplied by the factor of its tracer in the
    Limber integrand. The terms are then those of the 3D fields, for any combination of tracers.

    fields : list of the six (tracer, profile) pairs, the legs of the first bispectrum followed by those of the second.
    ells   : sorted multipoles at which the profiles are needed.
    chi, wchi : distances and weights of the Limber integrals.
    """

    #The angular grid for the average over the orientation of the triangles, and the maximum number of multipole groups, in
    #the six-point terms where two halos both host legs of the two triangles
    N_PHI, N_GROUP = 129, 128

    #Maximum number of bins of each bispectrum in a single calculation of the six-point terms
    N_BINS = 200

    #Approximate number of elements in the internal arrays, and in the profiles at all distances
    SIZE, SIZE_LEGS = 4_000_000, 50_000_000

    def __init__(self, cosmo, hmc, fields, ells, chi, wchi, p_of_k_a):

        self.chi  = chi
        self.ells = ells
        self.a    = ccl.scale_factor_of_chi(cosmo, chi)
        self.wchi = wchi

        #Fourier profiles times the tracer's kernels, (N_chi, N_ell, N_M), for each distinct pair of tracer and profile.
        #As in halomod_bispectrum, the anchors keep the grid of CCL's FFTLog wide.
        #Also the weights of the mass integrals with n(M) and n(M) b1(M), and b1(M), with shape (N_chi, N_M).
        keys = [(id(t), id(p)) for t, p in fields]
        uniq = dict(zip(keys, fields))
        v    = {key : [] for key in uniq}
        self.wf, self.wb, self.b1 = [], [], []
        for x, a in zip(chi, self.a):
            with _explain_ccl_error(a): hmc._get_ingredients(cosmo, a, get_bf = True)
            nM = hmc._mass.size
            self.wf.append(hmc._integrate_over_mf(np.eye(nM)))
            self.wb.append(hmc._integrate_over_mbf(np.eye(nM)))
            self.b1.append(np.array(hmc._bf))
            k, inv = np.unique(np.concatenate([(ells + 0.5) / x, _K_ANCHORS]), return_inverse = True)
            inv = np.ravel(inv)[:ells.size]
            u   = _fourier_profiles(cosmo, hmc, [p for _, p in uniq.values()], k, a)
            for (key, (t, _)), uk in zip(uniq.items(), u):
                v[key].append(uk[inv] * _limber_weight(t, ells, x, a)[:, None])
        self.wf, self.wb = np.array(self.wf), np.array(self.wb)
        v        = {key : np.array(x) for key, x in v.items()}
        self.leg = [v[key] for key in keys]
        self.I1  = [np.einsum('jlm,jm->jl', v, self.wb) for v in self.leg]

        #The power spectrum on a uniform grid of ln(k), which allows for a fast interpolation
        self.lnk = np.linspace(np.log(1e-5), np.log(1e2), 4096)
        pk2d     = cosmo.parse_pk(p_of_k_a)
        self.Pk  = np.array([pk2d(np.exp(self.lnk), a, cosmo = cosmo) for a in self.a])
        self.P   = self.power(ells + 0.5)


    def power(self, L):
        #P(L/chi) for every chi, with shape (N_chi,) + L.shape
        L   = np.asarray(L)
        out = np.zeros((self.chi.size,) + L.shape)
        dx  = self.lnk[1] - self.lnk[0]
        y   = (np.log(np.maximum(L, 1e-10)) - self.lnk[0]) / dx
        for j, x in enumerate(np.log(self.chi) / dx):
            f      = np.clip(y - x, 0, self.lnk.size - 1.001)
            i      = f.astype(int)
            f      = f - i
            P0     = self.Pk[j][i]
            out[j] = P0 + f * (self.Pk[j][i + 1] - P0)
        return out


    def cov_CT(self, sampA, sampB, cls, shape):
        #Power spectrum of one leg of each bispectrum, times the terms of the trispectrum of the other four in which the
        #legs of the two triangles do not mix (1-halo, 2-halo with (1, 3) and (2, 2) splits). These factorize in the mass.
        #The sum is over the pairs (i, m) of legs, one from each bispectrum, that share a multipole.
        cov = np.zeros(shape)
        gA, gB = [[self._groups(s, i, n) for i in range(3)] for s, n in zip([sampA, sampB], shape)]

        #For each pair of legs, the shared multipoles: C_ell/(2 ell + 1), their groups, and the elements of the covariance
        common = {}
        for i, m in itertools.product(range(3), range(3)):
            common[(i, m)] = [(cls[i, m, self.ells[l]] / (2 * self.ells[l] + 1), sA, sB, np.ix_(gA[i][1][sA], gB[m][1][sB]))
                              for l, sA, sB in _shared(gA[i][0], gB[m][0])]

        for j in range(self.chi.size):
            #The sum over the columns of left * right is the 1-halo term, plus the 2-halo ones with a leg of the first
            #triangle, a leg of the second, or both legs of each in the other halo
            wf, wb = self.wf[j], self.wb[j]
            rights = []
            for m, g in enumerate(gB):
                B, B1 = self._pair_profiles(j, sampB, g, m, 3)
                rights.append(np.concatenate([B, B1, (B @ wb)[:, None]], axis = 1))
            for i, g in enumerate(gA):
                A, A1 = self._pair_profiles(j, sampA, g, i, 0)
                PL    = self.P[j][g[0]]
                left  = np.concatenate([A * wf + A1 * wb, A * wb, (PL * (A @ wb))[:, None]], axis = 1)
                left *= self.wchi[j] / self.chi[j]**6
                for m, right in enumerate(rights):
                    for c, sA, sB, ix in common[(i, m)]:
                        cov[ix] += c * left[sA] @ right[sB].T
        return cov


    def _groups(self, samp, i, Nbin):
        #Sums over the triplets of each bin with the same multipole for leg i: the multipole (index) and bin of every group,
        #sorted by multipole, and the sparse matrix that does the sum
        t, ind, w  = samp
        g, inv = np.unique(t[:, i] * Nbin + ind, return_inverse = True)
        return g // Nbin, g % Nbin, csr_matrix((w, (np.ravel(inv), np.arange(w.size))), shape = (g.size, w.size))


    def _chunks(self, samp):
        n = max(1, self.SIZE // self.wf.shape[1])
        return [slice(s, s + n) for s in range(0, samp[2].size, n)]


    def _pair_profiles(self, j, samp, group, i, first):
        #The two legs other than i in the same halo, and one of them alone in a halo with the other one in the second halo
        t = samp[0]
        x, y = [n for n in range(3) if n != i]
        vx, vy = self.leg[first + x][j], self.leg[first + y][j]
        Px, Py = self.P[j] * self.I1[first + x][j], self.P[j] * self.I1[first + y][j]
        Q, Q1 = 0, 0
        for s in self._chunks(samp):
            tx, ty, R = t[s, x], t[s, y], group[2][:, s]
            Q  = Q  + R @ (vx[tx] * vy[ty])
            Q1 = Q1 + R @ (Px[tx][:, None] * vy[ty] + Py[ty][:, None] * vx[tx])
        return Q, Q1


    def cov_CT_mixed(self, sampA, sampB, cls, shape):
        #As cov_CT, for the terms of the trispectrum that depend on the relative orientation of the triangles: the 4-halo
        #(tree-level) term, and the 2-halo term with one leg of each triangle in each halo. The shared side is along the x
        #axis, and the two mirror images of the second triangle are averaged.
        cov = np.zeros(shape)
        sA, sB = [[self._sorted(s, i) for i in range(3)] for s in (sampA, sampB)]
        for i, m in itertools.product(range(3), range(3)):
            (tA, indA, wA), (tB, indB, wB) = sA[i], sB[m]
            a, b = [n for n in range(3) if n != i]
            c, d = [n for n in range(3) if n != m]
            for l, rA, rB in _shared(tA[:, i], tB[:, m]):
                L    = self.ells[l]
                n    = max(1, self.SIZE // self.chi.size // max(rB.stop - rB.start, self.wb.shape[1]))
                for start in range(rA.start, rA.stop, n):
                    r = slice(start, min(start + n, rA.stop))
                    T = self._mixed_trispectrum(L, tA[r, a], tA[r, b], tB[rB, c], tB[rB, d], (a, b, 3 + c, 3 + d))
                    T = T * wA[r][:, None] * wB[rB][None, :] * cls[i, m, L] / (2 * L + 1)
                    #Sum over the triplets of each bin, which are contiguous
                    (bA, eA), (bB, eB) = [np.unique(q, return_index = True) for q in (indA[r], indB[rB])]
                    cov[np.ix_(bA, bB)] += np.add.reduceat(np.add.reduceat(T, eA, axis = 0), eB, axis = 1)
        return cov


    def _sorted(self, samp, i):
        o = np.lexsort([samp[1], samp[0][:, i]])
        return [s[o] for s in samp]


    def _mixed_trispectrum(self, L, a, b, c, d, legs):
        #int dchi/chi^6 of the trispectrum for all pairs of the triangles (L, a, b) and (L, c, d), given as indices of ells
        la, lb = [self.ells[i][:, None] + 0.5 for i in (a, b)]
        lc, ld = [self.ells[i][None, :] + 0.5 for i in (c, d)]
        L  = L + 0.5
        xA = (lb**2 - L**2 - la**2) / (2 * L)
        xB = (L**2 + lc**2 - ld**2) / (2 * L)
        yA, yB = [np.sqrt(np.clip(l**2 - x**2, 0, None)) for l, x in [(la, xA), (lc, xB)]]

        #The arrays of the first (second) triangle have shape (N_chi, N_a) and (N_chi, N_c)
        P      = [self.P[:, i] for i in (a, b, c, d)]
        I1     = [self.I1[f][:, i] for f, i in zip(legs, (a, b, c, d))]
        v      = [self.leg[f][:, i] for f, i in zip(legs, (a, b, c, d))]
        w      = self.wchi / self.chi**6 / 2
        pair   = lambda x, y : (v[x] * self.wb[:, None, :]) @ np.swapaxes(v[y], 1, 2)
        I2     = [w[:, None, None] * pair(0, 2) * pair(1, 3), w[:, None, None] * pair(0, 3) * pair(1, 2)]
        IA, IB = w[:, None] * I1[0] * I1[1], I1[2] * I1[3]
        PL     = self.power(np.array(L))[:, None]

        def split(n):
            #The product of the bias integrals and of the power spectra of some of the legs, for each triangle
            A, B = IA, IB
            for i in n:
                if i < 2: A = A * P[i]
                else:     B = B * P[i]
            return A, B

        triples = [split([i for i in range(4) if i != n]) for n in range(4)]
        triples = [A.T @ B for A, B in triples]
        out = 0
        for sign in (1, -1):
            K2, K3 = _tree_trispectrum_kernels([xA, -L - xA, xB, L - xB], [yA, -yA, sign * yB, -sign * yB])
            for K, A in zip(K3, triples): out = out + K * A
            for (q, K), I in zip(K2, [None] + I2):
                if I is None:
                    for n in K:
                        A, B = split(n)
                        out  = out + K[n] * ((A * PL).T @ B)
                else:
                    Pq  = self.power(q)
                    out = out + np.einsum('jac,jac->ac', Pq, I)
                    for n in K: out = out + K[n] * np.einsum('jac,ja,jc->ac', Pq, *split(n))
        return out


    def cov_P6(self, sampA, sampB, shape):
        #The connected six-point function. The halos of each triangle are "dressed" with the other halos correlated with them,
        #which makes this term positive semi-definite. The second part has two halos that both host legs of the two triangles.
        cov  = np.zeros(shape)
        if max(shape) > self.N_BINS:
            #The profiles of the pairs of legs take too much memory for all of the bins
            split = lambda samp, i : (samp[1] >= i) & (samp[1] < i + self.N_BINS)
            for i, j in itertools.product(range(0, shape[0], self.N_BINS), range(0, shape[1], self.N_BINS)):
                (tA, indA, wA), (tB, indB, wB) = [[x[split(s, n)] for x in s] for s, n in ((sampA, i), (sampB, j))]
                part = cov[i:i + self.N_BINS, j:j + self.N_BINS]
                part += self.cov_P6((tA, indA - i, wA), (tB, indB - j, wB), part.shape)
            return cov

        #Groups of nearby multipoles for the second part, represented by the multipole just above their mean
        if self.ells.size > self.N_GROUP:
            edge = np.unique(np.geomspace(self.ells[0], self.ells[-1] + 1, self.N_GROUP).astype(int))
            grp  = np.unique(np.searchsorted(edge, self.ells, side = 'right'), return_inverse = True)[1]
        else:
            grp  = np.arange(self.ells.size)
        Ng   = grp.max() + 1
        rep  = np.searchsorted(self.ells, np.bincount(grp, weights = self.ells) / np.bincount(grp) - 1e-8)
        lg   = self.ells[rep] + 0.5

        #q = |l + l'| for every angle between the legs, with more angles near q = |l - l'|, and the weights of the average
        phi  = np.pi * np.linspace(0, 1, self.N_PHI)**3
        q    = np.sqrt((lg[:, None] - lg)**2 + 2 * np.outer(lg, lg) * (1 - np.cos(phi))[:, None, None])
        dphi = simpson(np.eye(phi.size), x = phi, axis = 0) / np.pi

        for j in range(self.chi.size):
            pre  = self.wchi[j] / self.chi[j]**10 / (4 * np.pi)
            wf, wb = self.wf[j], self.wb[j]
            UA, ZA = self._triangle_profiles(j, sampA, 0, grp, Ng, shape[0])
            UB, ZB = self._triangle_profiles(j, sampB, 3, grp, Ng, shape[1])
            cov   += pre * (UA * wf) @ UB.T

            #Average of P(|l + l'|/chi) over the angle between the legs
            lnq = np.log(np.maximum(q, 1e-10) / self.chi[j])
            Pb  = np.tensordot(dphi, np.interp(lnq, self.lnk, self.Pk[j]), axes = 1)
            for x, y in itertools.product(range(3), range(3)):
                LA, LB = self.leg[x][j][rep] * wb, self.leg[3 + y][j][rep] * wb

                #Legs x and y in one halo, and the other four in another
                I2 = LA @ self.leg[3 + y][j][rep].T
                KZ = np.einsum('gh,bhm->bgm', Pb * I2, ZB[y] * wb, optimize = True)
                cov += pre * ZA[x].reshape(shape[0], -1) @ KZ.reshape(shape[1], -1).T

                #Three legs in each halo: y with the two legs of A other than x, and x with the two legs of B other than y
                IA = (ZA[x] @ LB.T) * Pb
                IB = np.swapaxes(ZB[y] @ LA.T, 1, 2)
                cov += pre * IA.reshape(shape[0], -1) @ IB.reshape(shape[1], -1).T
        return cov


    def _triangle_profiles(self, j, samp, first, grp, Ng, Nbin):
        #The bin-averaged profile of the dressed halos, (N_bins, N_M), and the one of the pairs of legs, for every leg that
        #is left out and group of multipoles of that leg, (3, N_bins, N_groups, N_M)
        t, ind, w = samp
        P, wb, b1 = self.P[j], self.wb[j], self.b1[j]
        U, Z = np.zeros([Nbin, wb.size]), np.zeros([3, Nbin * Ng, wb.size])
        for s in self._chunks(samp):
            n   = np.arange(w[s].size)
            R   = csr_matrix((w[s], (ind[s], n)), shape = (Nbin, n.size))
            v   = [self.leg[first + x][j][t[s, x]] for x in range(3)]
            I1  = [self.I1[first + x][j][t[s, x]] for x in range(3)]
            p   = [P[t[s, x]] for x in range(3)]
            Bt  = _Btree(*[self.ells[t[s, x]] + 0.5 for x in range(3)], *p)
            U  += R @ (v[0] * v[1] * v[2])
            for x, y, z in [(0, 1, 2), (1, 0, 2), (2, 0, 1)]:
                vyz = v[y] * v[z]
                U  += (R @ ((p[x] * I1[x])[:, None] * vyz + (p[x] * (vyz @ wb) + I1[y] * I1[z] * Bt)[:, None] * v[x])) * b1
                Rz  = csr_matrix((w[s], (ind[s] * Ng + grp[t[s, x]], n)), shape = (Nbin * Ng, n.size))
                Z[x] += Rz @ vyz
        return U, Z.reshape(3, Nbin, Ng, -1)


def _shared(LA, LB):
    #For two sorted arrays, the values that appear in both, and the slices where they do
    out = np.intersect1d(LA, LB)
    lo, hi = [[np.searchsorted(L, out, side = s) for L in (LA, LB)] for s in ('left', 'right')]
    return [(v, slice(lo[0][n], hi[0][n]), slice(lo[1][n], hi[1][n])) for n, v in enumerate(out)]


def angular_bispectrum_cov_NG(cosmo, hmc, tracers, profs, cls, l1_bins, l2_bins, l3_bins, *,
                              tracers_b = None, profs_b = None, l1_bins_b = None, l2_bins_b = None, l3_bins_b = None,
                              fsky = 1.0, get_BB = True, get_CT = True, get_P6 = True,
                              p_of_k_a = 'linear', suppress_1h = None, suppress_2h = None,
                              chi_min = None, chi_max = None, n_chi = 64,
                              max_triplets = 1000, max_triplets_mixed = 200, seed = 0):

    """Non-Gaussian covariance of binned angular bispectra in the halo model and the Limber approximation. It contains
    the leading halo model terms other than the Gaussian part (:func:`angular_bispectrum_cov_G`) and the super-sample
    covariance (:func:`angular_bispectrum_cov_SSC`), and all three should be summed. The terms that are left out are listed
    below.

    Label the legs of the first bispectrum :math:`a_1 a_2 a_3` and those of the second :math:`b_1 b_2 b_3`. For the
    triplets :math:`t = (\\ell_1\\ell_2\\ell_3)` in bin :math:`A` and :math:`t' = (\\ell'_1\\ell'_2\\ell'_3)` in bin
    :math:`B`, weighted by their number of modes as in :func:`bin_averaged_angular_bispectrum`, there are three terms,

    .. math::
       {\\rm Cov}_{BB} = \\frac{1}{f_{\\rm sky}} \\left\\langle \\sum_{ij} \\frac{\\delta_{\\ell_i\\ell'_j}}{2\\ell_i + 1}
       b^{(a_i \\rightarrow b_j)}_t\\; b^{(b_j \\rightarrow a_i)}_{t'} \\right\\rangle

    .. math::
       {\\rm Cov}_{CT} = \\frac{1}{f_{\\rm sky}} \\left\\langle \\sum_{ij} \\frac{\\delta_{\\ell_i\\ell'_j}}{2\\ell_i + 1}
       C^{a_i b_j}_{\\ell_i}\\; T^{a_k a_l b_m b_n} \\right\\rangle

    .. math::
       {\\rm Cov}_{P_6} = \\frac{1}{4\\pi f_{\\rm sky}} \\left\\langle \\int \\frac{d\\chi}{\\chi^{10}}
       \\prod_{i = 1}^{3} W_{a_i} W_{b_i}\\; P_6(t, t') \\right\\rangle

    where :math:`a_i \\rightarrow b_j` replaces the field of leg :math:`i`, the trispectrum :math:`T` is that of the
    four legs other than :math:`a_i` and :math:`b_j`, and :math:`W` are the kernels of the tracers (see
    :func:`angular_bispectrum`). The first two require a multipole that is common to the two triangles, but the last one
    correlates all of the bins. The 3D spectra are:

    - the bispectrum of :func:`~BaryonForge.utils.halomodel.halomod_bispectrum`, with all of its terms (without
      second-order bias).
    - the trispectrum with its 1-halo term, 2-halo terms (three legs in a halo and one in another, or two in each), and
      the 4-halo term with the tree-level matter trispectrum. The 3-halo term is not included.
    - the six-point function in a "dressed halo" form,
      :math:`P_6 = \\int dM\\,n(M)\\,\\tilde{U}_t(M)\\,\\tilde{U}_{t'}(M)`, with

      .. math::
         \\tilde{U}_t = u_1 u_2 u_3 + b_1(M) \\sum_{x \\in t} \\left[P(k_x)\\left(I^x_1 u_y u_z + I^{yz}_1 u_x\\right)
         + I^y_1 I^z_1 B_{\\rm tree}(k_x, k_y, k_z)\\,u_x\\right],

      where :math:`y, z` are the other two legs of the triangle, and :math:`I_1` are the bias-weighted mass integrals of
      :func:`~BaryonForge.utils.halomodel.halomod_bispectrum`. This has the 1-halo term, and those where halos of the same
      triangle are correlated with the one that the two triangles share. It is positive semi-definite by construction,
      which is not the case for a sum of the individual terms. The 2-halo terms where both halos have legs from the two
      triangles are added to it. For a leg :math:`x` of :math:`t` and :math:`x'` of :math:`t'`, with :math:`y, z` and
      :math:`y', z'` the other legs, these are

      .. math::
         \\sum_{x \\in t,\\, x' \\in t'} \\left\\langle P(|{\\bf k}_x + {\\bf k}_{x'}|) \\right\\rangle_{\\rm angle}
         \\left[I^{x x'}_1 I^{y z y' z'}_1 + I^{y z x'}_1 I^{x y' z'}_1\\right].

    The following terms of the six-point function are not included:

    - the 2-halo term with one triangle in each halo. The halos are only connected by a large-scale mode, so this is part of
      the super-sample covariance.
    - the 3-halo terms other than those in the square of :math:`\\tilde{U}` (which are approximate). For the matter field and
      the wide bins of the comparison below, they would add at most :math:`\\sim 2\\%` to the variance on average, or
      :math:`\\sim 5\\%` with second-order halo bias. The effect is largest for triangles with a largest multipole of about
      150 to 300. With second-order bias, adding them also makes the covariance not positive definite.
    - the terms with four or more halos that are not in the square. Their size has not been computed.

    This model was compared to the covariance measured in 2700 simulations of the matter field, for a wide shell at
    :math:`z < 0.2` and :math:`\\ell < 1000`. The variance is accurate to :math:`\\sim 10\\%` on the resolved scales, including
    where it is much larger than the Gaussian one, but a few combinations of bins are wrong by more than a factor of 2.
    The variance is overestimated by 5-30% for a thinner shell. Other fields have not been compared to simulations.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    hmc : :class:`~pyccl.halos.halo_model.HMCalculator`
        a halo model calculator (e.g. :class:`~BaryonForge.utils.halomodel.FlexibleHMCalculator`). A large part of
        the covariance of bispectra with tSZ legs comes from the most massive halos, including some too rare to be in the
        survey. It therefore depends on ``log10M_max``, which should reflect any masking of clusters.
    tracers : :class:`~pyccl.tracers.Tracer` or list
        the tracers of the three legs of the first bispectrum, or a single one for all legs.
    profs : :class:`~pyccl.halos.profiles.profile_base.HaloProfile` or list
        the halo profiles of the three legs, or a single one for all legs. See
        :func:`~BaryonForge.utils.halomodel.halomod_bispectrum` for their normalization and numerical precision. They must be
        in the units expected by the tracers. For :class:`~pyccl.tracers.tSZTracer`, this is the physical electron pressure in
        :math:`{\\rm eV\\,cm^{-3}}`, but the pressure profiles of BaryonForge are comoving and in erg. Convert the electron
        pressure with ``bfg.Profiles.misc.ComovingToPhysical(6.242e11 * prof, factor = -6)``: this multiplies the Fourier
        profile by :math:`a^{-3}`, while a factor of -3 leaves it unchanged. The products of profiles in a halo use the mean
        profiles, so this is not adequate for discrete tracers such as HOD galaxies.
    cls : array_like
        the total angular power spectra (including noise) with shape ``(3, 3, ell_max + 1)``, where
        ``cls[i, j]`` is the spectrum between leg ``i`` of the first bispectrum and leg ``j`` of the second, as in
        :func:`angular_bispectrum_cov_G`. Only used if ``get_CT`` is ``True``, and can be ``None`` otherwise.
    l1_bins, l2_bins, l3_bins : array_like
        the multipole bins of the first bispectrum, with shape ``(N_bins, 2)`` (see :func:`triangle_bins` with
        ``multipoles = True``).
    tracers_b, profs_b : object, list or None
        the tracers and profiles of the second bispectrum. Default to those of the first.
    l1_bins_b, l2_bins_b, l3_bins_b : array_like or None
        the multipole bins of the second bispectrum. Default to those of the first.
    fsky : float
        sky fraction. Default is 1.
    get_BB, get_CT, get_P6 : bool
        whether to include each of the three terms.
    p_of_k_a : str or :class:`~pyccl.pk2d.Pk2D`
        power spectrum used in the terms with two or more halos. Default is ``'linear'``.
    suppress_1h, suppress_2h : callable or None
        damping of the large-scale 1-halo and 2-halo terms of the bispectra in ``get_BB``, see
        :func:`~BaryonForge.utils.halomodel.halomod_bispectrum`.
    chi_min, chi_max : float or None
        integration range of all the Limber integrals in comoving Mpc. The default is chosen as in :func:`angular_bispectrum`,
        and covers the kernels of all the bispectra and trispectra in the covariance. These include combinations of tracers
        other than those of the two bispectra: for example, the covariance of a galaxy-CMB lensing-CMB lensing bispectrum has
        the trispectrum of CMB lensing, so ``chi_max`` is needed to exclude redshifts where the halo model is not valid.
    n_chi : int
        number of samples across the kernel of each contribution to the tracers, see :func:`angular_bispectrum`. Default is
        64, which is accurate to about 1% for the variances of lensing bispectra, 1-3% for those with tSZ, and 4% for all of
        the elements.
    max_triplets : int or None
        bins with more triplets than this are represented by ``max_triplets`` random ones, drawn with probability
        proportional to their number of modes. The result is exact for bins with fewer triplets (e.g. for individual
        triplets of multipoles). If ``None``, all triplets are used. For wide bins, the default values give a sampling noise of
        about 5% in the total variance, and up to 10-15% in ``get_CT`` alone. In ``get_BB`` and ``get_CT``, the random
        triplets of the two bispectra are independent, so the covariance between two different bispectra is the transpose of
        the one with the two exchanged only up to the noise of the sampling. For a joint data vector of several bispectra, use
        the same bins and seed for all of them, compute each pair once (and use its transpose), and check that the total
        covariance is positive definite, otherwise increase ``max_triplets`` and ``max_triplets_mixed``.
    max_triplets_mixed : int or None
        same as ``max_triplets``, for the terms of ``get_CT`` that depend on the relative orientation of the two triangles
        (4-halo, and 2-halo with a leg of each triangle in each halo). These need every pair of triplets with a common
        multipole, so they are the slowest ones to compute for many wide bins.
    seed : int or None
        seed of the random number generator, for ``max_triplets`` and ``max_triplets_mixed``.

    Returns
    -------
    cov : ndarray
        the covariance of the bin-averaged reduced bispectra, with shape ``(N_bins, N_bins_b)``.
    """

    binsA, binsB, same = _covariance_bins(l1_bins, l2_bins, l3_bins, l1_bins_b, l2_bins_b, l3_bins_b)
    tracers, profs = _per_leg(tracers, 'tracers'), _per_leg(profs, 'profs')
    tracers_b = tracers if tracers_b is None else _per_leg(tracers_b, 'tracers_b')
    profs_b   = profs   if profs_b   is None else _per_leg(profs_b, 'profs_b')
    fields    = list(zip(tracers + tracers_b, profs + profs_b))
    same      = same and all((tracers[i] is tracers_b[i]) and (profs[i] is profs_b[i]) for i in range(3))
    hmc._check_mass_def(*profs, *profs_b)

    tripA = _bin_triplets(binsA)
    tripB = tripA if binsB is binsA else _bin_triplets(binsB)
    shape = (len(tripA), len(tripB))

    #The samples of the two bispectra are independent, otherwise a triplet would be paired with itself too often. This does not
    #matter for the six-point term, where the same bins always have the same sample (s6), for a positive semi-definite result
    seed   = np.random.SeedSequence(seed).entropy   #The same seed for both if it is None
    rng    = np.random.default_rng(seed)
    sA, sB = [_sample_triplets(t, max_triplets, rng) for t in (tripA, tripB)]
    mA, mB = [_sample_triplets(t, max_triplets_mixed, rng) for t in (tripA, tripB)]
    s6     = _sample_triplets(tripB, max_triplets, np.random.default_rng(seed))
    ells   = np.unique(np.concatenate([s[0].ravel() for s in (sA, sB, mA, mB, s6)]))

    if get_CT:
        if cls is None:
            raise ValueError("cls must be provided if get_CT is True.")
        cls = _check_cls(cls, max(t.lmax for t in tripA + tripB))

    #A single grid for all of the terms. In a bispectrum of get_BB, one leg has the field of a leg from the other bispectrum,
    #and the trispectra do not have the kernels of the two legs that are paired.
    def swap(i, j):
        fA, fB = fields[:3], fields[3:]
        fA[i], fB[j] = fields[3 + j], fields[i]
        return fA, fB

    pairs = list(itertools.product(range(3), range(3)))
    terms = []
    if get_BB: terms += [(f, 4) for i, j in pairs for f in swap(i, j)]
    if get_CT: terms += [([fields[n] for n in range(6) if n not in (i, 3 + j)], 6) for i, j in pairs]
    if get_P6: terms += [(fields, 10)]
    cov = np.zeros(shape)
    if len(terms) == 0: return cov
    terms     = [([t for t, _ in f], power) for f, power in terms]
    chi, wchi = _limber_grid(cosmo, terms, ells[0], ells[-1], chi_min, chi_max, n_chi)

    if get_BB:
        #Bispectra where one leg of a triangle has the field of a leg from the other one, for the triplets of a sample
        def integral(samp, f):
            (t1, p1), (t2, p2), (t3, p3) = f
            B = lambda k1, k2, k3, a : halomod_bispectrum(cosmo, hmc, k1, k2, k3, a, p1, prof2 = p2, prof3 = p3,
                                                          p_of_k_a = p_of_k_a, suppress_1h = suppress_1h,
                                                          suppress_2h = suppress_2h)
            return [t1, t2, t3], list(samp[0].T), B

        #Each distinct one is computed once
        key   = lambda n, f : (n,) + tuple((id(t), id(p)) for t, p in f)
        todo  = {key(n, f) : integral(s, f) for i, j in pairs for n, s, f in zip((0, 1), (sA, sB), swap(i, j))}
        b_ell = dict(zip(todo, _limber_projections(cosmo, list(todo.values()), chi, wchi)))

        def project(samp, b, i, N):
            #Sum over the triplets of each bin, for every multipole of leg i
            t, ind, w = samp
            return csr_matrix((w * b, (ind, t[:, i])), shape = (N, ells[-1] + 1))

        inv = diags(1 / (2 * np.arange(ells[-1] + 1) + 1))
        for i, j in pairs:
            fA, fB = swap(i, j)
            HA, HB = project(sA, b_ell[key(0, fA)], i, shape[0]), project(sB, b_ell[key(1, fB)], j, shape[1])
            cov   += (HA @ inv @ HB.T).toarray()

    if get_CT or get_P6:
        #The multipoles of the samples as indices of ells
        sA, sB, mA, mB, s6 = [(np.searchsorted(ells, s[0]),) + s[1:] for s in (sA, sB, mA, mB, s6)]

        #All terms are sums over the distances, so these are split if the profiles for all of them take too much memory
        size = len({(id(t), id(p)) for t, p in fields}) * ells.size * hmc._mass.size
        n    = max(1, _BispectrumCovNG.SIZE_LEGS // size)
        for i in range(0, chi.size, n):
            model = _BispectrumCovNG(cosmo, hmc, fields, ells, chi[i:i + n], wchi[i:i + n], p_of_k_a)
            if get_CT: cov += model.cov_CT(sA, sB, cls, shape) + model.cov_CT_mixed(mA, mB, cls, shape)
            if get_P6: cov += model.cov_P6(sA, s6, shape)

    if same: cov = (cov + cov.T) / 2
    return cov / fsky


def halomod_bispectrum_response(cosmo, hmc, k1, k2, k3, a, prof, *, prof2 = None, prof3 = None,
                                p_of_k_a = 'linear', halo_bias_2 = None):

    """Response of the halo model bispectrum to a long-wavelength density mode,
    :math:`\\partial B(k_1, k_2, k_3) / \\partial \\delta_L`, for the super-sample covariance
    (:func:`angular_bispectrum_cov_SSC`). This is the equivalent for the bispectrum of the power spectrum response in
    :func:`pyccl.halos.halomod_Tk3D_SSC`. In the notation of :func:`~BaryonForge.utils.halomodel.halomod_bispectrum`,

    .. math::
       \\frac{\\partial B_{\\rm 1h}}{\\partial \\delta_L} = \\int dM\\,n(M)\\,b_1(M)\\,u_1 u_2 u_3

    .. math::
       \\frac{\\partial B_{\\rm 2h}}{\\partial \\delta_L} = \\left(\\frac{47}{21} - \\frac{1}{3}
       \\frac{d\\ln P}{d\\ln k_1}\\right) P(k_1)\\,I^{1}_{1}(k_1)\\,I^{23}_{1}(k_2, k_3)
       + P(k_1) \\left[I^{1}_{2}(k_1)\\,I^{23}_{1}(k_2, k_3) + I^{1}_{1}(k_1)\\,I^{23}_{2}(k_2, k_3)\\right] + {\\rm 2\\ perm.}

    .. math::
       \\frac{\\partial B_{\\rm 3h}}{\\partial \\delta_L} = \\left(\\frac{73}{21} - \\frac{1}{3}
       \\frac{d\\ln B_{\\rm tree}}{d\\ln k}\\right) B_{\\rm tree}\\,I^{1}_{1} I^{2}_{1} I^{3}_{1}
       + B_{\\rm tree} \\left[I^{1}_{2} I^{2}_{1} I^{3}_{1} + {\\rm 2\\ perm.}\\right]

    where :math:`d\\ln B_{\\rm tree}/d\\ln k` is for a change of the size of the triangle at fixed shape. The number of
    halos and their bias change with :math:`\\delta_L`, the large-scale structure grows faster in overdense regions
    (:math:`26/21` for the power spectrum and :math:`52/21` for the bispectrum), is relative to a different mean density
    (:math:`1`), and scales are dilated (derivatives). As in pyccl, the profiles of the halos do not change. The terms with
    :math:`I_2` (second-order bias) are not included by default. If a profile describes number counts (its
    ``is_number_counts`` is ``True``), its overdensity is relative to the mean in the survey, and
    :math:`-b_i B` is added for each of these legs, where :math:`b_i` is its large-scale bias. This is not done if galaxies are
    described by a matter profile and a tracer that contains their bias, see :func:`angular_bispectrum_cov_SSC`.

    This response was compared to simulations of the matter field at :math:`z < 0.2` and :math:`\\ell \\geq 67`. For a wide shell, it
    is 1-14% too low without the second-order bias, and 5-16% too high with it. For a thinner shell, it is between 1% too low
    and 16% too high without it, and 19-36% too high with it.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    hmc : :class:`~pyccl.halos.halo_model.HMCalculator`
        a halo model calculator.
    k1, k2, k3 : float or array_like
        sides of the triangle in comoving :math:`{\\rm Mpc}^{-1}`, one entry per triangle.
    a : float or array_like
        scale factor(s).
    prof, prof2, prof3 : :class:`~pyccl.halos.profiles.profile_base.HaloProfile`
        profiles of the three legs. ``prof2`` and ``prof3`` default to ``prof``. See
        :func:`~BaryonForge.utils.halomodel.halomod_bispectrum` for their normalization and numerical precision.
    p_of_k_a : str or :class:`~pyccl.pk2d.Pk2D`
        power spectrum used in the 2-halo and 3-halo terms. Default is ``'linear'``.
    halo_bias_2 : callable or None
        second-order halo bias :math:`b_2(M)`, with signature ``(cosmo, M, a)``, e.g.
        :class:`~BaryonForge.utils.halomodel.HaloBias2Lazeyras16`. If ``None`` (default), the terms with :math:`I_2` are
        not included.

    Returns
    -------
    dB : float or ndarray
        the response, with shape ``(N_a, N_triangles)``. Scalar inputs squeeze the corresponding dimension.
    """

    K     = _check_triangles(k1, k2, k3)
    a_use = np.atleast_1d(a).astype(float)
    profs = [prof, prof if prof2 is None else prof2, prof if prof3 is None else prof3]
    hmc._check_mass_def(*profs)
    pk2d  = cosmo.parse_pk(p_of_k_a)

    out   = _in_batches(lambda K : _bispectrum_response(cosmo, hmc, K, a_use, profs, pk2d, halo_bias_2), hmc, K)
    return _squeeze_output(out, a, k1, k2, k3)


def _bispectrum_response(cosmo, hmc, K, a_use, profs, pk2d, halo_bias_2):
    #The calculation of halomod_bispectrum_response, for a batch of triangles
    k_unique, inv = np.unique(np.concatenate([*K, _K_ANCHORS]), return_inverse = True)
    inv   = np.ravel(inv)[:3 * K[0].size].reshape(3, K[0].size)
    perms = [(0, 1, 2), (1, 0, 2), (2, 0, 1)]

    out = np.zeros([a_use.size, K[0].size])
    for ia, aa in enumerate(a_use):

        hmc._get_ingredients(cosmo, aa, get_bf = True)
        u    = _fourier_profiles(cosmo, hmc, profs, k_unique, aa)
        legs = lambda integrate, n : _integrate_legs(integrate, [u[i] for i in n], [inv[i] for i in n])

        #The integrals I_1 and I_2 for the legs (key i) and pairs of legs (key (j, l))
        if halo_bias_2 is not None: integrate_b2 = _integrator_b2(cosmo, hmc, halo_bias_2, aa)
        I1, I2 = {}, {}
        for n in [0, 1, 2, *[(j, l) for _, j, l in perms]]:
            I1[n] = legs(hmc._integrate_over_mbf, np.atleast_1d(n))
            I2[n] = 0 if halo_bias_2 is None else legs(integrate_b2, np.atleast_1d(n))

        #Logarithmic derivatives with respect to the size of the triangle, from a small dilation of all sides
        eps    = 1e-3
        P      = [pk2d(k, aa, cosmo = cosmo) for k in K]
        Pp, Pm = [[pk2d(k * np.exp(s * eps), aa, cosmo = cosmo) for k in K] for s in (1, -1)]
        dP     = [(p - m) / (2 * eps) for p, m in zip(Pp, Pm)]
        Bt     = _Btree(*K, *P)
        dBt    = (_Btree(*K, *Pp) - _Btree(*K, *Pm)) / (2 * eps)

        B1h = legs(hmc._integrate_over_mf, (0, 1, 2))
        dB  = legs(hmc._integrate_over_mbf, (0, 1, 2))
        B2h = 0
        for i, j, l in perms:
            B2h = B2h + P[i] * I1[i] * I1[(j, l)]
            dB  = dB  + (47/21 * P[i] - dP[i] / 3) * I1[i] * I1[(j, l)] + P[i] * (I2[i] * I1[(j, l)] + I1[i] * I2[(j, l)])
        B3h = Bt * I1[0] * I1[1] * I1[2]
        dB  = dB + (73/21 * Bt - dBt / 3) * I1[0] * I1[1] * I1[2]
        dB  = dB + Bt * (I2[0] * I1[1] * I1[2] + I1[0] * I2[1] * I1[2] + I1[0] * I1[1] * I2[2])

        for p in profs:
            if getattr(p, 'is_number_counts', False):
                #The large-scale bias, at k = 0.01/Mpc. The anchors keep the grid of CCL's FFTLog wide.
                b  = ccl.halos.halomod_bias_1pt(cosmo, hmc, np.insert(_K_ANCHORS, 1, 1e-2), aa, p)[1]
                dB = dB - b * (B1h + B2h + B3h)
        out[ia] = dB

    return out


def angular_bispectrum_cov_SSC(cosmo, tracers, l1_bins, l2_bins, l3_bins, db_of_k_a, *,
                               tracers_b = None, l1_bins_b = None, l2_bins_b = None, l3_bins_b = None, db_of_k_a_b = None,
                               sigma2_B = None, fsky = 1.0, chi_min = None, chi_max = None, n_chi = 64,
                               max_triplets = 300, seed = 0):

    """Super-sample covariance of binned angular bispectra, from density modes larger than the survey, in the Limber
    approximation. This follows :func:`pyccl.covariances.angular_cl_cov_SSC`,

    .. math::
       {\\rm Cov}_{\\rm SSC} = \\int \\frac{d\\chi}{\\chi^8}\\,\\sigma^2_B(\\chi)
       \\left\\langle W_1 W_2 W_3\\,\\frac{\\partial B}{\\partial \\delta_L} \\right\\rangle_A
       \\left\\langle W'_1 W'_2 W'_3\\,\\frac{\\partial B'}{\\partial \\delta_L} \\right\\rangle_B,

    where :math:`W_i` are the kernels of the tracers (see :func:`angular_bispectrum`), and the averages are over the triplets
    of multipoles in each bin, weighted by their number of modes as in :func:`bin_averaged_angular_bispectrum`. It should be
    summed to the other parts of the covariance, :func:`angular_bispectrum_cov_G` and :func:`angular_bispectrum_cov_NG`.

    The overdensity of galaxies is measured relative to their mean in the survey, which reduces their response by
    :math:`b_g B` for each galaxy leg. :func:`halomod_bispectrum_response` only includes this if the profile describes
    number counts. If the galaxies are instead given by a matter profile and a number counts tracer with a bias
    :math:`b_g(a)`, subtract it in ``db_of_k_a``. For example, for a bispectrum with two galaxy legs, it should return
    ``halomod_bispectrum_response(...) - 2 * b_g(a) * halomod_bispectrum(...)``. Otherwise, the covariance is
    overestimated by a factor of 2 or (much) more.

    Simulations with a periodic box do not have modes larger than the box, so this part of the covariance has only been
    tested against simulations through the response to the (small) density fluctuations of a shell.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    tracers : :class:`~pyccl.tracers.Tracer` or list
        the tracers of the three legs of the first bispectrum, or a single one for all legs.
    l1_bins, l2_bins, l3_bins : array_like
        the multipole bins of the first bispectrum, with shape ``(N_bins, 2)`` (see :func:`triangle_bins` with
        ``multipoles = True``).
    db_of_k_a : callable
        the response of the 3D bispectrum to a long-wavelength density mode, with signature ``db_of_k_a(k1, k2, k3, a)``
        as for ``b_of_k_a`` in :func:`angular_bispectrum`, e.g.
        ``lambda k1, k2, k3, a : halomod_bispectrum_response(cosmo, hmc, k1, k2, k3, a, prof)``.
    tracers_b, l1_bins_b, l2_bins_b, l3_bins_b, db_of_k_a_b : object or None
        the tracers, bins and response of the second bispectrum. Default to those of the first.
    sigma2_B : tuple of arrays or None
        ``(a, sigma2_B(a))``, the variance of the projected density in the footprint as a function of the scale factor (in
        increasing order), e.g. from :func:`pyccl.covariances.sigma2_B_from_mask`. If ``None``, a circular footprint with a sky
        fraction ``fsky`` is assumed (:func:`pyccl.covariances.sigma2_B_disc`). It varies quickly near :math:`a = 1`, so for
        low-redshift tracers such as tSZ use a fine grid (e.g. ``a_arr = np.linspace(0.15, 1, 300)``) and not the default
        ``a_arr`` of pyccl, for which the errors exceed 20% at :math:`\\ell < 50`.
    fsky : float
        sky fraction. Only used if ``sigma2_B`` is ``None``. Default is 1.
    chi_min, chi_max : float or None
        integration range of the Limber integral in comoving Mpc, see :func:`angular_bispectrum`.
    n_chi : int
        number of samples across the kernel of each contribution to the tracers, see :func:`angular_bispectrum`.
        Default is 64.
    max_triplets, seed : int or None
        maximum number of triplets for the average of the response in each bin, and the seed of their random selection, see
        :func:`bin_averaged_angular_bispectrum`. For the default of 300, the sampling noise of the variance is about 2% for
        narrow bins (7 per decade) and 6% for wide ones (3 per decade).

    Returns
    -------
    cov : ndarray
        the covariance of the bin-averaged reduced bispectra, with shape ``(N_bins, N_bins_b)``.
    """

    binsA, binsB, same = _covariance_bins(l1_bins, l2_bins, l3_bins, l1_bins_b, l2_bins_b, l3_bins_b)
    tracers     = _per_leg(tracers, 'tracers')
    same        = same and (tracers_b is None) and (db_of_k_a_b is None)
    tracers_b   = tracers if tracers_b is None else _per_leg(tracers_b, 'tracers_b')
    db_of_k_a_b = db_of_k_a if db_of_k_a_b is None else db_of_k_a_b

    lmin = min(np.min(np.ceil(b[:, 0])) for b in (*binsA, *binsB))
    lmax = max(np.max(b[:, 1]) for b in (*binsA, *binsB))
    chi, wchi = _limber_grid(cosmo, [(tracers + tracers_b, 8)], lmin, lmax, chi_min, chi_max, n_chi)
    a    = ccl.scale_factor_of_chi(cosmo, chi)

    if sigma2_B is None:
        s2B = ccl.sigma2_B_disc(cosmo, a_arr = a[::-1], fsky = fsky)[::-1]
    else:
        a_B, s2B = [np.asarray(x, dtype = float) for x in sigma2_B]
        if (a_B.ndim != 1) or (a_B.shape != s2B.shape) or np.any(np.diff(a_B) <= 0) or np.any(s2B <= 0):
            raise ValueError("sigma2_B must be a tuple of two 1D arrays (a, sigma2_B(a)), with increasing a and positive "
                             "sigma2_B.")
        if (a.min() < a_B[0] * (1 - 1e-6)) or (a.max() > a_B[-1] * (1 + 1e-6)):
            raise ValueError(f"sigma2_B must cover the range of the Limber integral, a = {a.min():.4f} - {a.max():.4f}.")
        s2B = np.exp(CubicSpline(a_B, np.log(s2B))(a))

    def response(tracers, bins, db):
        def integrand(l1, l2, l3):
            L, out = [l1, l2, l3], np.zeros([chi.size, l1.size])
            for j in range(chi.size):
                W = [_limber_weight(t, l, chi[j], a[j]) for t, l in zip(tracers, L)]
                with _explain_ccl_error(a[j]):
                    out[j] = W[0] * W[1] * W[2] * np.reshape(db(*[(l + 0.5) / chi[j] for l in L], a[j]), l1.size)
            return out
        return bin_averaged_angular_bispectrum(integrand, *bins, max_triplets = max_triplets, seed = seed)

    RA = response(tracers, binsA, db_of_k_a)
    RB = RA if same else response(tracers_b, binsB, db_of_k_a_b)
    return (RA.T * (wchi * s2B / chi**8)) @ RB
