import numbers
import itertools
import numpy as np
import pyccl as ccl
from scipy.fft import fht
from scipy.signal import lfilter
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import gammaln
from .halomodel import _check_triangles, _Btree

__all__ = ['triangle_bins', 'bin_averaged_bispectrum', 'angular_bispectrum',
           'bin_averaged_angular_bispectrum', 'angular_bispectrum_cov_G']

#Default largest wavenumber [1/Mpc] of the Limber integral at the smallest multipole (sets the default chi_min)
_K_MAX_LIMBER = 1e2

#Wavenumber [1/Mpc] above which the non-Limber calculation tapers the kernels (see _FKEMBispectrum)
_K_SAFE = 10

#Number of scale factors at which the large-scale amplitudes (b_lin) are evaluated and interpolated
_N_A_BLIN = 64


def triangle_bins(edges, ordered = True, multipoles = False):

    """All triplets of bins, from a single set of bin edges, that contain closed triangles.
    The bins are :math:`[e_n, e_{n+1})`, and a triplet of bins is kept if some triangle with sides
    in those bins closes, i.e. :math:`{\\rm lo}_a < {\\rm hi}_b + {\\rm hi}_c` for every leg :math:`a`.
    For multipoles, a triplet of bins is kept if it contains a closed triangle of integer multipoles
    with an even sum (otherwise the full-sky bispectrum vanishes).
    The output can be passed as the ``k1_bins, k2_bins, k3_bins`` of :func:`bin_averaged_bispectrum` or the
    ``l1_bins, l2_bins, l3_bins`` of :func:`bin_averaged_angular_bispectrum` and :func:`angular_bispectrum_cov_G`.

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
            keep = _has_angular_triangle(*[(lo[i], hi[i]) for i in n])
        else:
            keep = all(lo[n[a]] < hi[n[b]] + hi[n[c]] for a, b, c in [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
        if keep: out.append(n)

    n = np.array(out, dtype = int).reshape(-1, 3)
    return tuple(np.stack([lo[n[:, i]], hi[n[:, i]]], axis = 1) for i in range(3))


def _has_angular_triangle(b1, b2, b3):
    #Whether the bins (lo <= l < hi) contain integer multipoles that close and have an even sum. For every
    #(l1, l2), l3 must lie in [max(lo3, |l1 - l2|), min(hi3 - 1, l1 + l2)] with the parity of l1 + l2.
    l1, l2 = np.meshgrid(*[np.arange(np.ceil(b[0]), np.ceil(b[1])) for b in (b1, b2)], indexing = 'ij')
    lo3 = np.maximum(np.ceil(b3[0]), np.abs(l1 - l2))
    hi3 = np.minimum(np.ceil(b3[1]) - 1, l1 + l2)
    lo3 = lo3 + (lo3 + l1 + l2) % 2  #Smallest candidate with the right parity
    return bool(np.any(lo3 <= hi3))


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
      quadrature in :math:`k_1, k_2` and in :math:`k_3`, with the :math:`k_3` interval clipped
      to the triangle inequality, :math:`|k_1 - k_2| \\leq k_3 \\leq k_1 + k_2`.
    - ``'discrete'``: the average over the discrete modes :math:`\\mathbf{q} = k_f\\mathbf{n}` of a
      periodic box of side ``boxsize``, with :math:`k_f = 2\\pi/L` and integer :math:`\\mathbf{n}`,
      as measured by FFT-based estimators. The average is estimated from ``n_samples`` triangles
      drawn uniformly (with replacement) from all closed triangles in the bin, so it converges to
      the exact discrete average. This matters for bins with few modes, e.g. near the fundamental
      mode. The :math:`\\mathbf{q} = 0` mode is excluded, and the bins should be below the Nyquist
      frequency of the estimator's grid. The memory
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
    is accurate anyway, so the difference between the two projections is unaffected.
    """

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
        if key in self.cache: return self.cache[key]

        K, der = self._kernel(tracer, b)
        f   = tracer.get_f_ell(np.array([float(ell)]))[:, 0]
        cht = max(self.chi_min, (ell + 0.5) / _K_SAFE)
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
            out = out + np.trapz(x**3 * uc * R, dx = self.dln)
        return out


    def limber(self, tracers, ells, b_lin = (None, None, None)):
        """Limber reduced bispectrum of the same tree-level bispectrum and (tapered) kernels."""
        x  = self.r[self.xmask]
        D2 = self.D[self.xmask]**2
        k  = [(l + 0.5) / x for l in ells]
        P  = [self.pk2d(kk, 1.0) * D2 for kk in k]
        W  = [self.leg(t, l, b)['W'] for t, l, b in zip(tracers, ells, b_lin)]
        return np.trapz(W[0] * W[1] * W[2] * _Btree(*k, *P) / x**3, dx = self.dln)


def angular_bispectrum(cosmo, tracer1, tracer2, tracer3, ell1, ell2, ell3, b_of_k_a, *,
                       chi_min = None, chi_max = None, n_chi = 256,
                       l_limber = -1, limber_max_error = 0.01, non_limber_integration_method = 'FKEM',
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
    (e.g. weak lensing) are further divided by :math:`(\\ell_i + 1/2)^2`.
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
    its own leg. For halo-model bispectra, use :func:`~BaryonForge.utils.halomodel.halomod_large_scale_bias`, which
    gives the large-scale limit of the 3-halo term. The second-order bias terms are not included in the correction.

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
        integration range of the Limber integral in comoving Mpc. By default, ``chi_min`` is the smallest
        ``chi_min`` of the three tracers, but at least :math:`(\\ell_{\\rm min} + 1/2) / (100\\,{\\rm Mpc}^{-1})`, and
        ``chi_max`` is the smallest ``chi_max`` of the three tracers (the product of the kernels
        vanishes beyond it). Set ``chi_max`` to exclude redshifts where ``b_of_k_a`` is not valid
        (e.g. the halo model at the very high redshifts of the CMB lensing kernel).
    n_chi : int
        number of samples of the integral, which uses Simpson's rule on a logarithmic grid in
        :math:`\\chi`. Default is 256.
    l_limber : int, float or 'auto'
        triangles whose smallest multipole is below ``l_limber`` receive the non-Limber correction.
        If ``'auto'``, the triangles are corrected in increasing order of their smallest multipole,
        until the correction is smaller than ``limber_max_error`` (relative to the Limber result);
        the remaining triangles use the Limber approximation. Default is -1 (Limber for all triangles).
    limber_max_error : float
        maximum fractional error of the Limber approximation, for ``l_limber = 'auto'``.
    non_limber_integration_method : str
        method for the non-Limber correction. Currently only ``'FKEM'`` (see above).
    p_of_k_a_lin : str or :class:`~pyccl.pk2d.Pk2D`
        linear power spectrum for the non-Limber correction, used at :math:`a = 1` and scaled with the
        linear growth factor. Default is ``'linear'``.
    b_lin : callable, list of callables, or None
        the large-scale amplitudes :math:`b_i(a)` of the fields of the three legs, for the non-Limber correction.
        Either one callable for all legs, or a list of three (with ``None`` for matter, :math:`b = 1`), e.g.
        ``[None, None, lambda a : halomod_large_scale_bias(cosmo, hmc, a, prof3)]`` for two matter legs and a
        pressure leg. Each is evaluated at 64 scale factors spanning its leg's kernel and interpolated, so it may
        be expensive. Default is ``None`` (all legs are matter).
    fkem_chi_min : float
        the kernels in the non-Limber correction are smoothly suppressed below
        :math:`\\chi_t = {\\rm max}[{\\tt fkem\\_chi\\_min}, (\\ell + 1/2) / (10\\,{\\rm Mpc}^{-1})]`, in comoving Mpc,
        in both its exact and Limber parts, so this only removes the region where the Limber approximation
        is accurate. Default is 1.
    fkem_Nchi : int
        number of samples of the logarithmic grid (from :math:`10^{-2}` to :math:`10^6` Mpc) used by FFTLog in
        the non-Limber correction. Default is :math:`2^{14}`.
    return_meta : bool
        if ``True``, also return a dictionary with the ``l_limber`` that was used (useful for ``'auto'``).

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
    if (non_limber_integration_method != 'FKEM') and (l_limber == 'auto' or l_limber > 0):
        raise ValueError("non_limber_integration_method must be 'FKEM'.")

    if (b_lin is None) or callable(b_lin):
        b_lin = [b_lin] * 3
    if (len(b_lin) != 3) or any((b is not None) and (not callable(b)) for b in b_lin):
        raise ValueError("b_lin must be None, a callable, or a list of three callables (or None).")

    if chi_min is None:
        #Kernels vanish below their chi_min, but the tracer's chi_min can be large for kernels
        #that are small (yet non-zero) at low chi. So use the smallest one, which is always safe.
        chis    = [t.chi_min for t in tracers if t.chi_min is not None]
        chi_min = max([min(chis + [np.inf]), (np.min(ells) + 0.5) / _K_MAX_LIMBER])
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
        for i in order:
            #Only the triangles that are corrected need integer multipoles
            e = np.array([L[i] for L in ells])
            if np.any(np.abs(e - np.round(e)) > 1e-8) or np.any(e < 2):
                raise ValueError(f"The non-Limber correction requires integer multipoles >= 2, not {tuple(e)}.")
            e    = [int(round(l)) for l in e]
            corr = fkem.exact(tracers, e, b_lin) - fkem.limber(tracers, e, b_lin)
            done = (l_limber == 'auto') and (np.abs(corr) < limber_max_error * np.abs(out[i]))
            out[i] += corr
            if done:
                l_used = lmin[i]
                break
        else:
            #With 'auto', every triangle was corrected
            if l_limber == 'auto': l_used = np.max(lmin)

    if (np.ndim(ell1) == 0) and (np.ndim(ell2) == 0) and (np.ndim(ell3) == 0):
        out = out[0]
    if return_meta:
        return out, {'l_limber' : l_used}
    return out


def _wigner3j_000_sq(l1, l2, l3):
    #The squared Wigner 3j symbol (l1 l2 l3; 0 0 0) for integer multipoles, which vanishes unless
    #l1 + l2 + l3 is even and the multipoles close a triangle (e.g. Edmonds 1957, eq. 3.7.17).
    l1, l2, l3 = [np.asarray(l, dtype = float) for l in (l1, l2, l3)]
    L  = l1 + l2 + l3
    g  = L / 2
    ok = (L % 2 == 0) & (l3 >= np.abs(l1 - l2)) & (l3 <= l1 + l2)
    lf = lambda n : gammaln(np.where(ok, n, 0) + 1)
    out = (lf(L - 2 * l1) + lf(L - 2 * l2) + lf(L - 2 * l3) - lf(L + 1)
           + 2 * (lf(g) - lf(g - l1) - lf(g - l2) - lf(g - l3)))
    return np.where(ok, np.exp(out), 0.0)


def _angular_triplets(b1, b2, b3):
    #The integer triplets (l1, l2, l3) in a bin (each with lo <= l < hi) that close and have an even sum,
    #and their number of full-sky modes N = (2 l1 + 1)(2 l2 + 1)(2 l3 + 1)/(4 pi) (l1 l2 l3; 0 0 0)^2
    L  = np.meshgrid(*[np.arange(np.ceil(b[0]), np.ceil(b[1])) for b in (b1, b2, b3)], indexing = 'ij')
    L  = [l.ravel() for l in L]
    N  = (2 * L[0] + 1) * (2 * L[1] + 1) * (2 * L[2] + 1) / (4 * np.pi) * _wigner3j_000_sq(*L)
    ok = N > 0
    return np.stack([l[ok] for l in L], axis = -1).astype(int), N[ok]


def _check_angular_bins(l1_bins, l2_bins, l3_bins):
    bins = [_check_bins(b, n) for b, n in zip([l1_bins, l2_bins, l3_bins], ['l1_bins', 'l2_bins', 'l3_bins'])]
    bins = np.broadcast_arrays(*bins)
    if np.any(np.stack(bins)[..., 0] < 1):
        raise ValueError("Multipole bins must start at ell >= 1.")
    return bins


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
        All triplets of all bins are passed in a single call.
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
    rng  = np.random.default_rng(seed)

    samples = []
    for i in range(Nbin):
        t, N = _angular_triplets(bins[0][i], bins[1][i], bins[2][i])
        if N.size == 0:
            raise ValueError(f"Bin {i} contains no closed multipole triangles with an even sum.")
        if (max_triplets is not None) and (N.size > max_triplets):
            t = t[rng.choice(N.size, size = max_triplets, p = N / N.sum())]
            N = np.ones(max_triplets)
        samples.append((t, N))

    t   = np.concatenate([s[0] for s in samples])
    N   = np.concatenate([s[1] for s in samples])
    ind = np.repeat(np.arange(Nbin), [s[1].size for s in samples])

    b   = np.asarray(b_of_ell(*t.T.astype(float)))
    out = np.zeros(b.shape[:-1] + (Nbin,))
    for i in range(Nbin):
        m = ind == i
        out[..., i] = np.sum(b[..., m] * N[m], axis = -1) / np.sum(N[m])

    return out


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
    disconnected (Gaussian) part of the covariance, with the usual :math:`1/f_{\\rm sky}` scaling for partial skies.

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

    cls = np.asarray(cls, dtype = float)
    if (cls.ndim != 3) or (cls.shape[:2] != (3, 3)):
        raise ValueError("cls must have shape (3, 3, ell_max + 1).")

    binsA = _check_angular_bins(l1_bins, l2_bins, l3_bins)
    if (l1_bins_b is None) and (l2_bins_b is None) and (l3_bins_b is None):
        binsB = binsA
    else:
        binsB = _check_angular_bins(*[a if b is None else b for a, b in zip([l1_bins, l2_bins, l3_bins], [l1_bins_b, l2_bins_b, l3_bins_b])])

    tripA = [_angular_triplets(binsA[0][i], binsA[1][i], binsA[2][i]) for i in range(binsA[0].shape[0])]
    tripB = tripA if binsB is binsA else [_angular_triplets(binsB[0][i], binsB[1][i], binsB[2][i]) for i in range(binsB[0].shape[0])]
    WA, WB = [np.array([np.sum(N) for _, N in trip]) for trip in (tripA, tripB)]
    if np.any(WA == 0) or np.any(WB == 0):
        raise ValueError("Every bin must contain closed multipole triangles with an even sum.")

    lmax = max(np.max(t) for t, _ in tripA + tripB)
    if cls.shape[-1] <= lmax:
        raise ValueError(f"cls must extend to ell = {lmax}, the largest multipole in the bins.")

    loB = np.stack([b[:, 0] for b in binsB], axis = 1)
    hiB = np.stack([b[:, 1] for b in binsB], axis = 1)

    cov = np.zeros([len(tripA), len(tripB)])
    for a, (t, N) in enumerate(tripA):
        for s in itertools.permutations(range(3)):
            #Leg i of the first bispectrum is paired with leg s[i] of the second, which then has multipole t[:, i]
            tp = np.empty_like(t)
            tp[:, list(s)] = t
            w  = N * cls[0, s[0], t[:, 0]] * cls[1, s[1], t[:, 1]] * cls[2, s[2], t[:, 2]]

            #Only the bins that overlap the range of the paired triplets
            cand = np.flatnonzero(np.all((loB <= tp.max(axis = 0)) & (hiB > tp.min(axis = 0)), axis = 1))
            for b in cand:
                m = np.all((tp >= loB[b]) & (tp < hiB[b]), axis = 1)
                cov[a, b] += np.sum(w[m])

    return cov / np.outer(WA, WB) / fsky
