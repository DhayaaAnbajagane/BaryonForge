import numpy as np
import pyccl as ccl
from scipy.optimize import brentq
from scipy.integrate import simpson
from pyccl.halos.halo_model import HMCalculator
from pyccl import unlock_instance

__all__ = ['FlexibleHMCalculator', 'HaloBias2Lazeyras16', 'bispectrum_tree', 'halomod_bispectrum', 'halomod_large_scale_bias',
           'bihalofit_bispectrum']

class FlexibleHMCalculator(HMCalculator):

    """A modified version of CCL's ``HMCalculator`` that implements a set of methods for
    computing various halo model quantities. A lot of these quantities
    will involve integrals of the sort:

    .. math::
       \\int dM\\,n(M,a)\\,f(M,k,a),

    where :math:`n(M,a)` is the halo mass function, and :math:`f` is
    an arbitrary function of mass, scale factor and Fourier scales.

    We have modified the class to also allow for M_delta, the spherical overdensity
    mass used when computing the mass function or bias, to be different from M_tot,
    the actual total mass of the halo if we integrate the density profile to infinity.
    This is an important effect when profiles are not truncated at R_delta. The low-mass
    counterterms of the mass integrals then use M_tot, so that the integrals of the matter
    profiles over the mass function and bias recover the mean matter density on large scales.
    This applies to both :func:`pyccl.halos.halomod_power_spectrum` and :func:`halomod_bispectrum`.

    Parameters
    ----------
    mass_function : str or :class:`~pyccl.halos.halo_model_base.MassFunc`
        the mass function to use
    halo_bias : str or :class:`~pyccl.halos.halo_model_base.HaloBias`
        the halo bias function to use
    halo_m_to_mtot : function
        A function that converts M_delta mass to M_tot (latter integrated to r = infinity).
        Use an instance of the :class:`~BaryonForge.Profiles.misc.Mdelta_to_Mtot` class. It is called
        every time a halo model quantity is computed, so if its profile is slow to evaluate (not tabulated), wrap the
        profile in :class:`~BaryonForge.utils.Cache.CachedProfile`.
    mass_def : str or :class:`~pyccl.halos.massdef.MassDef`
        the halo mass definition to use
    log10M_min : float
        lower bound of the mass integration range (base-10 logarithmic). Default is 9 (CCL's is 8), since
        some Schneider19 profiles are not accurate for masses near :math:`10^8 M_\\odot`.
    log10M_max : float
        upper bound of the mass integration range (base-10 logarithmic).
    nM : int
        number of uniformly-spaced samples in :math:`\\log_{10}(M)` to be used in the mass integrals.
    integration_method_M : str
        integration method to use in the mass integrals. Options: "simpson" and "spline".
    """ # noqa

    def __init__(self, *, mass_function, halo_bias, halo_m_to_mtot, mass_def = None,
                 log10M_min = 9., log10M_max = 16., nM = 128,
                 integration_method_M = 'simpson',):

        self.halo_m_to_mtot = halo_m_to_mtot
        super().__init__(mass_function = mass_function,
                         halo_bias = halo_bias,
                         mass_def  = mass_def,
                         log10M_min = log10M_min, log10M_max = log10M_max, nM = nM,
                         integration_method_M = integration_method_M)
        self._mtot = None

    @unlock_instance(mutate=False)
    def _get_mass_function(self, cosmo, a, rho0):
        # Compute the mass function at this cosmo and a. M_tot is always recomputed, as it
        # also changes with the parameters of the profile (e.g. through set_parameter).
        mtot = self.halo_m_to_mtot(cosmo, self._mass, a)
        if (a != self._a_mf or cosmo != self._cosmo_mf
                or rho0 != getattr(self, '_rho0_mf', None)
                or not np.array_equal(mtot, self._mtot)):
            self._mf = self.mass_function(cosmo, self._mass, a)
            self._mtot  = mtot
            self._mtot0 = self._mtot[0]
            integ = self._integrator(self._mf*self._mtot, self._lmass)
            self._mf0 = (rho0 - integ) / self._mtot0
            self._cosmo_mf, self._a_mf = cosmo, a  # cache
            self._rho0_mf = rho0
            self._cosmo_bf, self._a_bf = None, None  # the bias counterterm uses M_tot too

    @unlock_instance(mutate=False)
    def _get_halo_bias(self, cosmo, a, rho0):
        # Compute the halo bias at this cosmo and a.
        if (a != self._a_bf or cosmo != self._cosmo_bf
                or rho0 != getattr(self, '_rho0_bf', None)):
            self._bf = self.halo_bias(cosmo, self._mass, a)
            integ = self._integrator(self._mf*self._bf*self._mtot, self._lmass)
            self._mbf0 = (rho0 - integ) / self._mtot0
            self._cosmo_bf, self._a_bf = cosmo, a  # cache
            self._rho0_bf = rho0


class HaloBias2Lazeyras16(object):

    """Second-order halo bias, :math:`b_2(M)`, from the :math:`b_2(b_1)` fit
    of Lazeyras et al. (2016, arXiv:1511.01096),

    .. math::
       b_2 = 0.412 - 2.143\\,b_1 + 0.929\\,b_1^2 + 0.008\\,b_1^3,

    where :math:`b_1(M)` is any first-order halo bias. The convention is
    :math:`\\delta_h = b_1\\delta + (b_2/2)\\,\\delta^2`. Instances are callables
    with signature ``(cosmo, M, a)``, so they can be passed as the ``halo_bias_2``
    argument of :func:`halomod_bispectrum`.

    Parameters
    ----------
    halo_bias : :class:`~pyccl.halos.halo_model_base.HaloBias`
        the first-order halo bias, e.g. ``hmc.halo_bias`` of the halo model calculator.
    """

    def __init__(self, halo_bias):
        self.halo_bias = halo_bias

    def __call__(self, cosmo, M, a):
        b1 = self.halo_bias(cosmo, M, a)
        return 0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3


#Wavenumbers [1/Mpc] always included when evaluating Fourier profiles (see halomod_bispectrum)
_K_ANCHORS = np.array([1e-4, 1e2])

#Approximate number of (wavenumber, mass) and (triangle, mass) elements per array
_LOW_MEM_SIZE = 4_000_000


def _in_batches(f, hmc, K):
    #f(K), with shape (N_a, N_triangles), in batches of triangles so that the Fourier profiles are not evaluated for too many
    #wavenumbers at once. There is a single batch if there are few different wavenumbers, whatever the number of triangles.
    n = max(1, _LOW_MEM_SIZE // hmc._mass.size)
    if np.unique(K).size <= n: return f(K)
    n = max(1, n // 3) #Each triangle has up to three new wavenumbers
    #Every batch also has two triangles with the smallest and largest wavenumbers, so that all of them use the same grid in
    #CCL's FFTLog, and the result does not depend on the size of the batches
    ends = [np.min(K), np.max(K)]
    return np.concatenate([f([np.r_[k[i:i + n], ends] for k in K])[:, :-2] for i in range(0, K[0].size, n)], axis = 1)


def _integrate_legs(integrate, u, inv):
    #The mass integral of the product of the profiles of one or several legs, for every triangle. Here u has the profile of
    #each leg, with shape (N_k, N_M), and inv has the indices of the triangles in N_k.
    if len(u) == 1: return integrate(u[0])[inv[0]]
    n   = max(1, _LOW_MEM_SIZE // u[0].shape[1])
    out = []
    for i in range(0, max(inv[0].size, 1), n):
        p = u[0][inv[0][i:i + n]]
        for x, j in zip(u[1:], inv[1:]): p *= x[j[i:i + n]]
        out.append(integrate(p))
    return np.concatenate(out)


def _check_triangles(k1, k2, k3):
    #Broadcast the three sides to 1D arrays and verify they close into a triangle.
    #Folded/collinear triangles (k3 = k1 + k2) are allowed.
    k1, k2, k3 = np.broadcast_arrays(*[np.atleast_1d(k).astype(float) for k in (k1, k2, k3)])
    if (k1.ndim > 1):
        raise ValueError("k1, k2, k3 must be scalars or 1D arrays.")
    if np.any(k1 <= 0) or np.any(k2 <= 0) or np.any(k3 <= 0):
        raise ValueError("All wavenumbers must be positive.")
    ksum = k1 + k2 + k3
    kmax = np.maximum(np.maximum(k1, k2), k3)
    if np.any(2*kmax > ksum * (1 + 1e-10)):
        raise ValueError("(k1, k2, k3) do not form a closed triangle for some configurations.")
    return k1, k2, k3


def _squeeze_output(out, a, k1, k2, k3):
    #Mimic the pyccl convention: squeeze the scale factor and/or k axis for scalar inputs.
    if np.ndim(a) == 0:
        out = np.squeeze(out, axis = 0)
    if (np.ndim(k1) == 0) and (np.ndim(k2) == 0) and (np.ndim(k3) == 0):
        out = np.squeeze(out, axis = -1)
    return out


def _F2(k1, k2, k3):
    #Tree-level SPT kernel F2(q1, q2) written in terms of the triangle sides, with |q1 + q2| = k3.
    mu = np.clip(0.5 * (k3**2 - k1**2 - k2**2) / (k1 * k2), -1, 1)
    return 5/7 + 0.5 * mu * (k1/k2 + k2/k1) + 2/7 * mu**2


def _Btree(k1, k2, k3, P1, P2, P3):
    return 2 * (_F2(k1, k2, k3) * P1 * P2 + _F2(k2, k3, k1) * P2 * P3 + _F2(k3, k1, k2) * P3 * P1)


def _fourier_profiles(cosmo, hmc, profs, k, a):
    #Normalized Fourier profiles on a sorted array of unique wavenumbers, with shape (N_k, N_M) for each profile.
    #Identical profile objects are only evaluated once. The array should include _K_ANCHORS (see halomod_bispectrum).
    out = {}
    for p in profs:
        if id(p) not in out:
            norm = p.get_normalization(cosmo, a, hmc = hmc)
            out[id(p)] = np.reshape(p.fourier(cosmo, k, hmc._mass, a) / norm, (hmc._mass.size, k.size)).T
    return [out[id(p)] for p in profs]


def _integrator_b2(cosmo, hmc, halo_bias_2, a):
    #The mass integral with weight n(M) b_2(M), for arrays whose last axis is the mass. The counterterm makes
    #int dM n b2 M_tot = 0, using the same low-mass lumping as the mf0/mbf0 terms of the calculator.
    b2    = halo_bias_2(cosmo, hmc._mass, a)
    mtot  = getattr(hmc, '_mtot', hmc._mass)
    mb2f0 = -hmc._integrator(hmc._mf * b2 * mtot, hmc._lmass) / mtot[0]
    return lambda f : hmc._integrator(hmc._mf * b2 * f, hmc._lmass) + mb2f0 * f[..., 0]


def bispectrum_tree(cosmo, k1, k2, k3, a, p_of_k_a = 'linear', extrap_pk = False):

    """Tree-level perturbation-theory matter bispectrum,

    .. math::
       B(k_1, k_2, k_3) = 2F_2(\\mathbf{k}_1, \\mathbf{k}_2)P(k_1)P(k_2) + {\\rm 2\\ perm.},

    for a general triangle configuration.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    k1, k2, k3 : float or array_like
        sides of the triangle in comoving :math:`{\\rm Mpc}^{-1}`. Arrays must
        have the same size (or be broadcastable), one entry per triangle.
    a : float or array_like
        scale factor(s).
    p_of_k_a : str or :class:`~pyccl.pk2d.Pk2D`
        power spectrum used in the tree-level expression. Default is ``'linear'``.
    extrap_pk : bool
        whether to extrapolate ``p_of_k_a`` outside its support in scale factor.

    Returns
    -------
    B : float or ndarray
        bispectrum in :math:`{\\rm Mpc}^6`, with shape ``(N_a, N_triangles)``.
        Scalar inputs squeeze the corresponding dimension.
    """

    K1, K2, K3 = _check_triangles(k1, k2, k3)
    a_use  = np.atleast_1d(a).astype(float)
    pk2d   = cosmo.parse_pk(p_of_k_a)
    extrap = cosmo if extrap_pk else None

    out = np.zeros([a_use.size, K1.size])
    for ia, aa in enumerate(a_use):
        P = [pk2d(k, aa, cosmo = extrap) for k in (K1, K2, K3)]
        out[ia] = _Btree(K1, K2, K3, *P)

    return _squeeze_output(out, a, k1, k2, k3)


def halomod_bispectrum(cosmo, hmc, k1, k2, k3, a, prof, *, prof2 = None, prof3 = None,
                       p_of_k_a = 'linear', halo_bias_2 = None,
                       get_1h = True, get_2h = True, get_3h = True,
                       smooth_transition = None, suppress_1h = None, suppress_2h = None,
                       extrap_pk = False, low_mem = True):

    """Computes the halo model bispectrum for three (possibly different) quantities,
    each defined by a halo profile. Leg :math:`i` of the triangle, with wavenumber
    :math:`k_i`, carries profile :math:`u_i`. Writing
    :math:`I^{\\beta}_{\\alpha}` for the mass integrals
    :math:`\\int dM\\,n(M)\\,b_\\alpha(M)\\,\\prod u(k|M)`, the terms are

    .. math::
       B_{\\rm 1h} = \\int dM\\,n(M)\\,u_1(k_1|M)\\,u_2(k_2|M)\\,u_3(k_3|M)

    .. math::
       B_{\\rm 2h} = P(k_1)\\,I^{1}_{1}(k_1)\\,I^{23}_{1}(k_2, k_3) + {\\rm 2\\ perm.}

    .. math::
       B_{\\rm 3h} = I^{1}_{1}(k_1)\\,I^{2}_{1}(k_2)\\,I^{3}_{1}(k_3)\\,B_{\\rm tree}(k_1, k_2, k_3)
                    + \\left[I^{1}_{2}(k_1)\\,I^{2}_{1}(k_2)\\,I^{3}_{1}(k_3)\\,P(k_2)P(k_3) + {\\rm 2\\ perm.}\\right]

    where :math:`I_1` integrals carry the first-order bias :math:`b_1(M)` of ``hmc``,
    :math:`I_2` the (optional) second-order bias :math:`b_2(M)`, and :math:`B_{\\rm tree}`
    is the tree-level bispectrum of ``p_of_k_a`` (see :func:`bispectrum_tree`).

    All mass integrals use the low-mass counterterms of ``hmc`` (``mf0`` and ``mbf0``),
    so a :class:`FlexibleHMCalculator` works exactly as it does for the power spectrum.
    For the :math:`b_2` integral, an analogous counterterm enforces
    :math:`\\int dM\\,n\\,b_2\\,M_{\\rm tot} = 0`, which is the large-scale consistency
    relation for matter.

    Every profile's Fourier transform is computed once per scale factor, on the unique
    set of wavenumbers in ``(k1, k2, k3)``, and each profile is divided by its
    ``get_normalization``. This is 1 for BaryonForge profiles, so BaryonForge matter profiles should be
    divided by the mean matter density beforehand, as is done for the power spectrum (CCL's matter
    profiles are normalized by it already). The 1-halo term multiplies the mean profiles, so for discrete
    tracers (e.g. HOD galaxies) it does not include the corrections for the moments of the number of
    satellites, which :class:`pyccl.halos.Profile2ptHOD` applies to the power spectrum.
    CCL's FFTLog builds its radial grid from the (padded) range of requested wavenumbers, and
    is inaccurate if only a narrow range of (low) wavenumbers is requested. So the Fourier
    profiles are always evaluated with two extra anchor wavenumbers, ``1e-4`` and ``1e2``
    (in 1/Mpc), which makes the result for a given triangle independent of the other triangles
    in the call, if all wavenumbers are between the anchors. Profiles should still use wide FFTLog padding (e.g. ``padding_lo_fftlog = 1e-8``,
    ``padding_hi_fftlog = 1e8``, as in the power spectrum examples). The bispectrum is cubic in the
    profiles, so it is three times more sensitive than the power spectrum to the FFTLog accuracy of
    :math:`u(k|M)`. CCL's FFTLog overestimates the profiles by a constant fraction of roughly
    :math:`(3 + q)\\ln(10) / n` (``q = plaw_fourier``, ``n = n_per_decade``), e.g. about 0.7% in the
    bispectrum for ``n_per_decade = 1000`` and ``plaw_fourier = -2``. The error is larger for the matter profiles of
    Schneider25 at high redshift and small wavenumbers, so use at least 1000 for these.

    For the matter bispectrum, the 1-halo term and the pair integral of the 2-halo term do not vanish
    on large scales, while the true bispectrum approaches tree level. Use ``suppress_1h`` and
    ``suppress_2h`` (e.g. with :math:`k_* \\sim 0.03\\,{\\rm Mpc}^{-1}`) to remove these pieces, as is done
    with ``suppress_1h`` for the power spectrum.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    hmc : :class:`~pyccl.halos.halo_model.HMCalculator`
        a halo model calculator (e.g. :class:`FlexibleHMCalculator`).
    k1, k2, k3 : float or array_like
        sides of the triangle in comoving :math:`{\\rm Mpc}^{-1}`, one entry per triangle.
    a : float or array_like
        scale factor(s).
    prof : :class:`~pyccl.halos.profiles.profile_base.HaloProfile`
        profile for the leg with wavenumber ``k1``.
    prof2, prof3 : :class:`~pyccl.halos.profiles.profile_base.HaloProfile`
        profiles for the legs with wavenumbers ``k2`` and ``k3``. Default to ``prof``.
    p_of_k_a : str or :class:`~pyccl.pk2d.Pk2D`
        power spectrum used in the 2-halo and 3-halo terms. Default is ``'linear'``.
    halo_bias_2 : callable or None
        second-order halo bias :math:`b_2(M)`, with signature ``(cosmo, M, a)``,
        e.g. :class:`HaloBias2Lazeyras16`. If ``None`` (default), the :math:`b_2` part
        of the 3-halo term is not included.
    get_1h, get_2h, get_3h : bool
        whether to include each term.
    smooth_transition : callable or None
        modify the transition between the 1-, 2- and 3-halo terms, in the same way as pyccl's
        ``halomod_power_spectrum`` does for the power spectrum (HMCode-style smoothing). It is a
        function :math:`\\alpha(a)` of the scale factor, and the bispectrum becomes
        :math:`(B_{\\rm 1h}^\\alpha + B_{\\rm 2h}^\\alpha + B_{\\rm 3h}^\\alpha)^{1/\\alpha}`.
        For :math:`\\alpha > 1` this lowers the prediction where the terms are comparable (the
        transition regime) and leaves the regimes dominated by a single term unchanged.
        All three terms must be requested and should be positive. The appropriate
        :math:`\\alpha` for the bispectrum generally differs from the one for the power spectrum,
        and must be calibrated (e.g. on simulations). If ``None`` (default), the terms are summed.
    suppress_1h : callable or None
        an ad hoc damping of the large-scale 1-halo term, defined as in pyccl's
        ``halomod_power_spectrum`` by a function :math:`k_*(a)`. The factor
        :math:`(k/k_*)^4/[1 + (k/k_*)^4]` is evaluated at the geometric mean
        :math:`k = (k_1k_2k_3)^{1/3}` of the triangle. Default is ``None`` (no damping).
    suppress_2h : callable or None
        an ad hoc damping of the large-scale 2-halo term, defined in the same way as
        ``suppress_1h``. The pair integral :math:`I^{jl}_1(k_j, k_l)` does not vanish as
        :math:`k_j, k_l \\rightarrow 0`, so the 2-halo term has a spurious large-scale piece
        (the analog of the 1-halo term of the power spectrum). Each of the three permutations
        is multiplied by :math:`(k/k_*)^4/[1 + (k/k_*)^4]` evaluated at :math:`k = (k_jk_l)^{1/2}`,
        the scale of the pair that sits in the same halo. Permutations where the pair is on small
        scales (e.g. the squeezed limit) are unaffected. Default is ``None`` (no damping).
    extrap_pk : bool
        whether to extrapolate ``p_of_k_a`` outside its support in scale factor.
    low_mem : bool
        if ``True`` (default), the triangles are processed in batches if they have many different
        wavenumbers (more than about :math:`4 \\times 10^6 / N_M`), e.g. when bin-averaging. This limits
        the memory to about 0.5 GB. The result is identical, but the Fourier profiles are recomputed for
        each batch, so ``False`` can be faster if they are slow and memory is not a concern. A
        :class:`~BaryonForge.utils.Cache.CachedProfile` also keeps the profiles of its last ``maxsize``
        (64 by default) batches, of about 30 MB each, so use a small ``maxsize`` in this case.

    Returns
    -------
    B : float or ndarray
        bispectrum with shape ``(N_a, N_triangles)``. Scalar inputs squeeze the
        corresponding dimension. Individual terms are obtained with the ``get_1h``, ``get_2h``
        and ``get_3h`` flags, as in pyccl; wrap the profiles in
        :class:`~BaryonForge.utils.Cache.CachedProfile` so their Fourier transforms are only
        computed once across those calls. Units are the product of the three profiles'
        Fourier-space units, times :math:`{\\rm Mpc}^{-3}` from the mass function, so
        normalized matter profiles give :math:`{\\rm Mpc}^6`.
    """

    K1, K2, K3 = _check_triangles(k1, k2, k3)
    a_use = np.atleast_1d(a).astype(float)

    if low_mem:
        kwargs = dict(prof2 = prof2, prof3 = prof3, p_of_k_a = p_of_k_a, halo_bias_2 = halo_bias_2,
                      get_1h = get_1h, get_2h = get_2h, get_3h = get_3h,
                      smooth_transition = smooth_transition, suppress_1h = suppress_1h,
                      suppress_2h = suppress_2h, extrap_pk = extrap_pk)
        out    = _in_batches(lambda K : halomod_bispectrum(cosmo, hmc, *K, a_use, prof, low_mem = False, **kwargs), hmc, [K1, K2, K3])
        return _squeeze_output(out, a, k1, k2, k3)

    if smooth_transition is not None:
        if not (get_1h and get_2h and get_3h):
            raise ValueError("Transition region can only be modified "
                             "when the 1-halo, 2-halo and 3-halo terms are all queried.")
    if suppress_1h is not None:
        if not get_1h:
            raise ValueError("Can't suppress the 1-halo term when get_1h is False.")
    if suppress_2h is not None:
        if not get_2h:
            raise ValueError("Can't suppress the 2-halo term when get_2h is False.")

    if prof2 is None: prof2 = prof
    if prof3 is None: prof3 = prof
    profs = [prof, prof2, prof3]
    hmc._check_mass_def(*profs)

    pk2d   = cosmo.parse_pk(p_of_k_a)
    extrap = cosmo if extrap_pk else None

    k_unique, inv = np.unique(np.concatenate([K1, K2, K3, _K_ANCHORS]), return_inverse = True)
    inv   = np.ravel(inv)[:3 * K1.size].reshape(3, K1.size)
    terms = {t : np.zeros([a_use.size, K1.size]) for t in ['1h', '2h', '3h']}
    for ia, aa in enumerate(a_use):

        hmc._get_ingredients(cosmo, aa, get_bf = True)

        #Every profile (normalized) is evaluated once on the unique wavenumbers, and then indexed into the triangles.
        #The anchors keep the FFTLog grid wide even if only a narrow range of k is requested.
        u    = _fourier_profiles(cosmo, hmc, profs, k_unique, aa)
        legs = lambda integrate, *n : _integrate_legs(integrate, [u[i] for i in n], [inv[i] for i in n])

        if get_1h:
            B1h = legs(hmc._integrate_over_mf, 0, 1, 2)
            if suppress_1h is not None:
                ks   = suppress_1h(aa)
                keff = (K1 * K2 * K3)**(1/3)
                B1h *= (keff / ks)**4 / (1 + (keff / ks)**4)
            terms['1h'][ia] = B1h

        if not (get_2h or get_3h):
            continue

        P  = [pk2d(k, aa, cosmo = extrap) for k in (K1, K2, K3)]
        I1 = [legs(hmc._integrate_over_mbf, i) for i in range(3)]

        if get_2h:
            #Leg i is in one halo, legs (j, l) are in the other
            K = (K1, K2, K3)
            B2h = 0
            for i, j, l in [(0, 1, 2), (1, 0, 2), (2, 0, 1)]:
                term = P[i] * I1[i] * legs(hmc._integrate_over_mbf, j, l)
                if suppress_2h is not None:
                    ks    = suppress_2h(aa)
                    keff  = np.sqrt(K[j] * K[l])
                    term *= (keff / ks)**4 / (1 + (keff / ks)**4)
                B2h = B2h + term
            terms['2h'][ia] = B2h

        if get_3h:
            B3h = I1[0] * I1[1] * I1[2] * _Btree(K1, K2, K3, *P)

            if halo_bias_2 is not None:
                integrate_b2 = _integrator_b2(cosmo, hmc, halo_bias_2, aa)
                I2    = [legs(integrate_b2, i) for i in range(3)]
                B3h  += (I2[0] * I1[1] * I1[2] * P[1] * P[2] +
                         I1[0] * I2[1] * I1[2] * P[0] * P[2] +
                         I1[0] * I1[1] * I2[2] * P[0] * P[1])

            terms['3h'][ia] = B3h

    if smooth_transition is None:
        out = terms['1h'] + terms['2h'] + terms['3h']
    else:
        out = np.zeros_like(terms['1h'])
        for ia, aa in enumerate(a_use):
            alpha   = smooth_transition(aa)
            out[ia] = (terms['1h'][ia]**alpha + terms['2h'][ia]**alpha + terms['3h'][ia]**alpha)**(1 / alpha)
    return _squeeze_output(out, a, k1, k2, k3)


def halomod_large_scale_bias(cosmo, hmc, a, prof):

    """The large-scale, bias-weighted amplitude of the quantity described by a halo profile,

    .. math::
       b_u(a) = \\lim_{k \\rightarrow 0} \\int dM\\,n(M)\\,b_1(M)\\,u(k|M),

    so that the 3-halo term of :func:`halomod_bispectrum` approaches
    :math:`b_{u_1} b_{u_2} b_{u_3} B_{\\rm tree}` on large scales. It is 1 for (normalized) matter
    profiles, up to the numerical accuracy of the profiles (e.g. 3% for Schneider25 at :math:`z = 3`), and the
    bias-weighted mean pressure for a
    pressure profile. It is the large-scale limit of :func:`pyccl.halos.halomod_bias_1pt`, but evaluated
    as in :func:`halomod_bispectrum` (with the same anchor wavenumbers, see its documentation), since
    requesting a single small wavenumber from CCL's FFTLog is inaccurate. Use it for the ``b_lin``
    argument of :func:`~BaryonForge.utils.bispectrum.angular_bispectrum`, e.g.
    ``b_lin = [lambda a, p = p : halomod_large_scale_bias(cosmo, hmc, a, p) for p in (prof1, prof2, prof3)]``
    (with ``None`` instead for CMB lensing, whose kernel extends to redshifts where the halo model is not valid).

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    hmc : :class:`~pyccl.halos.halo_model.HMCalculator`
        a halo model calculator (e.g. :class:`FlexibleHMCalculator`).
    a : float or array_like
        scale factor(s).
    prof : :class:`~pyccl.halos.profiles.profile_base.HaloProfile`
        the halo profile, normalized by its ``get_normalization`` as in :func:`halomod_bispectrum`.

    Returns
    -------
    b : float or ndarray
        the amplitude for each scale factor, in the Fourier-space units of the profile
        times :math:`{\\rm Mpc}^{-3}`.
    """

    a_use = np.atleast_1d(a).astype(float)
    out   = np.zeros(a_use.size)
    for ia, aa in enumerate(a_use):
        hmc._get_ingredients(cosmo, aa, get_bf = True)
        #At k = 0.01/Mpc, since the FFTLog of steep profiles (e.g. Schneider25 matter) is inaccurate for smaller wavenumbers
        u, = _fourier_profiles(cosmo, hmc, [prof], np.sort(np.append(_K_ANCHORS, 1e-2)), aa)
        out[ia] = hmc._integrate_over_mbf(u)[1]

    return out[0] if np.ndim(a) == 0 else out


def _bihalofit_ingredients(cosmo, a):
    #Nonlinear scale, effective index, sigma8(z) and Omega_m(z) entering BiHalofit.
    #Everything here is in h-units, as in the reference implementation.
    h   = cosmo['h']
    kh  = np.geomspace(1e-5, 1e4, 8000)                         #[h/Mpc]
    pkh = ccl.linear_matter_power(cosmo, kh * h, a) * h**3      #[(Mpc/h)^3]
    lnk = np.log(kh)

    def sigma(R, j):
        x = kh * R
        if j == 1: W = np.exp(-0.5 * x**2)       #gaussian
        if j == 2: W = x * np.exp(-0.5 * x**2)   #1st derivative of gaussian
        return np.sqrt(simpson(kh**3 * pkh * W**2, x = lnk) / (2 * np.pi**2))

    #r_sigma = 1/k_sigma, defined by sigma_gauss(r_sigma) = 1 (Eq. B1 of Takahashi+2020)
    r_sigma = np.exp(brentq(lambda lnR : np.log(sigma(np.exp(lnR), 1)), np.log(1e-4), np.log(1e3), xtol = 1e-10))
    n_eff   = -3 + 2 * sigma(r_sigma, 2)**2
    sig8z   = ccl.sigmaR(cosmo, 8 / h, a)

    om  = cosmo['Omega_m']
    w   = cosmo['w0']
    omz = om / (om + (1 - om) * a**(-3 * w))

    return dict(h = h, r_sigma = r_sigma, n_eff = n_eff, logsigma8z = np.log10(sig8z), omz = omz,
                kh = kh, pkh = pkh)


def bihalofit_bispectrum(cosmo, k1, k2, k3, a):

    """Nonlinear matter bispectrum (without baryons) from the BiHalofit fitting
    formula of Takahashi et al. (2020, arXiv:1911.07886). This is a transcription of
    the authors' reference C code (``bihalofit.c``, version with the March 2020 bug fix),
    vectorized over triangles. The linear power spectrum, :math:`\\sigma_8(z)` and
    the nonlinear scale are taken from ``cosmo``. The fit is calibrated for flat
    (w)CDM cosmologies. As in the reference code, the tree-level bispectrum is
    returned for :math:`z > 10`.

    Parameters
    ----------
    cosmo : :class:`~pyccl.cosmology.Cosmology`
        a Cosmology object.
    k1, k2, k3 : float or array_like
        sides of the triangle in comoving :math:`{\\rm Mpc}^{-1}`, one entry per triangle.
    a : float or array_like
        scale factor(s).

    Returns
    -------
    B : float or ndarray
        bispectrum in :math:`{\\rm Mpc}^6`, with shape ``(N_a, N_triangles)``.
        Scalar inputs squeeze the corresponding dimension.
    """

    K1, K2, K3 = _check_triangles(k1, k2, k3)
    a_use = np.atleast_1d(a).astype(float)
    ns    = cosmo['n_s']

    out = np.zeros([a_use.size, K1.size])
    for ia, aa in enumerate(a_use):

        if aa < 1/11:
            out[ia] = bispectrum_tree(cosmo, K1, K2, K3, aa)
            continue

        I   = _bihalofit_ingredients(cosmo, aa)
        h   = I['h']
        neff, ls8, r_sigma = I['n_eff'], I['logsigma8z'], I['r_sigma']

        k = np.stack([K1, K2, K3]) / h                  #[h/Mpc]
        q = k * r_sigma
        ksort  = np.sort(k, axis = 0)[::-1]             #k[0] >= k[1] >= k[2]
        r1     = ksort[2] / ksort[0]                    #Eq. (B8)
        r2     = (ksort[1] + ksort[2] - ksort[0]) / ksort[0]

        #1-halo term parameters in Eq. (B7)
        an = 10**(-2.167 - 2.944*ls8 - 1.106*ls8**2 - 2.865*ls8**3 - 0.310*r1**(10**(0.182 + 0.57*neff)))
        bn = 10**(-3.428 - 2.681*ls8 + 1.624*ls8**2 - 0.095*ls8**3)
        cn = 10**(0.159 - 1.107*neff)
        alphan = 10**(-4.348 - 3.006*neff - 0.5745*neff**2 + 10**(-0.9 + 0.2*neff) * r2**2)
        alphan = np.minimum(alphan, 1 - (2/3)*ns)
        betan  = 10**(-1.731 - 2.845*neff - 1.4995*neff**2 - 0.2811*neff**3 + 0.007*r2)

        #1-halo term bispectrum in Eq. (B4)
        BS1h = np.prod(1 / (an * q**alphan + bn * q**betan) / (1 + 1 / (cn * q)), axis = 0)

        #3-halo term parameters in Eq. (B9)
        fn  = 10**(-10.533 - 16.838*neff - 9.3048*neff**2 - 1.8263*neff**3)
        gn  = 10**(2.787 + 2.405*neff + 0.4577*neff**2)
        hn  = 10**(-1.118 - 0.394*neff)
        mn  = 10**(-2.605 - 2.434*ls8 + 5.71*ls8**2)
        nn  = 10**(-4.468 - 3.08*ls8 + 1.035*ls8**2)
        mun = 10**(15.312 + 22.977*neff + 10.9579*neff**2 + 1.6586*neff**3)
        nun = 10**(1.347 + 1.246*neff + 0.4525*neff**2)
        pn  = 10**(0.071 - 0.433*neff)
        en  = 10**(-0.632 + 0.646*neff)
        dn  = 10**(-0.483 + 0.892*ls8 - 0.086*I['omz'])

        #Enhanced P(k) in Eq. (B6), with the linear P(k) at this redshift
        PL  = np.exp(np.interp(np.log(k), np.log(I['kh']), np.log(I['pkh'])))
        PSE = (1 + fn * q**2) / (1 + gn * q + hn * q**2) * PL + 1 / (mn * q**mun + nn * q**nun) / (1 + (pn * q)**(-3))

        #3-halo term bispectrum in Eq. (B5), with F2 = F2_tree + dn * q_3
        F2 = lambda i, j, l : _F2(k[i], k[j], k[l]) + dn * q[l]
        BS3h = 2 * (F2(0, 1, 2) * PSE[0] * PSE[1] + F2(1, 2, 0) * PSE[1] * PSE[2] + F2(2, 0, 1) * PSE[2] * PSE[0])
        BS3h = BS3h * np.prod(1 / (1 + en * q), axis = 0)

        out[ia] = (BS1h + BS3h) / h**6                  #(Mpc/h)^6 -> Mpc^6

    return _squeeze_output(out, a, k1, k2, k3)
