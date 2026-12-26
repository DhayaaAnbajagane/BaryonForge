import numpy as np
import pyccl as ccl
from operator import add, mul, sub, truediv, pow, neg, pos, abs
import warnings
from scipy import integrate
from ..utils.Tabulate import _set_parameter

__all__ = ['BaseBFGProfiles', 'hyper_params']


hyper_params = ['mass_def', 'c_M_relation', 'use_fftlog_projection',
                'padding_lo_proj', 'padding_hi_proj', 'n_per_decade_proj',
                'r_min_int', 'r_max_int', 'r_steps', 'xi_mm']

class BaseBFGProfiles(ccl.halos.profiles.HaloProfile):
    """
    Base class for defining halo density profiles for any BaryonForge model.

    This class extends the `ccl.halos.profiles.HaloProfile` class and provides
    additional functionality for handling different halo density profiles. It allows
    for custom real-space projection methods, control over parameter initialization,
    and adjustments to the Fourier transform settings to minimize artifacts.

    Units and redshift conventions
    ------------------------------
    Every profile in BaryonForge sits on a single, consistent "comoving ladder". If you
    are adding a profile, or chasing a stray factor of `(1 + z)`, this is the contract:

    1. **Radii are always comoving Mpc.** This is why profiles internally write
       `R = self.mass_def.get_radius(cosmo, M, a)/a` -- CCL returns a physical radius.

    2. **`_real` returns the quantity per comoving volume**, i.e. `X_phys * a^3`.
       For densities that is the usual comoving density. For pressure it means
       `P_phys * a^3`, not `a^4`: the temperature part of `P = n k T` stays physical and
       only the density part is comoving. For X-ray counts it means
       `epsilon_phys * a^3`. Note that quantities built as a *ratio* of two such profiles
       (e.g. `Temperature = P/(n k_B)`) come out physical automatically, because the
       `a^3` cancels.

    3. **`projected()` integrates over comoving Mpc**, so it returns
       `\\int X_phys a^3 dx_com`. A class that performs its own projection must therefore
       *not* pre-apply any factor of `a` to convert the line element -- the conversion
       belongs in step 4.

    4. **To get a physical observable, wrap the profile in `ComovingToPhysical`** with
       `factor = -3`. That applies `a^-3` to `real` and `a^-2` to `projected`; the one
       missing power of `a` is exactly the comoving-to-physical line element. This
       applies to density profiles, pressure profiles, and to the observable classes
       `ThermalSZ` and `XraySkyCounts`.

    Parameters
    ----------
    mass_def : ccl.halos.massdef.MassDef, optional
        The halo mass definition. Default is `MassDef200c`.
    c_M_relation : ccl concentration class or instance, optional
        The concentration-mass relation, used when `cdelta` is not provided. Either a class
        (eg. `ccl.halos.ConcentrationDiemer15`), which is initialized with `mass_def`, or an
        initialized instance. Default is None (each profile then uses its own fiducial relation).
    use_fftlog_projection : bool, optional
        If True, the default FFTLog projection method is used for the `projected` method. 
        If False, a custom real-space projection is employed. Default is False.
    padding_lo_proj : float, optional
        The lower padding factor for the projection integral in real-space. Default is 0.1.
    padding_hi_proj : float, optional
        The upper padding factor for the projection integral in real-space. Default is 10.
    n_per_decade_proj : int, optional
        Number of integration points per decade in the real-space projection integral. Default is 10.
    r_min_int : float, optional
        Lower radius for profile normalizations and internal integrations, in comoving Mpc.
        Default is ``1e-6``.
    r_max_int : float, optional
        Upper radius for profile normalizations and internal integrations, in comoving Mpc.
        Default is ``1e3``.
    r_steps : int, optional
        Number of logarithmically spaced samples used for internal integrations. Default is 500.
    cutoff : float, optional
        Soft real-space cutoff scale, in comoving Mpc. Default is ``1e3``. This also supplies
        the default projection cutoff unless ``proj_cutoff`` is explicitly set.
    proj_cutoff : float, optional
        Upper integration radius for real-space projection, in comoving Mpc. Default is the
        value of ``cutoff``; it is a separate setting and can be overridden independently.
    xi_mm : callable, optional
        A function that returns the matter-matter correlation function at different radii.
        Default is None, in which case we use the CCL inbuilt model.
    **kwargs
        Additional keyword arguments for setting specific parameters of the profile.
    
    Attributes
    ----------
    model_params : dict
        A dictionary containing all model parameters and their values.
    precision_fftlog : dict
        Dictionary with precision settings for the FFTLog convolution. Can be modified 
        directly or using the update_precision_fftlog() method.

    Methods
    -------
    real(cosmo, r, M, a)
        Computes the real-space density profile.
    projected(cosmo, r, M, a)
        Computes the projected density profile.

    """

    #Define the params used in this model
    model_param_names = []
    hyper_param_names = []

    def __init__(self, mass_def = ccl.halos.massdef.MassDef200c, 
                 c_M_relation = None, use_fftlog_projection = False, 
                 padding_lo_proj = 0.1, padding_hi_proj = 10, n_per_decade_proj = 10, 
                 r_min_int = 1e-6, r_max_int = 1e3, r_steps = 500,
                 xi_mm = None, 
                 **kwargs):
        
        #Go through all input params, and assign Nones to ones that don't exist.
        #If mass/redshift/conc-dependence, then set to 1 if don't exist
        for m in self.model_param_names:
            if m in kwargs.keys():
                setattr(self, m, kwargs[m])
            elif ('mu_' in m) or ('nu_' in m) or ('zeta_' in m): #Set mass/red/conc dependence
                setattr(self, m, 0)
            elif ('M_' in m): #Set mass normalization
                setattr(self, m, 1e14)
            else:
                setattr(self, m, None)

        #Let user specify their own c_M_relation as desired. This can be a CCL concentration
        #class (initialized here with this profile's mass_def), or an already-initialized instance.
        if c_M_relation is None:
            self.c_M_relation = None
        elif isinstance(c_M_relation, ccl.halos.halo_model_base.Concentration):
            self.c_M_relation = c_M_relation
            mdef = ccl.halos.MassDef.from_specs(mass_def)[0] if isinstance(mass_def, str) else mass_def
            if c_M_relation.mass_def.name != mdef.name:
                warnings.warn(f"The c_M_relation instance is defined for {c_M_relation.mass_def.name} masses, "
                              f"but this profile uses mass_def = {mdef.name}.")
        else:
            self.c_M_relation = c_M_relation(mass_def = mass_def)

        #Also save the original input to propogate into profile ops.
        self._c_M_relation    = c_M_relation
                    
        #Some params for handling the realspace projection
        self.padding_lo_proj   = padding_lo_proj
        self.padding_hi_proj   = padding_hi_proj
        self.n_per_decade_proj = n_per_decade_proj 

        #Some params that control numerical integration
        self.r_min_int = r_min_int
        self.r_max_int = r_max_int
        self.r_steps   = r_steps
        
        #Import all other parameters from the base CCL Profile class
        ccl.halos.profiles.HaloProfile.__init__(self,mass_def = mass_def)

        #Function that returns correlation func at different radii
        self.xi_mm = xi_mm

        #Sets the cutoff scale of all profiles, in comoving Mpc. Prevents divergence in FFTLog
        #Also set cutoff of projection integral. Should be the box side length
        self.cutoff      = kwargs['cutoff'] if 'cutoff' in kwargs.keys() else 1e3 #1Gpc is a safe default choice
        self.proj_cutoff = kwargs['proj_cutoff'] if 'proj_cutoff' in kwargs.keys() else self.cutoff
        
        
        #This allows user to force usage of the default FFTlog projection, if needed.
        #Otherwise, we use the realspace integration, since that allows for specification
        #of a hard boundary on radius
        if not use_fftlog_projection:
            self._projected = self._projected_realspace
        else:
            text = ("You must set the same cutoff for 3D profile and projection profile if you want to use fftlog projection. "
                    f"You have cutoff = {self.cutoff} and proj_cutoff = {self.proj_cutoff}")
            assert self.cutoff == self.proj_cutoff, text

        #Save to propogate into profile-operated classes (+, -, %, *, etc.)
        self._use_fftlog_projection = use_fftlog_projection

        #Constant that helps with the fourier transform convolution integral.
        #This value minimized the ringing due to the transforms.
        #NOTE: These are defaults for *this* profile only. We deliberately do not recurse into
        #any sub-profiles held as attributes, since they already set their own (possibly custom,
        #eg. Stars) precision during their own initialization.
        Haloprofile = ccl.halos.profiles.HaloProfile
        Haloprofile.update_precision_fftlog(self, plaw_fourier = -2)

        #Need this to prevent projected profile from artificially cutting off
        Haloprofile.update_precision_fftlog(self, padding_lo_fftlog = 1e-2, padding_hi_fftlog = 1e2,
                                            padding_lo_extra  = 1e-4, padding_hi_extra  = 1e4)
        
    
    @property
    def model_params(self):
        """
        Returns a dictionary containing all model parameters and their current values.

        Returns
        -------
        params : dict
            Dictionary of model parameters.
        """
        
        params = {k:v for k,v in vars(self).items() if k in self.model_param_names}
                  
        return params
    

    def update_precision_fftlog(self, _seen = None, **pars):
        """
        Updates the FFT parameters for the fourier method, and does so
        recursively for any and all BaryonForge (BFG) profiles that are
        held as attributes within a given class.
        """

        #Track visited objects, since some profiles hold references to
        #themselves (eg. prof4params = self) and would otherwise recurse forever
        _seen = set() if _seen is None else _seen
        if id(self) in _seen: return
        _seen.add(id(self))

        Haloprofile = ccl.halos.profiles.HaloProfile
        #Set precision for yourself
        Haloprofile.update_precision_fftlog(self, **pars)

        #Now check if you have any attributes that also need
        #to have their precision updated
        obj_keys = dir(self)

        for k in obj_keys:
            child = getattr(self, k)
            #BFG profiles use their own method, so any override (eg. CachedProfile clearing its cache)
            #is applied. CCL profiles do not recurse or accept _seen, so they use the BFG version.
            if isinstance(child, BaseBFGProfiles):
                child.update_precision_fftlog(_seen = _seen, **pars)
            elif isinstance(child, (ccl.halos.profiles.HaloProfile,)):
                BaseBFGProfiles.update_precision_fftlog(child, _seen = _seen, **pars)
                      

    @property
    def hyper_params(self):
        """
        Returns a dictionary containing all hyper parameters oof the calculation and their current values.

        Returns
        -------
        params : dict
            Dictionary of hyper parameters.
        """
        
        params = {k:v for k,v in vars(self).items() if k in self.hyper_param_names}
        params['c_M_relation']          = self._c_M_relation #Swap this one specifically
        params['use_fftlog_projection'] = self._use_fftlog_projection #This one isn't saved normally so do it here

        return params
    
        
    def _projected_realspace(self, cosmo, r, M, a):
        """
        Computes the projected profile using a custom real-space integration method.
        Advantageous as it can avoid any hankel transform artifacts.

        This replaces the original method, which is kept as `_projected_realspace_legacy`.
        Extra grid nodes are placed around the 3D cutoff and just inside/outside the halo radius R
        of every mass, where profiles are often sharply truncated (eg. Mead20, Arico20).
        Against a direct (untabulated) line-of-sight integral, with the default `n_per_decade_proj`,
        the median/max errors within R are 0.4-0.8% / <1.1% for S19, Mead20 and Arico20 profiles
        (legacy: 1-3% / 3-5% for smooth S19 profiles, and up to 60-70% near R for the truncated
        Mead20/Arico20 ones). The line-of-sight integrals are vectorized over radii, so the run time
        is set by `_real`, and is the same as or shorter than for the legacy method (eg. S19
        DarkMatterBaryon at 100 radii x 30 masses: 1.0 s for both; at the 500 radii used by
        `Baryonification2D`: 1.0 s vs 1.2 s; S19 Gas at 2000 radii: 0.013 s vs 0.045 s).

        Parameters
        ----------
        cosmo : object
            CCL cosmology object.
        r : array_like
            Comoving radii at which to evaluate the profile.
        M : array_like
            Halo mass or array of halo masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.

        Returns
        -------
        proj_prof : ndarray
            Projected profile evaluated at the specified radii and masses.
        """

        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        #Integral limits. Use the smallest *positive* radius, so r = 0 (eg. a halo exactly
        #at a pixel center) can still be evaluated.
        r_pos   = r_use[r_use > 0]
        int_min = self.padding_lo_proj   * (np.min(r_pos) if r_pos.size > 0 else 1e-6)
        int_max = self.padding_hi_proj   * np.max(np.append(r_pos, int_min))

        #Use proj_cutoff and if it is not passed then default to the regular cutoff
        if self.proj_cutoff is not None:
            r_max = self.proj_cutoff
        elif self.cutoff is not None:
            r_max = self.cutoff
        else:
            r_max = 1e4
            warnings.warn("WARNING: projected() profile requested without specifying proj_cutoff or cutoff. "
                          "Defaulting the integral upper limit to 10,000 (comoving) Mpc.")

        #The 3D profile must be sampled out to sqrt(r_max^2 + max(r)^2), so use the largest limit.
        #The number of points is set *after* the limits are final, so that n_per_decade_proj is
        #honoured irrespective of which radii were requested.
        int_max  = np.max([int_max, np.sqrt(r_max**2 + np.max(r_use)**2)])
        int_N    = max(int(np.ceil(self.n_per_decade_proj * np.log10(int_max/int_min))) + 1, 2)
        proj_N   = max(int(np.ceil(self.n_per_decade_proj * np.log10(r_max/int_min))) + 1, 2)

        #Extra nodes around the 3D cutoff. Profiles drop sharply there (eg. the two-halo term
        #has a ~0.5 Mpc wide exponential cutoff), and for terms that include the mean density
        #this edge sets the amplitude of the whole line-of-sight integral. Without these nodes
        #the result depends on where the log-spaced grid happens to fall relative to the edge.
        if self.cutoff is not None:
            edge_nodes = self.cutoff + np.array([-16, -8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8])
            edge_nodes = edge_nodes[(edge_nodes > int_min) & (edge_nodes < int_max)]
        else:
            edge_nodes = np.array([])

        #Extra nodes just inside/outside the halo radius R of each mass. Many profiles are truncated
        #sharply at R (eg. Mead20, Arico20, Truncation), which the log-spaced grid would otherwise
        #smear over the (~25% wide) interval containing R.
        R_nodes = np.stack([R * (1 - 1e-6), R * (1 + 1e-6)], axis = -1) #Shape (M, 2)
        R_nodes = np.where((R_nodes > int_min) & (R_nodes < int_max), R_nodes, np.nan)

        r_integral  = np.geomspace(int_min, int_max, int_N)
        r_integral  = np.unique(np.concatenate([r_integral, edge_nodes, R_nodes[np.isfinite(R_nodes)]]))
        r_proj      = np.geomspace(int_min, r_max, proj_N)
        r_proj      = np.concatenate([[0], r_proj]) #Line-of-sight integral starts at l = 0
        prof = np.asarray(self._real(cosmo, r_integral, M, a))

        # ``r_integral`` is always one-dimensional, irrespective of whether
        # the requested projected radius was scalar.  The only dimension
        # squeezed by ``_real`` here is therefore the mass dimension.
        if np.ndim(M) == 0:
            prof = prof[None, :]

        proj_prof = np.zeros([M_use.size, r_use.size])

        #Line-of-sight grid of every projected radius: the common r_proj, plus the l values where the
        #line of sight crosses the edge nodes (and, per mass below, R). Missing crossings are filled
        #with l = 0, which is already in r_proj; the duplicate adds a zero-width interval, so it
        #contributes nothing to the integral. This keeps a rectangular (radius, l) array, so each mass
        #is integrated with a few vectorized calls rather than a loop over radii.
        l_edge = np.sqrt(np.clip(edge_nodes[None, :]**2 - r_use[:, None]**2, 0, None)) #Shape (r, edge nodes)
        l_edge = np.where((l_edge > 0) & (l_edge < r_max), l_edge, 0)

        #Radii are processed in blocks, so the (radius, l) arrays stay below ~16 MB each
        block = max(1, 2_000_000 // (r_proj.size + l_edge.shape[1] + R_nodes.shape[1]))

        #Interpolate in log-log space wherever the profile is positive (exact for power-laws,
        #so the result does not depend on where the grid points happen to fall). In intervals
        #touching zero/negative values (eg. sharp truncations), fall back to linear interpolation.
        ln_r_integral = np.log(r_integral)
        for i in range(M_use.size):
            positive = prof[i] > 0
            ln_prof  = np.log(np.where(positive, prof[i], 1))

            #The line-of-sight values where each projected radius crosses R of this mass (0 if it never does)
            with np.errstate(invalid = 'ignore'):
                l_R = np.sqrt(R_nodes[i][None, :]**2 - r_use[:, None]**2)
                l_R = np.where((l_R > 0) & (l_R < r_max), l_R, 0)

            for j in range(0, r_use.size, block):

                rows      = slice(j, j + block)
                l_los     = np.broadcast_to(r_proj, (r_use[rows].size, r_proj.size))
                l_los     = np.sort(np.concatenate([l_los, l_edge[rows], l_R[rows]], axis = 1), axis = 1)
                r_los     = np.sqrt(l_los**2 + r_use[rows, None]**2)
                integrand = np.interp(r_los, r_integral, prof[i])

                if np.any(positive):
                    upper  = np.clip(np.searchsorted(r_integral, r_los), 1, r_integral.size - 1)
                    loglog = positive[upper] & positive[upper - 1] & (r_los > 0)
                    integrand[loglog] = np.exp(np.interp(np.log(r_los[loglog]), ln_r_integral, ln_prof))

                proj_prof[i, rows] = 2*integrate.trapezoid(integrand, l_los, axis = 1)

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0:
            proj_prof = np.squeeze(proj_prof, axis=-1)
        if np.ndim(M) == 0:
            proj_prof = np.squeeze(proj_prof, axis=0)

        if np.any(proj_prof <= 0):
            warnings.warn("WARNING: Profile is zero/negative in some places."
                          "Likely a convolution artifact for objects smaller than the pixel scale")

        return proj_prof


    def _projected_realspace_legacy(self, cosmo, r, M, a):
        """
        The original real-space projection, kept unchanged for comparisons
        and tests. It is not used anywhere in the pipeline; use `_projected_realspace` instead.

        Known limitations, fixed in `_projected_realspace`: the number of points is set before
        the limits are extended to `proj_cutoff`, so the sampling (and accuracy) depends on the
        requested radii; the line-of-sight integral starts at `padding_lo_proj * min(r)` rather
        than 0; r = 0 is not supported; and the profile is interpolated linearly.

        Parameters
        ----------
        cosmo : object
            CCL cosmology object.
        r : array_like
            Comoving radii at which to evaluate the profile.
        M : array_like
            Halo mass or array of halo masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.

        Returns
        -------
        proj_prof : ndarray
            Projected profile evaluated at the specified radii and masses.
        """

        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)

        z = 1/a - 1

        R = self.mass_def.get_radius(cosmo, M_use, a)/a #in comoving Mpc

        #Integral limits
        int_min = self.padding_lo_proj   * np.min(r_use)
        int_max = self.padding_hi_proj   * np.max(r_use)
        int_N   = self.n_per_decade_proj * np.int32(np.log10(int_max/int_min))

        #If proj_cutoff was passed, then use the largest of the two
        if self.proj_cutoff is not None:
            int_max = np.max([self.proj_cutoff, int_max])
        r_integral  = np.geomspace(int_min, int_max, int_N)


        #Use proj_cutoff and if it is not passed then default to the regular cutoff
        if self.proj_cutoff is not None:
            r_max = self.proj_cutoff
        elif self.cutoff is not None:
            r_max = self.cutoff
        else:
            r_max = 1e4
            warnings.warn("WARNING: projected() profile requested without specifying proj_cutoff or cutoff. "
                          "Defaulting the integral upper limit to 10,000 (comoving) Mpc.")

        r_proj = np.geomspace(int_min, r_max, int_N)
        prof = np.asarray(self._real(cosmo, r_integral, M, a))

        # ``r_integral`` is always one-dimensional, irrespective of whether
        # the requested projected radius was scalar.  The only dimension
        # squeezed by ``_real`` here is therefore the mass dimension.
        if np.ndim(M) == 0:
            prof = prof[None, :]

        proj_prof = np.zeros([M_use.size, r_use.size])

        #This nested loop saves on memory, and vectorizing the calculation doesn't really
        #speed things up, so better to keep the loop this way.
        for i in range(M_use.size):
            for j in range(r_use.size):

                proj_prof[i, j] = 2*integrate.trapezoid(np.interp(np.sqrt(r_proj**2 + r_use[j]**2), r_integral, prof[i]), r_proj)

        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0:
            proj_prof = np.squeeze(proj_prof, axis=-1)
        if np.ndim(M) == 0:
            proj_prof = np.squeeze(proj_prof, axis=0)

        if np.any(proj_prof <= 0):
            warnings.warn("WARNING: Profile is zero/negative in some places."
                          "Likely a convolution artifact for objects smaller than the pixel scale")

        return proj_prof


    def __str_par__(self):
        '''
        String with all input params and their values
        '''
        
        string = f"("
        for m in self.model_param_names:
            string += f"{m} = {self.__dict__[m]}, "
        string = string[:-2] + ')'
        return string
        
    
    def __str_prf__(self):
        '''
        String with the class/profile name
        '''
        
        string = f"{self.__class__.__name__}"
        return string
        
    
    def __str__(self):
        
        string = self.__str_prf__() + self.__str_par__()
        return string 
    
    
    def __repr__(self):
        
        return self.__str__()
    
    
    def _soft_cutoff(self, r):
        """
        The soft cutoff factor, `1/(1 + exp(2 (r - cutoff)))`, applied to profiles at large radii
        (in comoving Mpc) to prevent divergences. Returned with the same shape as `r`.
        """

        arg = r - self.cutoff
        arg = np.where(arg > 30, np.inf, arg) #This is to prevent an overflow in the exponential
        return 1/( 1 + np.exp(2*arg) )


    def _get_c_M_relation(self, default = ccl.halos.concentration.ConcentrationDiemer15):
        """
        The concentration-mass relation of the profile: `c_M_relation` if one was given, otherwise a
        constant `cdelta` if one was given, otherwise the `default` relation (a CCL concentration class).
        All use this profile's mass definition.
        """

        if self.c_M_relation is not None: return self.c_M_relation
        if self.cdelta is not None:       return ccl.halos.concentration.ConcentrationConstant(self.cdelta, mass_def = self.mass_def)

        return default(mass_def = self.mass_def)


    #Add routines for consistently changing input params across all profiles
    def set_parameter(self, key, value): 
        """
        Sets a parameter value for the profile. It can do it recursively in
        case the profile contains other profiles as its attributes.

        Parameters
        ----------
        key : str
            Name of the parameter to set.
        value : any
            New value for the parameter.
        """
        _set_parameter(self, key, value)
    
    
    #Add routines for doing simple arithmetic operations with the classes
    from ..utils.misc import generate_operator_method
    
    __add__      = generate_operator_method(add)
    __mul__      = generate_operator_method(mul)
    __sub__      = generate_operator_method(sub)
    __truediv__  = generate_operator_method(truediv)
    __pow__      = generate_operator_method(pow)
    
    __radd__     = generate_operator_method(add, reflect = True)
    __rmul__     = generate_operator_method(mul, reflect = True)
    __rsub__     = generate_operator_method(sub, reflect = True)
    __rtruediv__ = generate_operator_method(truediv, reflect = True)
    
    __abs__      = generate_operator_method(abs)
    __pos__      = generate_operator_method(pos)
    __neg__      = generate_operator_method(neg)
