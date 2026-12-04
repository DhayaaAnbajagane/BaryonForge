
import numpy as np
from tqdm import tqdm
from scipy import interpolate, integrate
import warnings
from itertools import product
from concurrent.futures import ThreadPoolExecutor

from ..utils.Tabulate import (_set_parameter, _record_parameters, _restore_parameters, _interpolate, _interpolate_curves, _map_table_slices,
                              _interpolate_pairs_3d, _pairs_3d_table, _linear_pairs_3d, _nonzero_range)
from ..utils.misc     import destory_Pk, _default_mass_def, _halo_radius

__all__ = ['BaryonificationClass', 'Baryonification3D', 'Baryonification2D']


def _outside_range(values, lower, upper):
    """Whether `values` extend beyond [lower, upper]. Comparing against exp(log(bound)) can move an exact endpoint by one or
    two ulps and emit a false out-of-range warning, hence the tolerance."""

    tol = 16 * np.finfo(float).eps * max(1.0, abs(lower), abs(upper))
    return (np.min(values) < lower - tol) or (np.max(values) > upper + tol)


class BaryonificationClass(object):
    """
    Base class for implementing displacement function models.

    It takes in various input profiles and cosmological parameters to calculate the 
    displacement of particles/cells that is needed to convertfrom one matter distribution to another. 
    The class provides methods to set up interpolation tables for quick calculations of mass displacements.

    Parameters
    ----------
    DMO : object
        An instance of a dark matter-only profile, see `DarkMatterOnly`.
    DMB : object
        An instance of a dark matter-baryon profile, see `DarkMatterBaryon`.
    cosmo : object
        A CCL cosmology instance containing the cosmological parameters used for calculations.
    epsilon_max : float, optional
        The maximum displacement factor for the mass profile, in units of halo radius. Default is 20.
    mass_def : object, optional
        Mass definition object from CCL. Default is None, in which case the mass definition of `DMO` is used.
    r_min_int : float, optional
        Lower radius for the cumulative-mass integration, in comoving Mpc. Default is 1e-6.
    r_max_int : float, optional
        Upper radius for the cumulative-mass integration, in comoving Mpc. Default is 1000.
    N_int : int, optional
        Number of logarithmically spaced integration samples. Default is 500.

    Notes
    -----
    The `BaryonificationClass` generates a displacement function that specifies 
    how baryonic processes alter the distribution of matter.

    **Key Methods and Workflow:**

    1. **`displacement()`**: Main method, which provides the computed displacements at a given radius
       from a given halo, at a given scale factor. It checks if the interpolation table is set up and 
       reads out the displacement using `_readout()`. It verifies that all required parameters are 
       provided and calculates the displacement function based on the inputs.

    2. **`setup_interpolator()`**: This method constructs interpolation tables for the displacement 
       function over a range of redshifts, masses, and radii. It allows for efficient computation 
       of mass displacements by precomputing and storing results. The method iterates over possible 
       values of input parameters, checks for validity, and constructs interpolators using the 
       `PchipInterpolator`.

       .. math::

           d(r, M, a) = f(\\log(1 + z), \\log(M), \\log(r), \\text{other parameters})

       This function ensures that the computed profiles adhere to constraints such as monotonically 
       increasing mass profiles and differences between DMO and DMB profiles asymptotically converging
       to zero on large-enough scales.

    3. **`get_masses()`**: This is an abstract method that must be implemented in subclasses. It is 
       responsible for calculating the mass profiles given a model, radii, mass, scale factor, and 
       mass definition. This method is expected to be overridden to provide specific mass calculations 
       based on the profile models.

    
    4. **`_readout()`**: This helper method reads out the displacement from the precomputed 
       interpolation table. It ensures that displacements are set to zero for radii beyond 
       `epsilon_max` times the halo radius to avoid unphysical values.


    **Normalization and Cutoff Handling:**

    - The `cutoff` value for the DMO and DMB profiles (see `SchneiderProfiles`) is set to 1 Gpc by default, which assumes that the 
      profiles are negligible beyond this scale. This helps to prevent numerical divergences during 
      FFT calculations while ensuring asymptotic behavior at large scales.
    - Only the real-space cutoff is modified here to prevent divergence; the projected cutoff remains as specified by the user. 

    **Warnings:**

    - The class issues warnings if the mass profiles are nearly constant over most of the radius range, 
      which suggests potential numerical issues or negative densities. Users are advised to adjust FFT 
      precision parameters such as `padding_lo_fftlog`, `padding_hi_fftlog`, or `n_per_decade` 
      if such warnings occur.
    """


    def __init__(self, DMO, DMB, cosmo, epsilon_max = 20, mass_def = None,
                 r_min_int = 1e-6, r_max_int = 1000, N_int = 500):
        
        self.DMO = DMO
        self.DMB = DMB
        
        #Set cutoff to 1 Gpc for calculation, assuming profiles are negligible beyond that
        #Smaller cutoffs result in asymptotic value problems at large scales
        #Larger cutoffs lead to numerical divergence during FFTLogs
        #The user supplied cutoffs will be places when implementing cutoffs in data
        #NOTE: We have not altered the PROJECTED cutoff, only the real cutoff.
        #Projected cutoff must be specified to user input at all times.
        self.DMO.set_parameter('cutoff', 1000)
        self.DMB.set_parameter('cutoff', 1000)
        
        self.cosmo       = cosmo #CCL cosmology instance
        self.epsilon_max = epsilon_max
        self.mass_def    = _default_mass_def(DMO) if mass_def is None else mass_def


        self.r_min_int   = r_min_int
        self.r_max_int   = r_max_int
        self.N_int       = N_int


    def get_masses(self, model, r, M, a):
        """
        Abstract method for calculating mass profiles.

        This method is intended to be overridden by subclasses to provide specific mass profile 
        calculations. It should return the mass profile for a given model, radii, mass, scale factor, 
        and mass definition.

        Parameters
        ----------
        model : object
            The model instance used to calculate the mass profile (e.g., DMO or DMB).
        r : array_like
            Radii at which to evaluate the mass profile, in comoving Mpc.
        M : array_like
            Halo mass or array of halo masses, in solar masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.

        Raises
        ------
        NotImplementedError
            This method must be implemented in subclasses of `BaryonificationClass`.
        """

        raise NotImplementedError("Implement a get_masses() method first")


    def _enclosed_mass(self, density, r, M, a, prefactor, power):
        """
        Enclosed mass, `prefactor * int density(r') r'^power dln r'`, evaluated at radii `r`.
        Used by `get_masses` with `density = model.real, 4pi, 3` (3D) or
        `density = model.projected, 2pi, 2` (2D). The output has shape (len(M), len(r)),
        or (len(r),) if M is a scalar.
        """

        #Make sure the min/max does not mess up the integral
        #Adding some 20% buffer just in case
        r_min = np.min([np.min(r), self.r_min_int])
        r_max = np.max([np.max(r), self.r_max_int])
        r_int = np.geomspace(r_min/1.2, r_max*1.2, self.N_int)

        dlnr  = np.log(r_int[1]/r_int[0])
        rho   = density(self.cosmo, r_int, M, a)
        rho   = np.where(rho < 0, 0, rho) #Enforce non-zero densities

        if np.ndim(M) == 0: rho = rho[None, :]

        intgd = prefactor*r_int**power * rho * dlnr
        M_enc = integrate.cumulative_simpson(intgd, axis = -1, initial = 0) + intgd[:, [0]]
        lnr   = np.log(r)

        M_f   = np.zeros([M_enc.shape[0], r.size])

        #Remove datapoints in profile where rho == 0 and then just interpolate
        #across them. This helps deal with ringing profiles due to
        #fourier space issues, where profile could go negative sometimes
        for M_i in range(M_enc.shape[0]):
            Mask     = (rho[M_i] > 0) & (np.isfinite(M_enc[M_i])) #Keep only finite points, and ones with increasing density
            M_f[M_i] = np.exp( interpolate.PchipInterpolator(np.log(r_int)[Mask], np.log(M_enc[M_i])[Mask], extrapolate = False)(lnr) )

        if np.ndim(M) == 0: M_f = np.squeeze(M_f, axis = 0)

        return M_f


    def _table_slice(self, a, keys, values, r, M_range, rdelta_range = None):
        """
        One slice of the displacement table: the displacements of all masses `M_range` at radii `r` and scale
        factor `a`, with the DMO/DMB parameters `keys` set to `values`. If `rdelta_range` is given, the
        displacements are resampled at r/Rdelta = `rdelta_range` (see `Rdelta_sampling`).
        """

        #Modify the model input params so that they are run with the right parameters
        for k, v in zip(keys, values):
            _set_parameter(self.DMO, k, v)
            _set_parameter(self.DMB, k, v)

        M_DMO = self.get_masses(self.DMO, r, M_range, a)
        M_DMB = self.get_masses(self.DMB, r, M_range, a)
        out   = np.zeros([M_range.size, r.size])

        for i in range(M_range.size):
            ln_DMB    = np.log(M_DMB[i])
            ln_DMO    = np.log(M_DMO[i])


            #Require mass to always increase w/ radius, using iterative conditions
            #And remove pts of DMO = DMB, improves large-scale convergence (while making
            #sure it does not fail just because DMO is NaN values, which happens in some profs)
            #And also require at least 1e-6 difference in DMB else the interpolator breaks :/
            #We will handle DMO mask later separately

            min_diff  = -np.inf
            diff_mask = np.ones_like(ln_DMB).astype(bool)
            iterate   = 0
            while (min_diff < 1e-5) & (diff_mask.sum() > 5):

                new_mask  = ( (np.diff(ln_DMB[diff_mask], prepend = 0) > 1e-5) &
                              ((np.abs(ln_DMB - ln_DMO)[diff_mask] > 1e-6) | np.isnan(ln_DMO)[diff_mask]) &
                              np.isfinite(ln_DMB)[diff_mask]
                            )

                diff_mask[diff_mask] = new_mask
                diff_mask[0] = True

                iterate += 1

                if iterate > 30:
                    diff_mask  = np.zeros_like(diff_mask).astype(bool) #Set everything to False and skip the building step next
                    warn_text  = (f"Mass profile of log10(M) = {np.log10(M_range[i])} is nearly constant over radius. "
                                  "Suggests density is negative or zero for most of the range. If using convolutions,"
                                  "consider changing the fft precision params in the CCL profile:"
                                  "padding_lo_fftlog, padding_hi_fftlog, or n_per_decade. Otherwise, consider changing"
                                  "the grid spacing to be finer using the N_int parameter")
                    warnings.warn(warn_text, UserWarning)
                    break

                if diff_mask.sum() < 5:
                    warn_text  = (f"Mass profile of log10(M) = {np.log10(M_range[i])} is nearly constant over radius. "
                                  "Or it is broken. Less than 5 datapoints are usable.")
                    warnings.warn(warn_text, UserWarning)
                    break

                min_diff  = np.min(np.diff(ln_DMB[diff_mask], prepend = 0)[1:])

            #If we have enough usable mass values, then proceed as usual
            #This generally breaks for very small halos, where projection
            #can be catastrophicall broken (eg. only negative densities)
            if diff_mask.sum() > 5:

                #Same mask as DMB but for DMO. No need for iterations, since
                #the x-axis in interpolator is still radius, so the requirements are more lax.
                fini_mask  = ( (np.diff(ln_DMO, prepend = 0) > 1e-5) &
                               ((np.abs(ln_DMB - ln_DMO) > 1e-6) | np.isnan(ln_DMB))&
                               np.isfinite(ln_DMO)
                            )
                interp_DMB = interpolate.PchipInterpolator(ln_DMB[diff_mask], np.log(r)[diff_mask], extrapolate = False)
                interp_DMO = interpolate.PchipInterpolator(np.log(r)[fini_mask], ln_DMO[fini_mask], extrapolate = False)

                offset = np.exp(interp_DMB(interp_DMO(np.log(r)))) - r
                offset = np.where(np.isfinite(offset), offset, 0)

                if rdelta_range is not None:
                    Rdelta  = self.mass_def.get_radius(self.cosmo, M_range[i], a) / a
                    offset = np.interp(rdelta_range, r/Rdelta, offset)

            #If broken, then these halos contribute nothing to the displacement function.
            #Just provide a warning saying this is happening
            else:
                offset = np.zeros_like(r)
                warn_text = (f"Displacement function for halo with log10(M) = {np.log10(M_range[i])} failed to compute."
                             "Defaulting to d = 0. If using convolutions, consider changing the fft precision "
                             "params in the CCL profile: padding_lo_fftlog, padding_hi_fftlog, or n_per_decade")
                warnings.warn(warn_text, UserWarning)

            out[i] = offset

        return out


    def setup_interpolator(self,
                           z_min = 1e-2, z_max = 5, N_samples_z = 30, z_linear_sampling = False,
                           M_min = 1e12, M_max = 1e16, N_samples_Mass = 30,
                           R_min = 1e-3, R_max = 1e2, N_samples_R = 100,
                           Rdelta_min = 1e-3, Rdelta_max = 10, Rdelta_sampling = False,
                           other_params = {}, verbose = True, n_jobs = 1):
        
        """
        Sets up interpolation tables for the displacement function.

        This method constructs interpolation tables over a range of redshifts, halo masses, 
        and radii. It precomputes the displacement function values to facilitate efficient 
        calculations of mass displacements due to baryonic processes. User can compute it
        as a function of other inputs to `SchneiderProfiles` using the `other_params`
        function argument.

        Parameters
        ----------
        z_min : float, optional
            Minimum redshift for the interpolation. Default is 1e-2.
        z_max : float, optional
            Maximum redshift for the interpolation. Default is 5.
        N_samples_z : int, optional
            Number of redshift samples during tabulation. Default is 30.
        z_linear_sampling : bool, optional
            If True, use linear sampling for redshift; otherwise, use logarithmic sampling. Default is False.
            Useful if z_min = 0, as log spacing fails in that case.
        M_min : float, optional
            Minimum halo mass for the interpolation, in solar masses. Default is 1e12.
        M_max : float, optional
            Maximum halo mass for the interpolation, in solar masses. Default is 1e16.
        N_samples_Mass : int, optional
            Number of mass samples. Default is 30.
        R_min : float, optional
            Minimum radius for the interpolation, in comoving Mpc. Default is 1e-3.
        R_max : float, optional
            Maximum radius for the interpolation, in comoving Mpc. Default is 1e2.
        N_samples_R : int, optional
            Number of radius samples. Default is 100.
        Rdelta_min : float, optional
            Minimum radius (in units of halo radius) for the interpolation. Default is r/Rdelta = 1e-3.
        Rdelta_max : float, optional
            Maximum radius (in units of halo radius) for the interpolation. Default is r/Rdelta = 10.
        Rdelta_sampling : bool, optional
            If True, build (and sample) from a table where radius is r/Rdelta instead of r. This is important
            for any models that have sharp features (eg. Arico20) as a function of Rdelta. The model is built
            the same, but the interpolation table is organized differently as as to improve accuracy for such models.
        other_params : dict, optional
            Additional parameters for model customization. To be provided in the format `{key : [list-like of vals]}`.
            The default is an empty dictionary. The DMO/DMB parameters are set to these values while tabulating,
            and restored to their original values afterwards.
        verbose : bool, optional
            If True, display progress information using `tqdm`. Default is True.
        n_jobs : int, optional
            Number of worker processes (joblib/loky) computing the (redshift, parameter) slices of the table.
            Default is 1 (serial); -1 uses all available cores. The table does not depend on `n_jobs`.


        Notes
        -----
        - Ensures that mass profiles are monotonic and valid across the specified parameter ranges.
        - Issues warnings if profiles are nearly constant over radius or if the interpolation 
        fails for specific halo masses. Warnings tend to be raised for the lowest masses,
        especially when using pixel window convolutions.
        - The sampled radius interval must cover both initial and mapped radii. If a mapped
        radius falls outside it, the displacement is set to zero rather than extrapolated.
        """

        if z_min <= 0: 
            assert z_linear_sampling, f"Geometric series not possible for {z_min} < z < {z_max}. Set z_linear_sampling = True, or z_min > 0"

        M_range  = np.geomspace(M_min, M_max, N_samples_Mass)
        r        = np.geomspace(R_min, R_max, N_samples_R)
        z_range  = np.linspace(z_min, z_max, N_samples_z) if z_linear_sampling else np.geomspace(z_min, z_max, N_samples_z)
        a_range  = 1/(1 + z_range)
        other_params = {k : np.atleast_1d(np.asarray(v, dtype = float)) for k, v in other_params.items()} #Allow lists/tuples
        p_keys   = list(other_params.keys()); setattr(self, 'p_keys', p_keys)
        d_interp = np.zeros([z_range.size, M_range.size, r.size] + [other_params[k].size for k in p_keys])

        if Rdelta_sampling: rdelta_range = np.geomspace(Rdelta_min, Rdelta_max, N_samples_R)
        
        #If other_params is empty then iterator will be empty and the code still works fine
        iterator = [p for p in product(*[np.arange(other_params[k].size) for k in p_keys])]

        #The slices below change the DMO/DMB parameters. Save them, so the profiles are returned unchanged.
        original_params = _record_parameters(self.DMO, p_keys) + _record_parameters(self.DMB, p_keys)

        tasks = [(a_range[j], p_keys, [other_params[p_keys[k_i]][c[k_i]] for k_i in range(len(p_keys))], r, M_range,
                  rdelta_range if Rdelta_sampling else None) for j in range(z_range.size) for c in iterator]
        with tqdm(total = d_interp.size//(M_range.size*r.size), desc = 'Building Table', disable = not verbose) as pbar:
            slices = _map_table_slices(self, '_table_slice', tasks, n_jobs, [self.cosmo], pbar)

        _restore_parameters(original_params)

        for (j, c), offsets in zip([(j, c) for j in range(z_range.size) for c in iterator], slices):
            d_interp[tuple([j, slice(None), slice(None)] + list(c))] = offsets #Build a custom index into the array


        input_rad  = np.log(r) if not Rdelta_sampling else np.log(rdelta_range)
        input_grid = tuple([np.log(1 + z_range), np.log(M_range), input_rad] + [other_params[k] for k in p_keys])

        self.raw_input_d = d_interp
        self.raw_input_z_range = np.log(1 + z_range)
        self.raw_input_M_range = np.log(M_range)
        self.raw_input_r_range = input_rad
        for k in other_params.keys(): setattr(self, 'raw_input_%s_range' % k, other_params[k]) #Save other raw inputs too
            
        self.interp_d = interpolate.RegularGridInterpolator(input_grid, d_interp, bounds_error = False, fill_value = np.nan)    
        self.Rdelta_sampling = Rdelta_sampling #Set so we know what to do during readout

        #Once all tabulation is done, we don't need to keep P(k) calculations in cosmology object.
        #This is good because the Pk class is not pickleable, so by destorying it here we
        #are able to keep this class pickleable.
        self.cosmo = destory_Pk(self.cosmo)

    
    def _warn_outside_table(self, z, M, r):
        """Warn if the requested redshifts, masses or radii fall outside the tabulated ranges."""

        if (np.size(z) == 0) or (np.size(M) == 0): return #No halos requested

        #Get the ranges we used as input, so we can check if requested
        #ranges are contained within the input/tabulated ranges.
        #We saved log(1 + z) so converting back to z here...
        z_tab = np.exp(self.raw_input_z_range) - 1
        M_tab = np.exp(self.raw_input_M_range)

        if _outside_range(z, np.min(z_tab), np.max(z_tab)):
            warn_text = f"Requested redshift range [{np.min(z)}, {np.max(z)}] outside table's range [{np.min(z_tab)}, {np.max(z_tab)}]"
            warnings.warn(warn_text, UserWarning)

        if _outside_range(M, np.min(M_tab), np.max(M_tab)):
            warn_text = (f"Requested log_Mass range [{np.log10(np.min(M))}, {np.log10(np.max(M))}] outside "
                         f"table's range [{np.log10(np.min(M_tab))}, {np.log10(np.max(M_tab))}]")
            warnings.warn(warn_text, UserWarning)

        if not self.Rdelta_sampling:
            r_checked = np.asarray(r)
            r_checked = r_checked[r_checked != 0]
            if r_checked.size: self._warn_outside_radii(np.min(r_checked), np.max(r_checked))


    def _warn_outside_radii(self, r_min, r_max):
        """Warn if the requested non-zero radii (smallest r_min, largest r_max) fall outside the tabulated range."""

        r_tab = np.exp(self.raw_input_r_range)

        if _outside_range(np.array([r_min, r_max]), np.min(r_tab), np.max(r_tab)):
            warn_text = f"Requested Radius range [{r_min}, {r_max}] outside table's range [{np.min(r_tab)}, {np.max(r_tab)}]"
            warnings.warn(warn_text, UserWarning)


    def _check_table_kwargs(self, kwargs, method = 'displacement'):
        """Check that exactly the tabulated extra parameters were passed."""

        if not hasattr(self, 'interp_d'):
            raise NameError("No Table created. Run setup_interpolator() method first")

        for k in self.p_keys:
            assert k in kwargs.keys(), "Need to provide %s as input into `%s'. Table was built with this." % (k, method)

        extra = [k for k in kwargs.keys() if k not in self.p_keys]
        if len(extra) > 0:
            raise ValueError(f"Parameters {extra} were passed to `{method}', but the table was only built with {self.p_keys}.")


    def _displacement_batch(self, r, halo, M, a, **kwargs):
        """
        Displacements of many halos in a single read of the table, as used by the runners.

        `M`, `a` and the values of `kwargs` hold one entry per halo, and `halo` gives, for every radius
        in `r`, the index of the halo it belongs to. The result has the shape of `r`, and each entry equals
        `displacement(r[i], M[halo[i]], a[halo[i]], ...)` up to floating-point rounding. Reading the table
        once for all halos avoids the per-call overhead of the interpolator, which otherwise dominates
        when each halo has only a few hundred radii.
        """

        self._check_table_kwargs(kwargs)

        r     = np.asarray(r, dtype = float)
        halo  = np.asarray(halo, dtype = int)
        M     = np.atleast_1d(np.asarray(M, dtype = float))
        a     = np.broadcast_to(np.asarray(a, dtype = float), M.shape)
        if r.size == 0: return np.zeros(0)

        R     = _halo_radius(self.mass_def, self.cosmo, M, a)/a #in comoving Mpc
        used  = np.zeros(M.size, dtype = bool); used[halo] = True #Halos with at least one radius
        self._warn_outside_table(1/a[used] - 1, M[used], r)

        #A 3D table (no extra parameters): one kernel gathers each radius's halo coordinates, reads the table and applies the
        #cutoff (the same values as below)
        if not self.p_keys:
            out = _interpolate_pairs_3d(self.interp_d, np.log(1/a), np.log(M), halo, r, np.log(R) if self.Rdelta_sampling else np.zeros(M.size),
                                        self.epsilon_max * R)
            if out is not None: return out

        z_in  = np.log(1/a)[halo] #This is log(1 + z)
        M_in  = np.log(M)[halo]
        r_zero = r == 0
        r_log  = np.log(np.where(r_zero, 1.0, r))
        r_in  = r_log - np.log(R)[halo] if self.Rdelta_sampling else r_log
        k_in  = [np.broadcast_to(np.asarray(kwargs[k], dtype = float), M.shape)[halo] for k in self.p_keys]
        displ = _interpolate(self.interp_d, tuple([z_in, M_in, r_in] + k_in))

        return np.where(r_zero, 0, np.where(r < self.epsilon_max*R[halo], displ, 0)) #Set large-scale displacements to 0


    def _displacement_pairs(self, M, a, **kwargs):
        """
        Displacements of many (halo, radius) pairs of a fixed set of halos, as used by the runners within their loops.

        `M`, `a` and the values of `kwargs` hold one entry per halo. Returns `read(r, halo, hsel)`, equal to
        `_displacement_batch(r, halo, M[hsel], a[hsel], ...)` for the halos `hsel` of a chunk (`halo`: each radius's index
        into `hsel`): the halos' table coordinates, radii and the redshift / mass range checks are computed once here, so
        that a call is a GIL-free scan of the radii (for the radius check) and a GIL-free table read. Returns None if the
        table is not read in one kernel (extra parameters, or not a linear 3D table); `_displacement_batch` is used then.
        """

        self._check_table_kwargs(kwargs)
        table = _pairs_3d_table(self.interp_d)
        if self.p_keys or (table is None): return None

        M  = np.atleast_1d(np.asarray(M, dtype = float))
        a  = np.broadcast_to(np.asarray(a, dtype = float), M.shape)
        R  = _halo_radius(self.mass_def, self.cosmo, M, a)/a #in comoving Mpc
        x0 = np.log(1/a) #log(1 + z)
        x1 = np.log(M)
        lR = np.log(R) if self.Rdelta_sampling else np.zeros(M.size)
        rc = self.epsilon_max * R
        self._warn_outside_table(1/a - 1, M, np.zeros(0)) #the radii are checked per call

        def read(r, halo, hsel):
            r   = np.ascontiguousarray(r, dtype = float)
            out = np.empty(r.size)
            if r.size == 0: return out

            if not self.Rdelta_sampling:
                r_min, r_max, n = _nonzero_range(r)
                if n > 0: self._warn_outside_radii(r_min, r_max)

            _linear_pairs_3d(*table, x0[hsel], x1[hsel], np.ascontiguousarray(halo, dtype = np.int64), r, lR[hsel], rc[hsel], out)
            return out

        return read


    def _displacement_curves(self, M, a, r = None, n_threads = 1, **kwargs):
        """
        Displacement of every halo tabulated along the table's radial nodes, as used by the snapshot runner.

        Returns `(nodes, curves, shift, R_cut)`: for halo `i` at comoving radius `x`, the displacement is the
        linear interpolation of `curves[i]` over `nodes` at `log(x) - shift[i]` (NaN outside the nodes), and
        zero for `x >= R_cut[i]`. Since the table is linear in the radial coordinate, this equals
        `displacement(x, M[i], a[i], ...)` up to floating-point rounding. `M`, `a` and the values of `kwargs`
        hold one entry per halo, and `r` (optional) are the radii that will be requested, used only for the
        usual out-of-range warnings. The table is read by `n_threads` threads (the result does not depend on
        it). Returns None unless the table is a linear `RegularGridInterpolator` giving NaN outside its range
        (as built by `setup_interpolator`), since the curves do not extrapolate.
        """

        self._check_table_kwargs(kwargs)
        table = self.interp_d
        if not (isinstance(table, interpolate.RegularGridInterpolator) and (table.method == 'linear') and
                (not table.bounds_error) and (table.fill_value is not None) and np.isnan(table.fill_value)):
            return None

        M     = np.atleast_1d(np.asarray(M, dtype = float))
        a     = np.broadcast_to(np.asarray(a, dtype = float), M.shape)
        R     = _halo_radius(self.mass_def, self.cosmo, M, a)/a #in comoving Mpc
        self._warn_outside_table(1/a - 1, M, np.atleast_1d(r) if r is not None else np.exp(self.raw_input_r_range[[0, -1]]))

        nodes  = np.asarray(table.grid[2], dtype = float)
        n      = nodes.size
        k_all  = [np.broadcast_to(np.asarray(kwargs[k], dtype = float), M.shape) for k in self.p_keys]

        #The table along its radial nodes, for each halo's (log(1 + z), log(M), extra parameters)
        curves = _interpolate_curves(table, np.column_stack([np.log(1/a), np.log(M)] + k_all), axis = 2, n_threads = n_threads)

        def read(halos):
            k_in   = [np.repeat(k[halos], n) for k in k_all]
            points = tuple([np.repeat(np.log(1/a[halos]), n), np.repeat(np.log(M[halos]), n), np.tile(nodes, halos.size)] + k_in)
            return _interpolate(table, points).reshape(halos.size, n)

        if curves is None: #Tables that the compiled readout does not handle
            groups = np.array_split(np.arange(M.size), max(1, min(int(n_threads), M.size)))
            if len(groups) == 1:
                curves = read(groups[0])
            else:
                with ThreadPoolExecutor(max_workers = len(groups)) as executor: #The table readout releases the GIL
                    curves = np.concatenate(list(executor.map(read, groups)), axis = 0)
        shift  = np.log(R) if self.Rdelta_sampling else np.zeros(M.size)

        return nodes, curves, shift, self.epsilon_max*R


    def _readout(self, r, M, a, **kwargs):

        """
        Read out the displacement from the interpolation table.

        This method retrieves the displacement function values from the precomputed 
        interpolation table for given radii, halo masses, and scale factor. It sets 
        displacement values to zero beyond `r > R * epsilon_max`, where `R` is the
        halo radius.

        Parameters
        ----------
        r : array_like
            Radii at which to evaluate the displacement, in comoving Mpc.
        M : array_like
            Halo mass or array of halo masses, in solar masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.
        **kwargs : dict
            Additional parameters required by the interpolation table.

        Returns
        -------
        displ : ndarray
            Displacement values corresponding to the input radii and masses.

        Notes
        -----
        - Ensures that displacements are set to zero for radii beyond `epsilon_max` 
        times the halo radius to avoid unphysical values.
        """
        
        table = self.interp_d #The interpolation table to use
        r_use = np.atleast_1d(r)
        M_use = np.atleast_1d(M)
        a_use = np.atleast_1d(a)
        z_use = 1/a_use - 1
        
        displ = np.zeros([M_use.size, r_use.size])
        empty = np.ones_like(r_use)
        z_in  = np.log(1/a)*empty #This is log(1 + z)
        r_zero = r_use == 0
        r_in  = np.log(np.where(r_zero, 1.0, r_use))
        k_in  = [kwargs[k] * empty for k in self.p_keys] #Same order as the table axes, not the kwargs order

        self._warn_outside_table(z_use, M_use, r_use)

        for i in range(M_use.size):
            M_in  = np.log(M_use[i])*empty
            R     = self.mass_def.get_radius(self.cosmo, M_use[i], a)/a #in comoving Mpc
            
            #If Rdelta sampling, the sample in r/Rdelta not r.
            #The table would have been constructed appropriately
            r_tab_in = r_in - np.log(R) if self.Rdelta_sampling else r_in
            displ[i] = _interpolate(table, tuple([z_in, M_in, r_tab_in] + k_in))
            
            inside   = (r < self.epsilon_max*R)
            displ[i] = np.where(r_zero, 0, np.where(inside, displ[i], 0)) #Set large-scale displacements to 0
            
        #Handle dimensions so input dimensions are mirrored in the output
        if np.ndim(r) == 0:
            displ = np.squeeze(displ, axis=-1)
        if np.ndim(M) == 0:
            displ = np.squeeze(displ, axis=0)
            
        return displ

    
    def displacement(self, r, M, a, **kwargs):
        """
        Return the displacement needed to convert the matter distribution
        from the dmo profiles to the dmb profiles, for the given radii, halo 
        masses, and scale factor. It never does a calculation on-the-fly and
        instead reads out a precomputed table.

        Parameters
        ----------
        r : array_like
            Radii at which to evaluate the displacement, in comoving Mpc.
        M : array_like
            Halo mass or array of halo masses, in solar masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.
        **kwargs : dict
            Additional parameters required by the interpolation table.

        Returns
        -------
        displ : ndarray
            Displacement values corresponding to the input radii and masses.
            In comoving Mpc.

        The regular radial mapping fixes the displacement at ``r = 0`` to zero.

        Raises
        ------
        NameError
            If the interpolation table has not been set up using `setup_interpolator()`.
        AssertionError
            If required parameters are not provided in `kwargs`.
        """
        
        self._check_table_kwargs(kwargs)

        return self._readout(r, M, a, **kwargs)



class Baryonification3D(BaryonificationClass):
    """
    Class implementing a 3D baryonification model. It extends 
    `BaryonificationClass` to provide the displacement function 
    in three dimensions.

    Inherits from
    -------------
    BaryonificationClass : Base class for baryonification models.

    Notes
    -----
    The `Baryonification3D` class is used to compute the 3D enclosed mass profiles.
    It integrates the density profile to obtain the cumulative 
    enclosed mass as a function of radius:

    .. math::

        M_{\\text{enc}}(r) = 4\\pi \\int_0^r \\rho(r') r'^2 \\, dr'

    the displacement function is then,

    .. math::

        \Delta d (r) = M_{\rm dmb}^{-1}(M_{\rm dmo}(r)) - r,

    
    Methods
    -------
    displacement(r, M, a, **kwargs)
        Compute the displacement function for a given mass, radii, and scale factor
    get_masses(model, r, M, a)
        Computes the enclosed mass profile for a given model, radii, halo mass, and scale factor.
    """

    def get_masses(self, model, r, M, a):
        """
        Computes the enclosed mass profile for a given model.

        This method calculates the cumulative enclosed mass profile for a specified 
        model (e.g., dark matter-only or dark matter-baryon), radii, halo mass, and 
        scale factor.

        Parameters
        ----------
        model : object
            The model instance used to calculate the mass profile (e.g., DMO or DMB).
        r : array_like
            Radii at which to evaluate the mass profile, in comoving Mpc.
        M : float or array_like
            Halo mass or array of halo masses, in solar masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.

        Returns
        -------
        M_f : ndarray
            Enclosed mass profile corresponding to the input radii and halo mass. 
            The output shape is (len(M), len(r)), unless M is a scalar, in which 
            case the shape is (len(r),). Units of solar masses.

        Notes
        -----
        - The method adjusts the integration range to ensure that the minimum and 
        maximum radii do not disrupt the integral, adding a 20% buffer.
        - Negative densities are set to zero to avoid unphysical results.
        - The enclosed mass \( M_{\\text{enc}}(r) \) is calculated using:

        .. math::

            M_{\\text{enc}}(r) = 4\\pi \\int_0^r \\rho(r') r'^2 \\, dr'

        - `PchipInterpolator` is used to interpolate the mass profile, ensuring smoothness 
        and avoiding artifacts due to Fourier space ringing.
        - If `M` is a scalar, the output is squeezed to remove extra dimensions.

        Examples
        --------
        Compute the enclosed mass profile for a given model:

        >>> baryon_model = Baryonification3D(DMO=dark_matter_profile, DMB=dmb_profile, cosmo=my_cosmology)
        >>> r = np.logspace(-2, 1, 50)  # Radii in comoving Mpc
        >>> M = 1e14  # Halo mass in solar masses
        >>> a = 0.8  # Scale factor corresponding to redshift z
        >>> mass_profile = baryon_model.get_masses(baryon_model.DMO, r, M, a)
        """

        return self._enclosed_mass(model.real, r, M, a, 4*np.pi, 3)


class Baryonification2D(BaryonificationClass):

    """
    Class implementing a 2D baryonification model. It extends 
    `BaryonificationClass` to provide the displacement function 
    in two dimensions.

    Inherits from
    -------------
    BaryonificationClass : Base class for baryonification models.

    Notes
    -----
    The `Baryonification2D` class is used to compute the 2D mass profiles. 
    It integrates the projected surface density profile, \( \Sigma(r) \), to obtain 
    the cumulative enclosed mass as a function of radius. 

    The enclosed mass \( M_{\\text{enc}}(r) \) is calculated by integrating the projected 
    surface density profile \( \Sigma(r) \) over circular annuli:

    .. math::

        M_{\\text{enc}}(r) = 2\\pi \\int_0^r \Sigma(r') r' \, dr'

    the displacement function is then

    .. math::

        \Delta d (r_{\\rm p}) = M_{\\rm DMB, p}^{-1}(M_{\\rm DMO, p}(r_{\\rm p})) - r_{\\rm p},

    where :math:`r_{\\rm p}` is the projected radius.

    """

    def get_masses(self, model, r, M, a):
        """
        Computes the enclosed mass profile for a given model using 2D projection.

        This method calculates the cumulative enclosed mass profile for a specified 
        model (e.g., dark matter-only or dark matter-baryon), radii, halo mass, and 
        scale factor.

        Parameters
        ----------
        model : object
            The model instance used to calculate the mass profile (e.g., DMO or DMB).
        r : array_like
            Radii at which to evaluate the mass profile, in comoving Mpc.
        M : float or array_like
            Halo mass or array of halo masses, in solar masses.
        a : float
            Scale factor, related to redshift by `a = 1 / (1 + z)`.

        Returns
        -------
        M_f : ndarray
            Enclosed mass profile corresponding to the input radii and halo mass. 
            The output shape is (len(M), len(r)), unless M is a scalar, in which 
            case the shape is (len(r),). In units of solar masses.

        Notes
        -----
        - The method adjusts the integration range to ensure that the minimum and 
        maximum radii do not disrupt the integral, adding a 20% buffer.
        - Negative surface densities are set to zero to avoid unphysical results.
        - The enclosed mass \( M_{\\text{enc}}(r) \) is calculated using:

        .. math::

            M_{\\text{enc}}(r) = 2\\pi \\int_0^r \\Sigma(r') r' \\, dr'

        - `PchipInterpolator` is used to interpolate the mass profile, ensuring smoothness 
        and avoiding artifacts due to Fourier space ringing.
        - If `M` is a scalar, the output is squeezed to remove extra dimensions.

        Examples
        --------
        Compute the enclosed mass profile for a given model using 2D projection:

        >>> baryon_model = Baryonification2D(DMO=dark_matter_profile, DMB=dmb_profile, cosmo=my_cosmology)
        >>> r = np.logspace(-2, 1, 50)  # Radii in comoving Mpc
        >>> M = 1e14  # Halo mass in solar masses
        >>> a = 0.5  # Scale factor corresponding to redshift z
        >>> mass_profile = baryon_model.get_masses(baryon_model.DMO, r, M, a)
        """

        return self._enclosed_mass(model.projected, r, M, a, 2*np.pi, 2)
