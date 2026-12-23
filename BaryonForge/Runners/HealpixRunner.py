import numpy as np
import pyccl as ccl
import healpy as hp
import warnings
import functools
from contextlib import contextmanager

from scipy import interpolate
from ..utils.Tabulate import _get_parameter, _set_parameter, _record_parameters, _restore_parameters
from ..utils.misc import _default_mass_def, _runner_cosmology, _check_p_keys, _halo_radius, _batch_method
from ..utils.Pixel import ConvolvedProfile, HealPixel
from ..Profiles.BaryonCorrection import Baryonification2D
from ._chunks import (_add_at, _adder, _bucket_entries, _bucket_bounds, _scatter_entries, _zeros,
                      _all_close_to_zero, _nonzero, _sum, _max_row_norm, _n_threads, _chunk_bounds, _run_chunks, _evaluate_pairs)
from ._kernels import (_discs, _pix_vectors, _pair_vectors, _pair_distances, _unit_vector_shift, _split_moved, regrid_pixels_hpix,
                       _map_weights_cubic, _correction_pairs, _table_at_centres, _table_at_x, hp_ring_tables)


__all__ = ['DefaultRunner', 'BaryonifyShell', 'PaintProfilesShell', 'PaintProfilesAnisShell',
           'regrid_pixels_hpix']


#Settings of BaryonifyShell's corrections (use_corrections = True)
_POLAR_MAX_SIZE = 4    #Halos with R200c below this many pixels: pixel masses from the polar quadrature
_CORE_SAMPLES   = 2    #The others: within their core, profiles averaged over the 4^_CORE_SAMPLES children of each pixel
_RING_DU        = 0.5  #Quadrature rings: log-spaced (dln r = _RING_DLN) from 1e-3 R200c until _RING_DU pixels apart, then uniform
_RING_DLN       = 0.1
_PAIR_MARGIN    = 1.0  #The correction's pairs extend this many pixels beyond the cutout (a pixel crossing its edge is within it)
_TABLE_NX       = 256  #Profile tables: radii (log, 1e-3 to 1.05 epsilon_max R200c), masses, redshifts
_TABLE_NM       = 16
_TABLE_NZ       = 2


class DefaultRunner(object):
    """
    A utility class for handling input/output operations related to halo lightcone catalogs and lightcone shells.

    This class provides methods for managing and processing data associated with halo lightcone catalogs,
    including constructing rotation matrices and generating coordinate arrays.

    Parameters
    ----------
    HaloLightConeCatalog : object
        An instance of a halo lightcone catalog, which contains data about the halos and their properties.
        It must have a `cosmology` attribute to specify the cosmological parameters.

    LightconeShell : object
        An instance of a lightcone shell, representing a thin shell in the lightcone where halos are located.

    epsilon_max : float
        A parameter specifying the maximum size, in units of halo radius, of cutouts made around
        each halo during painting/baryonification.

    model : object
        An object that generates profiles or displacements. For example, see `Baryonification2D` or `Pressure`

    use_ellipticity : bool, optional
        A flag indicating whether to use ellipticity in calculations. Default is False.
        If set to True, a NotImplementedError is raised, as this mode has not yet been
        implemented for curved, full-sky baryonification.

    mass_def : object, optional
        An instance of a mass definition object from the CCL (Core Cosmology Library), specifying
        the mass definition to be used. Default is None, in which case the mass definition of `model` is used (or 200c, if `model` has none).

    include_pixel_size : bool, optional
        Only used when painting, not baryonifying.
        If True, then the returned map is multiplied by the area of the pixel.
        Thus, painting with a surface density profile results in a Mass map.
        Defaults to False.

        Note that the pixel area is computed as `pixarea * D_A**2` with the *physical*
        angular diameter distance, so this only gives the right answer for a profile
        that has already been converted to physical units with
        `ComovingToPhysical(..., factor = -3)`. Painting a raw comoving surface density
        with this flag leaves the map a factor of `a**2` off.

    verbose : bool, optional
        A flag to enable verbose output for logging or debugging purposes. Default is True.

    n_jobs : int, optional
        Number of threads used to process the halos. Default is 1 (serial). Use -1 for all available
        cores (-2 for all but one, and so on). The output does not depend on `n_jobs`: halos are processed
        in fixed chunks and their contributions are always added to the map in catalog order.

    Attributes
    ----------
    HaloLightConeCatalog, LightconeShell, model, epsilon_max, mass_def, include_pixel_size, verbose, n_jobs, use_ellipticity
        The inputs above.

    cosmo : object
        The cosmology object extracted from `HaloLightConeCatalog`.

    Methods
    -------
    build_Rmat(A, ref)
        Constructs a 2x2 rotation matrix to rotate vector A to align with the reference vector ref.

    coord_array(*args)
        Flattens and stacks input arrays into a 2D array of coordinates.

    Raises
    ------
    NotImplementedError
        If `use_ellipticity` is set to True.
    """


    def __init__(self, HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity = False,
                 mass_def = None, include_pixel_size = False, verbose = True, n_jobs = 1):
        self.HaloLightConeCatalog = HaloLightConeCatalog
        self.LightconeShell       = LightconeShell
        self.cosmo       = HaloLightConeCatalog.cosmology
        self.model       = model
        self.epsilon_max = epsilon_max
        self.mass_def    = _default_mass_def(model) if mass_def is None else mass_def
        self.verbose     = verbose

        self.n_jobs             = n_jobs
        self.use_ellipticity    = use_ellipticity
        self.include_pixel_size = include_pixel_size

        if use_ellipticity:
            raise NotImplementedError("You have set use_ellipticity = True, but this not yet implemented for HealpixRunner")


    #Largest number of (halo, pixel) pairs handled in one chunk. Bounds the memory of a chunk (~100 bytes per pair
    #in the transport, a few times more in BaryonifyShell's corrections, which use chunks of a quarter of this), and
    #with it that of the up to 2 n_threads chunks in flight, while keeping the per-chunk overheads negligible.
    _max_pairs_per_chunk = 1_000_000


    def _n_threads(self):
        """Number of threads to use, following the joblib convention for negative `n_jobs`."""

        return _n_threads(self.n_jobs)


    def _halo_table(self, cosmo, D_a, keys):
        """
        Quantities of every halo in the catalog, computed once rather than inside the loop over halos:
        mass `M`, scale factor `a`, angular diameter distance `D` (physical Mpc), unit vector `vec`,
        halo radius `R` (physical Mpc), angular cutout radius `radius`, and the extra (tabulated) properties `other`.
        """

        cat = self.HaloLightConeCatalog.cat
        M   = np.asarray(cat['M'],   dtype = float)
        z   = np.asarray(cat['z'],   dtype = float)
        ra  = np.asarray(cat['ra'],  dtype = float)
        dec = np.asarray(cat['dec'], dtype = float)
        a   = 1/(1 + z)
        R   = _halo_radius(self.mass_def, cosmo, M, a) #in physical Mpc

        D = np.asarray(D_a(z), dtype = float) #also physical Mpc since Ang. Diam. Dist.
        return {'M' : M, 'a' : a, 'D' : D, 'ra' : ra, 'dec' : dec,
                'vec'    : np.atleast_2d(hp.ang2vec(ra, dec, lonlat = True)),
                'R'      : R,
                'radius' : R * self.epsilon_max / D,
                'other'  : {key : np.asarray(cat[key]) for key in keys}}


    def _halo_chunks(self, H, NSIDE, max_pairs = None):
        """
        Splits the catalog, in order, into chunks of consecutive halos with at most ~`max_pairs` (default
        `_max_pairs_per_chunk`) (halo, pixel) pairs each (estimated from the cutout areas), and with enough chunks to
        balance the threads. The chunking does not change the output.
        """

        n_pix = np.pi * H['radius']**2 / hp.nside2pixarea(NSIDE) + 4
        return _chunk_bounds(n_pix, max_pairs or self._max_pairs_per_chunk, self._n_threads())


    def _run_chunks(self, function, chunks, desc = None):
        """
        Yields `function(chunk)` for every chunk, in chunk order, running up to `_n_threads()` chunks at once.
        A progress bar is shown if `desc` is given.
        """

        return _run_chunks(function, chunks, self._n_threads(), self.verbose, desc)


    def _chunk_pixels(self, halos, H, NSIDE, min_pixels = 0):
        """
        Pixels within the cutout of every halo in `halos`. Returns the pixel indices of all (halo, pixel)
        pairs, and the chunk-local index of the halo of each pair. A halo with fewer than `min_pixels`
        pixels in its cutout uses the 4 pixels of HEALPix interpolation at its center instead.
        """

        #As hp.query_disc (inclusive = False) per halo, and hp.get_interp_weights at its centre for the small ones, in one kernel
        return _discs(NSIDE, np.ascontiguousarray(H['vec']), np.ascontiguousarray(H['radius'], dtype = float),
                      np.asarray(halos, dtype = np.int64), min_pixels, *_ring_tables(NSIDE))


    def _chunk_geometry(self, halos, hid, pix, H, NSIDE):
        """
        For every (halo, pixel) pair: the distance between pixel and halo (physical Mpc, at the halo's
        distance; we assume flat cosmologies, where D_a is the right distance to use here).
        """

        x, y, z = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]
        return _pair_distances(x, y, z, hid, np.ascontiguousarray(H['vec'][halos]), H['D'][halos])


    def _evaluate(self, model, method, cosmo, r, hid, halos, H):
        """
        `model.<method>` (`'displacement'` or `'projected'`) for every (halo, pixel) pair of a chunk, where
        `r` are the comoving radii of the pairs and `hid` their chunk-local halo index. Uses the model's
        batched readout if it has one (eg. `Baryonification2D`, `TabulatedProfile`), and otherwise calls the
        model once per halo.
        """

        keys = _check_p_keys(model)
        return _evaluate_pairs(model, method, cosmo, r, hid, H['M'][halos], H['a'][halos],
                               {k : H['other'][k][halos] for k in keys})


    def _displacement_reader(self, H, keys):
        """
        The model's reader of pair displacements for the halos of the halo table `H` (`_displacement_pairs`: their table
        coordinates and range checks computed once, then one GIL-free read per call), or None if the model has none that
        can stand in for its `displacement` (then `_evaluate` is used).
        """

        pairs = _batch_method(self.model, '_displacement_pairs', 'displacement', '_displacement', '_readout')
        return None if pairs is None else pairs(H['M'], H['a'], **{k : H['other'][k] for k in keys})


    def build_Rmat(self, A, ref):
        """
        Constructs a 2x2 rotation matrix to rotate vector A to align with the reference vector `ref`.

        This method normalizes both input vectors and computes the rotation angle required to align
        vector A with the reference vector ref. It then constructs and returns the corresponding
        rotation matrix.

        Parameters
        ----------
        A : ndarray
            A 1D array representing the vector to be rotated. It will be normalized within the method.

        ref : ndarray
            A 1D array representing the reference vector to which A is to be aligned. It will also be normalized.

        Returns
        -------
        Rmat : ndarray
            A 2x2 rotation matrix that rotates vector A to align with vector ref.
        """

        #Not in-place, so the inputs are not modified
        A   = np.asarray(A,   dtype = float) / np.linalg.norm(A)
        ref = np.asarray(ref, dtype = float) / np.linalg.norm(ref)

        #Signed angle from A to ref (arccos alone cannot tell the rotation direction)
        ang = np.arctan2(A[0]*ref[1] - A[1]*ref[0], np.dot(A, ref))
        Rmat = np.array([[np.cos(ang), -np.sin(ang)],
                         [np.sin(ang), np.cos(ang)]])
        return Rmat


    def coord_array(self, *args):
        """
        Flattens and stacks input arrays into a 2D array of coordinates.

        This method takes multiple input arrays, flattens each, and stacks them column-wise to
        create a single 2D array where each row represents a coordinate.

        Parameters
        ----------
        *args : list of ndarrays
            Arrays to be flattened and stacked. Each input array represents one dimension of the
            coordinates. All arrays must have the same shape.

        Returns
        -------
        coords : ndarray
            A 2D array of shape (N, M) where N is the total number of elements (after flattening) and M
            is the number of input arrays. Each row represents a coordinate.
        """

        return np.vstack([a.flatten() for a in args]).T


class BaryonifyShell(DefaultRunner):
    r"""
    A class to apply baryonification to lightcone shells using a halo catalog.

    The `BaryonifyShell` class inherits from `DefaultRunner` and is designed to process a lightcone shell
    by applying baryonification techniques to adjust the matter distribution. It uses a halo catalog to
    determine the necessary adjustments based on halo properties, cosmological parameters, and a specified model.

    The input maps should be MASS maps rather than density maps. This is because the method uses
    pix = 0 to identify empty pixels.

    The halo profiles are projected as if each halo sits at the center of the shell, so the projection depth
    of the `model` (`proj_cutoff`, the half-length of the line-of-sight integral) should be half the comoving
    thickness of the shell. When the shell edges are known (`z_min`, `z_max` of the `LightconeShell`), a warning
    is raised if this is not the case.

    Parameters
    ----------
    HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity, mass_def, include_pixel_size,
    verbose, n_jobs
        See `DefaultRunner`.

    use_corrections : bool, optional
        If False (default), the whole-pixel transport: each pixel moves by the summed displacement of the halos whose
        cutouts cover it, and its mass is deposited onto the 4 pixels around its new centre (HEALPix bilinear weights).
        It is fast, but loses power towards the pixel scale (see Notes). Its model's profiles should include the pixel window,
        ConvolvedProfile(<profile>, HealPixel(NSIDE)) (a warning is raised otherwise). With the corrections, the profiles
        must not include it: they are integrated over the pixels (an error is raised for ConvolvedProfile).

        If True, the transport's discretization error is removed halo by halo with the model's profiles, and the map is
        deposited with cubic (Catmull-Rom) weights onto 16 pixels (bilinear near the poles). Validated against 3D
        baryonification of a simulation, the result converges with NSIDE at fixed ell. It costs about 5x the time of
        the whole-pixel transport. The model must be a `Baryonification2D` whose DMO profile has a one-halo `DarkMatter` component, and the `LightconeShell` must have its edges (`z_min`, `z_max`). The map
        must cover the full sky: its total, as the shell's mean mass, converts model masses to map units, and its mean is
        the uniform background.

    Attributes
    ----------
    correction_net_mass : float
        Set by `process()` with `use_corrections = True`: the net mass (map units) added by the corrections, the model's
        DMB - DMO mass within the correction radii (~0). It is 0 for an empty catalog or map.

    Methods
    -------
    process()
        Processes the lightcone shell by applying baryonification and returns the modified HEALPix map.

    Notes
    -----
    The whole-pixel transport misses the transport within the pixels of unresolved halo cores, and its bilinear deposit
    smooths the map where pixels move: a pixel moved by a fraction f of a pixel loses power ~ 2 f (1 - cos k) at
    wavenumber k per pixel spacing. The cubic deposit moves mass by central differences (an error of order f^2 k^4), but
    sharpens the unresolved cores, so it is only used with the corrections, which remove them.

    The corrections use the exact transport of each halo's model: the projected DMO profile moved by the applied 2D
    displacement (the DMB profile, within the cutout). With W_v[F] the whole-pixel transport of a pixel field F by the
    offsets v, o the total offset of each pixel and o_h that of halo h, b the map's mean per pixel, and P_DMO, P_T and
    P_1 a halo's pixel masses (map units) of the DMO profile, of its exact transport and of its one-halo DMO profile,

        corrected map = W_o[map - b - S] + b + sum_h ( P_T - b - W_{o_h}[P_DMO - b - P_1] + X_h ),

    where S = sum_h P_1 and each term covers the halo's cutout:

    - The own term replaces the whole-pixel transport of the halo's model by its exact transport. It uses the halo's own
      offset, for which the exact transport is known. The uniform background b is not transported: its whole-pixel
      transport is not linear in the offset, and per-halo terms would overcount it where offsets of overlapping halos
      cancel.
    - The one-halo masses P_1 move with their halo's offset (in the own term) and with the other halos' push
      u = o - o_h (the cross term X_h): the mass crossing each edge of the halo's core pixels is the line integral of its
      surface density along the edge (from the quadrature's ring masses) times the component of u across it (the mean
      of the two pixels'), taken from the upwind pixel and never from outside the core. It conserves mass. u is the
      column-averaged push of the other halos, right for projected statistics on average but not pair by pair (a shell
      has no line-of-sight positions).
    - A halo's core radius is where the DMO model's projected one-halo density falls below its projected two-halo
      excess over the shell's mean column, on the tables' grid of mass and redshift (1.3 - 1.6 R200c for 1e13 - 1e15
      Msun at z = 0.5). Beyond it, the matter is the halo's correlated surroundings, moved by the map's transport.
      Without a two-halo term, the core extends to the cutout.
    - Pixel masses of halos smaller than 4 pixels (R200c) come from a polar quadrature: rings about the halo carry their
      exact masses (from the tabulated enclosed masses) times the fraction of their circle inside the pixel. It
      conserves the halo's mass and resolves the pixel that holds it at any resolution. Larger halos use the profiles
      averaged over 16 sub-pixel samples within their core, and at the pixel centre beyond.
    - With extra halo properties (a model tabulated with `other_params`), the tables use the median property of the
      catalog's halos near each (mass, redshift) node, while the transport uses each halo's own values (a warning says
      so).
    """


    def __init__(self, HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity = False,
                 mass_def = None, include_pixel_size = False, verbose = True, n_jobs = 1,
                 *, use_corrections = False):
        super().__init__(HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity,
                         mass_def, include_pixel_size, verbose, n_jobs)

        self.use_corrections = use_corrections
        self._deposit        = 'cubic' if use_corrections else 'bilinear'      #the map's deposit (the correction uses the same)

        if use_corrections:
            if getattr(LightconeShell, 'z_min', None) is None:
                raise ValueError("use_corrections needs the shell edges (to convert model masses to map units). Pass z_min and z_max to the LightconeShell.")

            if not isinstance(model, Baryonification2D):
                raise ValueError("use_corrections needs a Baryonification2D model (with DMO and DMB profiles).")

            if not hasattr(model.DMO, 'DarkMatter'):
                raise ValueError("use_corrections needs a DMO profile with a one-halo `DarkMatter` component (eg. Schneider25.DarkMatterOnly), for its cross term.")

        #The pixel window: the whole-pixel transport moves each pixel by the displacement of the pixel-averaged profiles (a
        #ConvolvedProfile with HealPixel(NSIDE)), while the corrections integrate the unconvolved profiles over the pixels themselves
        convolved = [p for p in (getattr(model, 'DMO', None), getattr(model, 'DMB', None)) if isinstance(p, ConvolvedProfile)]

        if use_corrections and convolved:
            raise ValueError("use_corrections integrates the model's profiles over the pixels itself: pass unconvolved DMO and DMB profiles "
                             "to the Baryonification2D model, not ConvolvedProfile (it would apply the pixel window twice).")

        if (not use_corrections) and hasattr(model, 'DMO'):
            if not convolved:
                warnings.warn(f"The whole-pixel transport (use_corrections = False) moves pixels by the displacement of the model's profiles, "
                              f"which do not include the pixel window here. Use profiles convolved with it, "
                              f"ConvolvedProfile(<profile>, HealPixel({LightconeShell.NSIDE})), or use_corrections = True.")
            for p in convolved:
                if isinstance(p.Pixel, HealPixel) and p.Pixel.NSIDE != LightconeShell.NSIDE:
                    warnings.warn(f"The model's profiles are convolved with HealPixel({p.Pixel.NSIDE}), but the shell has NSIDE {LightconeShell.NSIDE}.")


    def process(self):
        """
        Applies baryonification to the lightcone shell using the halo catalog.

        This method iterates over each halo in the `HaloLightConeCatalog`, calculating the necessary
        displacements based on the halo's mass, redshift, and position. It uses the given `model` to
        compute the displacement, updates the HEALPix map accordingly, and ensures that the total mass
        remains consistent.

        Returns
        -------
        new_map : ndarray
            A 1D numpy array representing the modified HEALPix map after baryonification.

        Raises
        ------
        AssertionError
            If the sum of the new map values does not match the sum of the original map values,
            indicating an error in pixel regridding.

        ValueError
            If a halo has a non-finite mass, position or redshift, or z <= 0. With `use_corrections`, also if the model's
            one-halo profile is not a component of its DMO profile, or a halo's cutout or core is too large on the sky for
            the corrections (a halo very near the observer, or a very coarse NSIDE).

        Notes
        -----
        - This method assumes flat cosmologies for distance calculations.
        - A model with extra halo properties (eg. `cdelta`) must be a `ParamTabulatedProfile` or a `BaryonificationClass`
          tabulated with them (`other_params`), and the catalog must hold them as columns.
        - The method performs a quick check to ensure mass conservation by comparing the sum of the
          new map with the original map.
        """

        cosmo     = _runner_cosmology(self.cosmo)
        orig_map  = self.LightconeShell.map
        NSIDE     = self.LightconeShell.NSIDE
        n_threads = self._n_threads()
        cubic     = self._deposit == 'cubic' #The map's deposit: cubic (16 pixels) or bilinear (4 pixels)
        if self.use_corrections: self.correction_net_mass = 0.0 #Until the corrections are added (none for an empty map or catalog)


        #If somehow the map is just zeros, then we don't need to
        #do anything and can just return the map back. I don't know
        #why you'd pass a zero-map though....
        if _all_close_to_zero(orig_map): #np.allclose(orig_map, 0), stopping at the first non-zero pixel
            return orig_map


        #There is nothing to displace when the catalog is empty. In particular, do not build a
        #redshift interpolator from an empty array.
        if self.HaloLightConeCatalog.cat.size == 0:
            return orig_map


        #Build interpolator between redshift and ang-diam-dist.
        z_m = np.max(self.HaloLightConeCatalog.cat['z'])
        z_t = np.linspace(0, z_m + 0.1, 1000)
        D_a = interpolate.CubicSpline(z_t, ccl.angular_diameter_distance(cosmo, 1/(1 + z_t)))

        keys = _check_p_keys(self.model) #Names of extra (tabulated) model parameters
        H    = self._halo_table(cosmo, D_a, keys)

        #A halo with a non-finite property cannot be placed, and one at the observer (D = 0) would have the whole sky as cutout
        bad = ~(np.isfinite(H['M']) & np.isfinite(H['ra']) & np.isfinite(H['dec']) & (H['D'] > 0))
        if np.any(bad):
            raise ValueError(f"{np.sum(bad)} halo(s) in the catalog have a non-finite mass, position or redshift, or z <= 0.")


        #Halos are projected as if at the center of the shell. Check the projection depth matches the shell
        self._check_projection_depth(cosmo)


        #The model's reader of pair displacements for the catalog's halos (table coordinates and checks computed once), if it
        #has one; otherwise its batched readout per chunk
        read_disp = self._displacement_reader(H, keys)

        def offsets(halos, hid, x, y, z):
            #Displacements of points with unit vectors (x, y, z), each paired with the chunk-local halo `hid`
            hvec, D     = np.ascontiguousarray(H['vec'][halos]), H['D'][halos]
            r_sep       = _pair_distances(x, y, z, hid, hvec, D)
            a           = H['a'][halos][hid]

            #Compute the displacement needed. Convert input distance from physical --> comoving.
            #Then convert the output from comoving --> physical, since the pixel positions are physical
            if read_disp is not None: disp = read_disp(r_sep/a, hid, halos) * a
            else:                     disp = self._evaluate(self.model, 'displacement', cosmo, r_sep/a, hid, halos, H) * a

            #Now convert the 3D offset (disp along diff/r_sep, set to 0 if it is weird) into a shift in the
            #unit vector of the pixel: the unit vector of the new position minus the original unit vector
            return _unit_vector_shift(x, y, z, hid, hvec, D, r_sep, np.asarray(disp, dtype = float))

        def chunk_offsets(halos):
            #If there are less than 4 pixels in a cutout, use the 4 pixels around its centre
            pix, hid = self._chunk_pixels(halos, H, NSIDE, min_pixels = 4)
            x, y, z  = np.empty(pix.size), np.empty(pix.size), np.empty(pix.size)
            _pix_vectors(NSIDE, pix, x, y, z)
            off      = offsets(halos, hid, x, y, z)

            #Sorted into the accumulating threads' pixel ranges (each thread then adds only its own)
            if n_threads > 1: return _bucket_entries(pix, off, n_threads, orig_map.size)
            return pix, off, None


        #Accumulate the offsets in the UNIT VECTORS of the hpixels, halo by halo in catalog order. With threads,
        #the map-sized arrays are zeroed by all threads (rather than paged in one pixel at a time by the
        #accumulation), and each thread adds the offsets of one range of pixels, in the same order as a serial loop.
        pix_offsets = _zeros([orig_map.size, 3], n_threads)

        with _adder(n_threads, rows = True) as add:
            for pix, offset, starts in self._run_chunks(chunk_offsets, self._halo_chunks(H, NSIDE), 'Baryonifying matter'):
                add(pix_offsets, pix, offset, starts)


        #With the corrections, the field moved by the whole-pixel transport is the map minus the uniform background b and
        #the halos' one-halo pixel masses S; both are added back with the halos' corrections (see the class docstring)
        if self.use_corrections:
            correction, one_halo, c_bkg = self._corrections(cosmo, H, offsets, pix_offsets)
            field = orig_map - c_bkg - one_halo
        else:
            field = orig_map

        #Only select regions with non-zero values. Zero value pixels don't matter.
        p_pix = _nonzero(field, n_threads) #np.where(field != 0)[0], in threaded blocks


        #Reassign each displaced pixel to the pixels around its new position. Done in chunks of pixels
        #(threaded if n_jobs > 1) that are regridded in order, so the result does not depend on n_jobs.
        #Pixels that no halo displaced keep their value exactly: interpolated at their own center, healpy's weights
        #are not exactly (1, 0, 0, 0), and would leak up to ~1e-10 of the value (most near the poles, where angles
        #from unit vectors lose precision) to the neighbouring pixels.
        rings = _ring_tables(NSIDE)

        def chunk_weights(pix):
            moved, offset, moved_values, fixed, fixed_values = _split_moved(pix, pix_offsets, field)

            if cubic:
                c_pix, c_weight = np.empty((moved.size, 16), dtype = np.int64), np.empty((moved.size, 16))
                _map_weights_cubic(NSIDE, moved, pix_offsets, *rings, c_pix, c_weight)
                return moved_values, c_pix, c_weight, fixed, fixed_values

            new_vec         = np.stack( hp.pix2vec(NSIDE, moved), axis = 1) + offset
            new_ang         = np.stack( _vec2lonlat(new_vec), axis = 1) #As hp.vec2ang(new_vec, lonlat = True)
            c_pix, c_weight = hp.get_interp_weights(NSIDE, new_ang[:, 0], new_ang[:, 1], lonlat = True)
            return moved_values, c_pix.T, c_weight.T, fixed, fixed_values

        def chunk_deposit(pix):
            moved_values, c_pix, c_weight, fixed, fixed_values = chunk_weights(pix)
            regrid_pixels_hpix(new_map, moved_values, c_pix, c_weight)
            _add_at(new_map, fixed, fixed_values)
            return None

        #Each chunk deposits into the map in place: the even chunks, then the odd ones, run in parallel, as chunks long enough
        #for no two of them to touch the same pixels (`_deposit_chunks`). The order of the contributions to each pixel does
        #not depend on n_jobs
        chunks  = _deposit_chunks(p_pix, NSIDE, _max_row_norm(pix_offsets, n_threads), cubic)
        new_map = _zeros(orig_map.size, n_threads)

        for parity in (0, 1):
            for _ in self._run_chunks(chunk_deposit, chunks[parity::2]): pass


        #Do a quick check that the sum is the same
        new_sum = _sum(new_map, n_threads)
        old_sum = _sum(field, n_threads)
        assert np.isclose(new_sum, old_sum), "ERROR in pixel regridding, sum(new_map) [%0.14e] != sum(oldmap) [%0.14e]" % (new_sum, old_sum)


        #Add the corrections, and the background removed from the transported field (the correction's net mass is the
        #model's DMB - DMO mass within the correction radii, ~0 for large radii)
        if self.use_corrections:
            self.correction_net_mass = float(np.sum(correction) - np.sum(one_halo))
            new_map += correction
            new_map += c_bkg
        return new_map


    def _corrections(self, cosmo, H, offsets, pix_offsets):
        """
        The corrections of every halo in the halo table `H` (see the class docstring): returns their sum (the pixel, own-offset
        and cross terms), the halos' summed one-halo pixel masses S and the map's mean per pixel b. `offsets(halos, hid, x, y, z)`
        gives the halos' own offsets of (halo, pixel) pairs, and `pix_offsets` the total offset of every pixel.
        """

        orig_map  = self.LightconeShell.map
        NSIDE     = self.LightconeShell.NSIDE
        npix      = orig_map.size
        n_threads = self._n_threads()
        cubic     = self._deposit == 'cubic'
        n_dep     = 16 if cubic else 4 #Pixels per deposit

        #Profile tables, and each halo's core radius (in R200c): the one-halo / two-halo-excess crossover of the DMO model,
        #with the shell's mean column
        lnMg, zg, lnxg, tabs = self._correction_tables(cosmo, H)
        chi_lo, chi_hi       = self._shell_edges(cosmo)
        rho_m                = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
        lnM                  = np.log(H['M'])
        zc                   = 1/H['a'] - 1 #Second table coordinate
        x_core               = _core_radii(lnMg, zg, lnxg, tabs[0], tabs[2], rho_m * (chi_hi - chi_lo), lnM, zc, self.epsilon_max)

        #Map units (the map's total is the shell's mean mass) and the halos' geometry: comoving R200c and distance, angular R200c
        total  = _sum(orig_map, n_threads)
        bkg    = total / npix                                                           #Uniform background per pixel (map mean)
        q_unit = total / (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3))                  #Map units per Msun
        area   = 4*np.pi / npix                                                         #Pixel solid angle
        R      = H['R'] / H['a']                                                        #Comoving R200c
        chi    = H['D'] / H['a']                                                        #Comoving distance
        R_ang  = R / chi
        xr     = chi / R
        unit   = area * chi**2 * q_unit                                                 #Map units per table unit (Msun / Mpc^2)

        #Per halo: the background of its tables (their value at the largest radius) per pixel, whether all its pixel masses
        #come from the polar quadrature (halos smaller than _POLAR_MAX_SIZE pixels; the others' only in their cores)
        bk  = np.empty(H['M'].size)
        _table_at_x(tabs[0], lnMg, zg, lnxg, lnM, np.ascontiguousarray(zc, dtype = float), float(lnxg[-1]), bk)
        bk *= area * chi**2

        pixsize  = np.sqrt(area)
        polar    = R_ang < _POLAR_MAX_SIZE * pixsize

        #The quadrature works in each halo's gnomonic plane, so its pixels (a polar halo's cutout, the others' core) must lie
        #well within a hemisphere about the halo
        if np.any(np.where(polar, H['radius'] + _PAIR_MARGIN * pixsize, x_core * R_ang) + 2 * pixsize > np.pi / 4):
            raise ValueError("The corrections need each halo's cutout (halos below 4 pixels) or core (the others) within 45 deg of it "
                             "on the sky. Some halo exceeds this: it is very near the observer, or NSIDE is very coarse.")

        cos_core = np.cos(x_core * R / chi)                                             #Cosines of the angular core and cutout radii
        cos_cut  = np.cos(H['radius'])
        hvec     = np.ascontiguousarray(H['vec'])
        rings    = _ring_tables(NSIDE)
        bounds   = _bucket_bounds(n_threads, npix)                                      #The accumulating threads' pixel ranges

        #Enclosed (excess) mass of each table, M_k(< x) = int (Sigma_k - b) 2 pi x dx in units of R200c^2 (b: the DMO table's
        #value at the largest x for tables 0, 1; none for the one-halo tables), for the quadrature's exact ring masses
        #(whatever the ring width, eg. across the thin pile-up the cut displacement makes at the cutout)
        cum = np.empty((len(tabs),) + tabs[0].shape)

        for k in range(len(tabs)):
            S      = np.exp(tabs[k]) - (np.exp(tabs[0][..., -1:]) if k < 2 else 0.0)
            Sx     = S * np.exp(2 * lnxg)
            M0     = S[..., :1] * np.pi * np.exp(2 * lnxg[0])                           #Within the first node
            cum[k] = np.concatenate([M0, M0 + np.cumsum(np.pi * (Sx[..., 1:] + Sx[..., :-1]) * np.diff(lnxg), axis = -1)], axis = -1)

        #The correction's pairs extend _PAIR_MARGIN pixels beyond the cutout: the displacement applied at its edge (small but
        #not zero) moves mass across it, which the exactly transported profile places just outside. There the halo's own
        #offset is zero, as in the applied transport.
        H_pairs = dict(H, radius = H['radius'] + _PAIR_MARGIN * pixsize)

        def chunk_correction(halos):
            #The corrections of a chunk of halos: the pairs (sorted by halo, then pixel), their own offsets and the other
            #halos' push, the pixel masses of the halos not in the quadrature, then the rest per pair in `_correction_pairs`
            #(the polar quadrature, the own term's deposits and the cross term's edge fluxes)
            pix, hid = self._chunk_pixels(halos, H_pairs, NSIDE, min_pixels = 4)
            if pix.size == 0: return (np.zeros(0, dtype = np.int64), np.zeros(0), None) * 2
            key      = hid * npix + pix

            if np.any(key[1:] <= key[:-1]):
                order    = np.argsort(key, kind = 'stable')
                pix, hid = pix[order], hid[order]

            hidx    = halos[hid]
            x, y, z = np.empty(pix.size), np.empty(pix.size), np.empty(pix.size)
            cosg    = np.empty(pix.size)                                                #The cosine of each pair's angle from its halo
            _pair_vectors(NSIDE, pix, hidx, hvec, x, y, z, cosg)

            incut = cosg > cos_cut[hidx]                                                #Pairs of the applied transport
            own   = np.zeros((pix.size, 3))                                             #Their own offsets
            ic    = np.flatnonzero(incut)
            if ic.size: own[ic] = offsets(halos, hid[ic], x[ic], y[ic], z[ic])
            core  = np.flatnonzero(incut & (cosg > cos_core[hidx]))                     #The cross term's pairs: in the transport, in the core
            push  = pix_offsets[pix] - own                                              #The other halos' push u

            #The pixel masses (P_DMO, P_T, P_1) of the halos not in the quadrature: the profiles averaged over sub-pixel samples
            #within the core, else at the pixel centre. The quadrature's pairs (`quad`): the polar halos', and the core pairs
            #of the others (for the cross term's edges)
            quad       = polar[hidx]
            quad[core] = True
            Pnp        = np.empty((3, pix.size))                                        #(read by the kernel only for the pairs filled below)
            big        = np.flatnonzero(~polar[hidx])
            in_core    = np.isin(big, core, assume_unique = True)

            for lvl, sel in ((0, big[~in_core]), (_CORE_SAMPLES, big[in_core])):
                if sel.size == 0: continue
                n_ch = 4**lvl
                cv   = np.stack(hp.pix2vec(NSIDE << lvl, (hp.ring2nest(NSIDE, pix[sel])[:, None] * n_ch + np.arange(n_ch)).ravel(), nest = True))
                hs   = np.repeat(hidx[sel], n_ch)

                for k in range(3):
                    v = np.empty(hs.size)
                    _table_at_centres(tabs[k], lnMg, zg, lnxg, hvec, lnM, zc, xr, unit / n_ch, hs, cv[0], cv[1], cv[2], v)
                    Pnp[k, sel] = v.reshape(sel.size, n_ch).sum(axis = 1)

            hseg  = np.searchsorted(hid, np.arange(halos.size + 1))
            idx   = np.empty((1 + n_dep) * pix.size + 5 * core.size, dtype = np.int64)  #The pairs' deposits, and the cross term's
            val   = np.empty(idx.size)
            p1h   = np.empty(pix.size)                                                  #The pairs' one-halo pixel masses
            count = np.zeros(bounds.size, dtype = np.int64)
            nd    = _correction_pairs(NSIDE, pix, hseg, hvec[halos], lnM[halos], zc[halos], R_ang[halos], xr[halos], (R**2)[halos],
                                      bk[halos], polar[halos], quad, own, Pnp, cum, lnMg, zg, lnxg, _RING_DU * pixsize,
                                      _RING_DLN, bkg, q_unit, *rings, x, y, z, idx, val, p1h, core, push, bounds, count, cubic)

            #Sorted into the accumulating threads' pixel ranges with the kernel's counts (each thread then adds only its own);
            #the one-halo pixel masses, summed per pixel for S
            if n_threads > 1: return _scatter_entries(idx, val, nd, bounds, count, npix) + _bucket_entries(pix, p1h, n_threads, npix)
            return idx[:nd], val[:nd], None, pix, p1h, None

        correction = _zeros(npix, n_threads)
        one_halo   = _zeros(npix, n_threads)

        #The chunks' deposits are accumulated by threads (each a range of pixels), in chunk order. Chunks of a quarter of
        #the pairs: a pair of the correction costs several times one of the transport, and smaller chunks shorten the wait for the last
        with _adder(n_threads) as add:
            for c_idx, c_val, c_st, s_idx, s_val, s_st in self._run_chunks(chunk_correction, self._halo_chunks(H, NSIDE, self._max_pairs_per_chunk // 4),
                                                                          'Model correction'):
                if c_idx.size > 0: add(correction, c_idx, c_val, c_st)
                if s_idx.size > 0: add(one_halo, s_idx, s_val, s_st)

        return correction, one_halo, bkg


    def _shell_edges(self, cosmo):
        """Comoving distances (Mpc) of the inner and outer shell edges, or None if the edges are unknown."""

        Shell = self.LightconeShell
        if getattr(Shell, 'z_min', None) is None: return None
        return ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([Shell.z_min, Shell.z_max], dtype = float)))


    def _check_projection_depth(self, cosmo):
        """Warns if the projection half-depth of the model is not half the comoving thickness of the shell."""

        edges = self._shell_edges(cosmo)
        if edges is None: return
        half = (edges[1] - edges[0]) / 2
        proj = _get_parameter(self.model, 'proj_cutoff')

        if (proj is None) or (not np.isclose(proj, half, rtol = 1e-2)):
            warnings.warn(f"The model projects halos over proj_cutoff = {proj} Mpc (half-length), but the shell "
                          f"is {2*half:0.3f} Mpc thick. Set proj_cutoff = {half:0.3f} so halos are projected as if at "
                          f"the center of the shell, without double counting between adjacent shells.")


    def _correction_tables(self, cosmo, H):
        """
        Profile tables of the corrections on a grid of (log M, z, log x = log r / R200c), with r comoving: the log of the
        projected DMO profile (comoving surface density, Msun/Mpc^2), of its exact transport by the applied displacement, of
        the projected one-halo DMO profile and of its exact transport. Returns the grids and the (4, M, z, x) tables.
        """

        lnM  = np.log(H['M']); z = 1/H['a'] - 1
        lnMg = np.linspace(lnM.min(), lnM.max(), _TABLE_NM) if lnM.max() > lnM.min() else lnM.min() + np.zeros(2)
        zg   = np.linspace(z.min(), z.max(), _TABLE_NZ) if z.max() > z.min() else z.min() + np.zeros(2)
        lnxg = np.linspace(np.log(1e-3), np.log(1.05 * self.epsilon_max), _TABLE_NX)
        x    = np.exp(lnxg)

        #Extra halo properties of the model (eg. concentration): the corrections are an average over the halos of each mass and
        #redshift, so the tables use, per (log M, z) node, the median of each property over the catalog's halos nearest the node
        keys = list(_check_p_keys(self.model))
        rep  = self._node_medians(H, keys, lnMg, zg)
        if keys:
            warnings.warn(f"The corrections (use_corrections) are computed as a function of halo mass and redshift only: for the model's extra halo "
                          f"properties {keys}, its tables use the median value of the catalog's halos near each (mass, redshift) node "
                          f"(an average correction), while the transport uses each halo's own values.")

        #Per node: the projected DMO and one-halo DMO profiles, and the displacement the runner applies (zero beyond the cutout,
        #epsilon_max R200c) in units of R200c. The exact transports use this displacement (`_transport_table`), so that they
        #conserve mass like the map's transport, rather than the DMB profile (which differs from it near and beyond the cutout).
        #The two-halo term's correlation function depends only on z, so it is tabulated once per z node (`_shared_xi`)
        logS = np.zeros([2, lnMg.size, zg.size, lnxg.size])
        disp = np.zeros([lnMg.size, zg.size, lnxg.size])
        orig = _record_parameters(self.model.DMO, keys)

        try:
            with _shared_xi([self.model.DMO], _TabulatedXi(cosmo)):
                for j, zz in enumerate(zg):
                    a  = 1/(1 + zz)
                    Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a

                    for i in range(lnMg.size):
                        other = {k : rep[k][i, j] for k in keys}
                        for k in keys: _set_parameter(self.model.DMO, k, other[k])

                        logS[0, i, j] = _log_profile(self.model.DMO.projected(cosmo, x * Rg[i], np.exp(lnMg[i]), a))
                        logS[1, i, j] = _log_profile(self.model.DMO.DarkMatter.projected(cosmo, x * Rg[i], np.exp(lnMg[i]), a))
                        d             = np.asarray(self.model.displacement(x * Rg[i], np.exp(lnMg[i]), a, **other), dtype = float).reshape(-1) / Rg[i]
                        disp[i, j]    = np.where(x < self.epsilon_max, np.nan_to_num(d), 0.0)
        finally:
            _restore_parameters(orig)

        #The one-halo profile must be a component of the DMO profile (with the two-halo term, if any, the rest)
        if np.any(logS[1] > logS[0] + 0.05):
            raise ValueError("use_corrections needs DMO.DarkMatter to be the one-halo component of the DMO profile, but its projected "
                             "profile exceeds the DMO profile's (eg. a different projection depth, proj_cutoff, than the DMO profile).")

        #Untransported tables through the same remap (d = 0), so that they agree exactly with the transported ones where d = 0
        tabs = np.stack([_transport_table(lnxg, logS[0]), _transport_table(lnxg, logS[0], disp),
                         _transport_table(lnxg, logS[1]), _transport_table(lnxg, logS[1], disp)])
        return lnMg, zg, lnxg, tabs


    def _node_medians(self, H, keys, lnMg, zg):
        """
        Per (log M, z) node of the correction tables, the median of each extra halo property in `keys` over the catalog's
        halos nearest that node (the catalog median where a node has none). Returns {key : array (log M nodes, z nodes)}.
        """

        out = {}
        if not keys: return out

        iM   = np.clip(np.rint((np.log(H['M']) - lnMg[0]) / max(lnMg[1] - lnMg[0], 1e-300)), 0, lnMg.size - 1).astype(np.int64)
        iz   = np.clip(np.rint((1/H['a'] - 1 - zg[0]) / max(zg[1] - zg[0], 1e-300)), 0, zg.size - 1).astype(np.int64)
        node = iM * zg.size + iz
        srt  = np.argsort(node, kind = 'stable')
        cut  = np.searchsorted(node[srt], np.arange(lnMg.size * zg.size + 1))

        for k in keys:
            v   = np.asarray(H['other'][k], dtype = float)[srt]
            med = np.full(lnMg.size * zg.size, np.median(v))
            for n in range(med.size):
                if cut[n + 1] > cut[n]: med[n] = np.median(v[cut[n]:cut[n + 1]])
            out[k] = med.reshape(lnMg.size, zg.size)

        return out


class PaintProfilesShell(DefaultRunner):

    """
    A class to apply profile painting to a lightcone shell using a halo catalog.

    The `PaintProfilesShell` class inherits from `DefaultRunner` and is designed to process a lightcone shell
    by painting profiles to the map based on a given model and halo properties.

    Methods
    -------
    process()
        Processes the lightcone shell by painting baryonic profiles and returns the modified HEALPix map.
    """


    def process(self):
        """
        Applies profile painting to the lightcone shell using the halo catalog.

        This method iterates over each halo in the `HaloLightConeCatalog`, calculating the profile
        contributions based on the halo's mass, redshift, and position. It uses the provided model to
        compute the profile and updates the HEALPix map accordingly.

        Returns
        -------
        new_map : ndarray
            A 1D numpy array representing the modified HEALPix map after painting the baryonic profiles.

        Raises
        ------
        AssertionError
            If a model is not provided or if the provided model is not an instance of `ParamTabulatedProfile`
            when property keys are used.

        Notes
        -----
        - This method assumes flat cosmologies for distance calculations.
        - The `ParamTabulatedProfile` model is required if property keys are used in the model.
        - Non-finite profile values are set to zero before adding profiles to the map.
        """

        cosmo    = _runner_cosmology(self.cosmo)
        orig_map = self.LightconeShell.map
        new_map  = np.zeros(orig_map.shape, dtype = np.float64) #One map-sized allocation (zeros_like().astype() made two)
        NSIDE    = self.LightconeShell.NSIDE
        pixarea  = hp.nside2pixarea(NSIDE, degrees = False)

        if self.HaloLightConeCatalog.cat.size == 0:
            return new_map


        #Build interpolator between redshift and ang-diam-dist. Assume we never use z > 30
        z_m = np.max(self.HaloLightConeCatalog.cat['z'])
        z_t = np.linspace(0, z_m + 0.1, 1000)
        D_a = interpolate.CubicSpline(z_t, ccl.angular_diameter_distance(cosmo, 1/(1 + z_t)))

        assert np.max(self.HaloLightConeCatalog.cat['z']) <= 30, f"We assume max(z) = 30, but your catalog has max(z) = {np.max(self.HaloLightConeCatalog.cat['z'])}"
        keys = _check_p_keys(self.model) #Names of extra (tabulated) model parameters
        H    = self._halo_table(cosmo, D_a, keys)

        def chunk_paint(halos):
            #A halo smaller than a pixel has no pixel centers in its cutout, and so contributes no pairs.
            pix, hid = self._chunk_pixels(halos, H, NSIDE)
            r_sep    = self._chunk_geometry(halos, hid, pix, H, NSIDE)
            a        = H['a'][halos][hid]

            #Compute the painted map
            Paint = self._evaluate(self.model, 'projected', cosmo, r_sep/a, hid, halos, H)
            Paint = np.where(np.isfinite(Paint), Paint, 0) #Set non-finite values to 0

            #Add the pixel area back to the maps if requested by user.
            #This factor is needed to get, eg., mass maps when inputting density profiles
            #Factor of D helps convert from radian^2 to physical Mpc^2.
            #Since D is the *physical* ang. diam. distance, the profile must already be
            #in physical units (ie. wrapped in ComovingToPhysical with factor = -3).
            if self.include_pixel_size: Paint = Paint * (pixarea * H['D'][halos][hid]**2)
            return pix, Paint


        #Add the profiles to the new healpix map, halo by halo in catalog order (a GIL-free kernel, so the threads keep working)
        for pix, Paint in self._run_chunks(chunk_paint, self._halo_chunks(H, NSIDE), 'Painting Profile'):
            _add_at(new_map, pix, Paint)
        return new_map


class PaintProfilesAnisShell(DefaultRunner):

    """
    A class to apply profile painting to a lightcone shell using a halo catalog.

    The `PaintProfilesShell` class inherits from `DefaultRunner` and is designed to process a lightcone shell
    by painting profiles to the map based on a given model and halo properties.

    Methods
    -------
    process()
        Processes the lightcone shell by painting baryonic profiles and returns the modified HEALPix map.
    """


    def __init__(self, HaloLightConeCatalog, LightConeShell, epsilon_max, model, Tracer_model, Mtot_model,
                 background_val, global_tracer_fraction,
                 mass_def = None,
                 include_pixel_size = False, use_ellipticity = False, verbose = True, n_jobs = 1):
        self.Tracer_model           = Tracer_model
        self.Mtot_model             = Mtot_model
        self.background_val         = background_val
        self.global_tracer_fraction = global_tracer_fraction
        super().__init__(HaloLightConeCatalog, LightConeShell, epsilon_max, model, use_ellipticity, mass_def, include_pixel_size, verbose, n_jobs)


    def process(self):
        """
        Applies profile painting to the lightcone shell using the halo catalog.

        This method iterates over each halo in the `HaloLightConeCatalog`, calculating the profile
        contributions based on the halo's mass, redshift, and position. It uses the provided model to
        compute the profile and updates the HEALPix map accordingly.

        Returns
        -------
        new_map : ndarray
            A 1D numpy array representing the modified HEALPix map after painting the baryonic profiles.

        Raises
        ------
        AssertionError
            If a model is not provided or if the provided model is not an instance of `ParamTabulatedProfile`
            when property keys are used.

        Notes
        -----
        - This method assumes flat cosmologies for distance calculations.
        - The `ParamTabulatedProfile` model is required if property keys are used in the model.
        - Non-finite profile values are set to zero before adding profiles to the map.
        """

        cosmo    = _runner_cosmology(self.cosmo)
        orig_map = self.LightconeShell.map
        new_map  = np.zeros(orig_map.shape, dtype = np.float64) #One map-sized allocation (zeros_like().astype() made two)
        NSIDE    = self.LightconeShell.NSIDE
        pixarea  = hp.nside2pixarea(NSIDE, degrees = False)
        assert self.LightconeShell.redshift is not None, "The LightconeShell must have a redshift to use PaintProfilesAnisShell"


        #Include the shell redshift because the catalog can be empty or span a narrower redshift range.
        #Assume we never use z > 30.
        z_m  = max(np.max(self.HaloLightConeCatalog.cat['z'], initial = 0.0), self.LightconeShell.redshift)
        z_t  = np.linspace(0, z_m + 0.1, 1000)
        D_a  = interpolate.CubicSpline(z_t, ccl.angular_diameter_distance(cosmo, 1/(1 + z_t)))
        keys = list(dict.fromkeys(_check_p_keys(self.model) + _check_p_keys(self.Tracer_model)))


        #First we need to generate a model for the total mass distribution, according to the mass model
        Mtot_map = PaintProfilesShell(HaloLightConeCatalog = self.HaloLightConeCatalog,
                                      LightconeShell = self.LightconeShell,
                                      epsilon_max = self.epsilon_max, model = self.Mtot_model,
                                      use_ellipticity = self.use_ellipticity,
                                      include_pixel_size = True,
                                      mass_def = self.mass_def, verbose = self.verbose, n_jobs = self.n_jobs).process()


        #Physical volume of the (conical) pixel, over the projection length centered on the shell.
        #The projection length is comoving, so convert it to physical with the scale factor, since
        #D_A and the painted masses (with include_pixel_size = True) are physical.
        a_shell   = 1/(1 + self.LightconeShell.redshift)
        dL        = (2 * _get_parameter(self.Mtot_model, 'proj_cutoff')) * a_shell #Factor of 2 since proj_cutoff == Lproj/2
        dD        = D_a(self.LightconeShell.redshift)
        dV        = pixarea * ((dD + dL/2)**3 - np.clip(dD - dL/2, 0, None)**3) / 3
        rho_halos = np.sum(Mtot_map) / (dV * Mtot_map.size)


        #Now add the background contribution (we so far only have the halo contribution)
        #Force the background to be positive, incase the pasted density is larger than the box size.
        rho_m     = cosmo.rho_x(1/(self.LightconeShell.redshift + 1), species = 'matter', is_comoving = False)
        drho_m    = np.clip(rho_m - rho_halos, 0, None)
        Mtot_map += dV * drho_m

        if self.verbose:
            print(f"Inputted halos contribute {100*(rho_halos/rho_m):0.2f}% of the total matter density.")
            print(f"Remaining density is assigned to a uniform background.")

        if rho_halos > rho_m:
            warnings.warn("Inputted halos contribute more mass than is available for this mean matter density."
                          "Your Mtot_model profiles are either too extended or you are using the wrong cosmology.")
        H = self._halo_table(cosmo, D_a, keys)

        def chunk_paint(halos):
            #A halo smaller than a pixel has no pixel centers in its cutout, and so contributes no pairs.
            pix, hid = self._chunk_pixels(halos, H, NSIDE)
            r_sep    = self._chunk_geometry(halos, hid, pix, H, NSIDE)
            r        = r_sep/H['a'][halos][hid]
            area     = pixarea * H['D'][halos][hid]**2

            #Compute the painted map
            Painting = self._evaluate(self.model, 'projected', cosmo, r, hid, halos, H)
            Painting = np.where(np.isfinite(Painting), Painting, 0)
            Canvas   = self._evaluate(self.Tracer_model, 'projected', cosmo, r, hid, halos, H)
            Canvas   = np.where(np.isfinite(Canvas) & np.invert(np.isnan(Canvas)), Canvas, 0)
            Canvas   = Canvas * area #Tracer mass in pixel, same units as Mtot_map (painted with include_pixel_size = True)
            Mfrac    = np.divide(Canvas, Mtot_map[pix], out = np.zeros_like(Canvas), where = Mtot_map[pix] > 0)
            Mfrac   *= orig_map[pix]

            #Add the pixel area back to the maps if requested by user.
            #This factor is needed to get, eg., mass maps when inputting density profiles
            #Factor of D helps convert from radian^2 to physical Mpc^2.
            #Since D is the *physical* ang. diam. distance, the profile must already be
            #in physical units (ie. wrapped in ComovingToPhysical with factor = -3).
            if self.include_pixel_size: Painting = Painting * area
            return pix, Painting * Mfrac


        #Add the profiles to the new healpix map, halo by halo in catalog order (a GIL-free kernel, so the threads keep working)
        for pix, values in self._run_chunks(chunk_paint, self._halo_chunks(H, NSIDE), 'Painting Profile'):
            _add_at(new_map, pix, values)


        #Missing mass was assigned to uniform background. Here we account for that background's contribution
        #(The scalings are done in place, to avoid more map-sized arrays; the arithmetic is unchanged.)
        Mfrac  = np.divide(dV * drho_m, Mtot_map, out = np.zeros_like(Mtot_map), where = Mtot_map > 0)
        Mfrac *= orig_map
        Mfrac *= self.background_val * self.global_tracer_fraction #The background, Bkg


        #Same pixel-size factor as the halo terms above, using the shell's distance
        if self.include_pixel_size: Mfrac *= (pixarea * dD**2)
        new_map += Mfrac
        new_map  = new_map.reshape(orig_map.shape)
        return new_map


#=======================================================================================================================
#Module helpers used by the runners above (the numba kernels are in _kernels.py)
#=======================================================================================================================

def _log_profile(S):
    """log of a tabulated profile, with its non-finite or non-positive values set to its smallest positive value."""

    S = np.asarray(S, dtype = float)
    S = np.where(np.isfinite(S) & (S > 0), S, np.nan)
    if np.all(np.isnan(S)): raise ValueError("The corrections need a positive, finite projected profile at the table's radii.")
    return np.log(np.where(np.isnan(S), np.nanmin(S), S))


def _transport_table(lnxg, lnS, disp = None):
    """
    Conservative radial remap of the tabulated profiles `lnS` (log Sigma on [M, z, lnxg]) by the displacement table `disp`
    (in R200c on the same grid; None for no displacement). The mass of each radial cell [x_k, x_k+1] moves to
    [x_k + d_k, x_k+1 + d_k+1], spread uniformly in area, and the result is the mean surface density of each cell,
    interpolated to the grid. Mass is conserved exactly (also across a discontinuity of d, eg. at the cutout), and with the
    same remap (d = 0) for the untransported profile, the two agree exactly where d = 0.
    """

    x   = np.exp(lnxg)
    out = np.empty_like(lnS)
    xc  = np.sqrt(x[1:] * x[:-1])
    A   = np.pi * (x[1:]**2 - x[:-1]**2)

    for i in range(lnS.shape[0]):
        for j in range(lnS.shape[1]):
            S   = np.exp(lnS[i, j])
            m   = 0.5 * (S[1:] + S[:-1]) * A                                      #Cell masses
            d   = disp[i, j] if disp is not None else np.zeros(x.size)
            xn  = np.maximum(x + d, 0)
            lo2 = np.minimum(xn[:-1], xn[1:])**2; hi2 = np.maximum(xn[:-1], xn[1:])**2

            #Transported enclosed mass at the cell edges (inner disc, within x[0], stays)
            w         = np.clip((x[:, None]**2 - lo2[None, :]) / np.maximum(hi2 - lo2, 1e-300)[None, :], 0, 1)
            MT        = np.pi * x[0]**2 * S[0] + w @ m
            ST        = np.maximum(np.diff(MT) / A, 1e-300)
            out[i, j] = np.interp(lnxg, np.log(xc), np.log(ST))

    return out


class _TabulatedXi(object):
    """`ccl.correlation_3d(cosmo, r, a)`, computed once per scale factor on a log grid in r and interpolated linearly in
    log r (relative error ~1e-6). The grid covers the profiles' integration range (`r_min_int` = 1e-6 Mpc by default), since a
    radius outside it is computed directly, and every such call costs a full `correlation_3d` (~0.5 s). Same call signature
    as `xi_mm`."""


    def __init__(self, cosmo, r_min = 1e-7, r_max = 1e4, n = 5000):
        self.cosmo, self.lnr, self.tabs = cosmo, np.linspace(np.log(r_min), np.log(r_max), n), {}


    def __call__(self, r, a):
        if a not in self.tabs: self.tabs[a] = ccl.correlation_3d(self.cosmo, r = np.exp(self.lnr), a = a)
        r   = np.asarray(r, dtype = float)
        lnr = np.log(r)
        out = np.asarray(np.interp(lnr, self.lnr, self.tabs[a])) #(an array also for a scalar r, so `far` can index it)
        far = (lnr < self.lnr[0]) | (lnr > self.lnr[-1])

        if np.any(far): out[far] = ccl.correlation_3d(self.cosmo, r = r[far], a = a)
        return out


@contextmanager
def _shared_xi(profiles, xi):
    """Within the context, every (sub-)profile of `profiles` with `xi_mm = None` uses the callable `xi` for the matter
    correlation function of its two-halo term (rather than calling `ccl.correlation_3d` on every evaluation)."""

    seen, changed = set(), []

    def walk(p):
        #Every (sub-)profile below p, once
        if isinstance(p, (list, tuple, dict)):
            for v in (p.values() if isinstance(p, dict) else p): walk(v)
            return

        if id(p) in seen or not isinstance(p, ccl.halos.HaloProfile): return
        seen.add(id(p))
        if getattr(p, 'xi_mm', 0) is None: p.xi_mm = xi; changed.append(p)
        for v in vars(p).values(): walk(v)

    for p in profiles: walk(p)

    try:
        yield
    finally:
        for p in changed: p.xi_mm = None


def _deposit_chunks(pix, NSIDE, max_offset, cubic, min_size = 250_000):
    """
    Splits the moved pixels `pix` (increasing, RING order) into the chunks that BaryonifyShell deposits in place, the even
    chunks and then the odd ones in parallel. A pixel moved by up to `max_offset` (unit-vector norm) deposits within `reach`
    rings of its own: rings are at least 2/(3 NSIDE) apart, and the deposit spans 2 (bilinear) or 4 (`cubic`) rings about
    the new position. Every chunk then holds at least 4 NSIDE (2 reach + 2) pixels (np.array_split halves `size` at worst),
    so chunks k and k + 2 are more than 2 reach rings apart and never deposit into the same pixel.
    """

    reach = int(np.ceil(1.5 * NSIDE * np.arcsin(min(max_offset, 1.0)))) + (2 if cubic else 1)
    size  = max(min_size, 64 * NSIDE, 8 * NSIDE * (2 * reach + 2))
    return np.array_split(pix, max(1, int(np.ceil(pix.size / size))))


def _vec2lonlat(vec):
    """
    `hp.vec2ang(vec, lonlat = True)` for an (N, 3) array of vectors, with the same arithmetic, except that
    arctan2 gets contiguous copies of the components. With healpy's strided column views, numpy (1.26) skips
    its vectorised arctan2 for scalar libm (which differs in the last bit) whenever the output array happens to
    be allocated right after the input, so the longitudes could change from run to run with the memory layout.
    """

    dnorm         = np.sqrt(np.sum(np.square(vec), axis = 1))
    theta         = np.arccos(vec[:, 2] / dnorm)
    phi           = np.arctan2(np.ascontiguousarray(vec[:, 1]), np.ascontiguousarray(vec[:, 0]))
    phi[phi < 0] += 2 * np.pi
    return np.degrees(phi), 90.0 - np.degrees(theta)


def _core_radii(lnMg, zg, lnxg, tab_dmo, tab_1h, bcol, lnM, zc, xmax, xmin = 0.3):
    """
    The core radius of each halo, in R200c: where the DMO model's projected one-halo density falls below its projected
    two-halo excess, Sigma_DMO - Sigma_1h - bcol (comoving surface densities; bcol the shell's mean column), on each (log M, z)
    node of the correction tables (log tables tab_dmo, tab_1h on log x = lnxg; the first crossing at x >= xmin), read
    bilinearly at the halos' (lnM, zc). Where the one-halo density exceeds the two-halo excess out to the cutout (eg. a model
    with no two-halo term), the core extends to xmax.
    """

    xc = np.full((lnMg.size, zg.size), float(xmax))

    for i in range(lnMg.size):
        for j in range(zg.size):
            one = np.exp(tab_1h[i, j])
            ex2 = np.exp(tab_dmo[i, j]) - one - bcol
            d   = np.log(one) - np.log(np.maximum(ex2, 1e-300))
            k   = np.flatnonzero((lnxg[:-1] >= np.log(xmin)) & (d[:-1] > 0) & (d[1:] <= 0))
            if k.size:
                k = k[0]
                xc[i, j] = np.exp(np.interp(0.0, [d[k + 1], d[k]], [lnxg[k + 1], lnxg[k]]))

    xc = np.minimum(xc, xmax)
    fi = np.clip((lnM - lnMg[0]) / max(lnMg[1] - lnMg[0], 1e-300), 0, lnMg.size - 1 - 1e-9)
    fj = np.clip((zc - zg[0]) / max(zg[1] - zg[0], 1e-300), 0, zg.size - 1 - 1e-9)
    i0, j0 = fi.astype(np.int64), fj.astype(np.int64)
    wi, wj = fi - i0, fj - j0
    i1, j1 = np.minimum(i0 + 1, lnMg.size - 1), np.minimum(j0 + 1, zg.size - 1)
    return (1 - wi) * ((1 - wj) * xc[i0, j0] + wj * xc[i0, j1]) + wi * ((1 - wj) * xc[i1, j0] + wj * xc[i1, j1])


@functools.lru_cache(maxsize = 8)
def _ring_tables(NSIDE):
    """The HEALPix ring tables of the interpolation (hp_ring_tables), once per NSIDE."""

    return hp_ring_tables(NSIDE)
