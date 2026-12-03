
import numpy as np
import pyccl as ccl
import healpy as hp
from numba import njit
import warnings
from contextlib import contextmanager

from scipy import interpolate
from tqdm import tqdm
from ..utils.Tabulate import _get_parameter
from ..utils.misc import _default_mass_def, _runner_cosmology, _check_p_keys, _halo_radius
from ._chunks import (_add_at, _row_adder, _zeros, _all_close_to_zero, _nonzero, 
                      _sum, _n_threads, _chunk_bounds, _run_chunks, _evaluate_pairs)

__all__ = ['DefaultRunner', 'BaryonifyShell', 'PaintProfilesShell', 'PaintProfilesAnisShell',
           'regrid_pixels_hpix']


_POLAR_MAX_SIZE = 4   #Halos with R200c below this many pixels get the model correction's polar quadrature
_RING_DU        = 0.5 #Its rings: log-spaced (dln r = _RING_DLN) from 1e-3 R200c until this many pixels apart, then uniform
_RING_DLN       = 0.1
_PAIR_MARGIN    = 1.0 #The correction's pairs extend this many pixels beyond the cutout (a pixel crossing its edge is within it)
_TABLE_NX       = 256 #Profile tables of the correction: radii (log, 1e-3 to epsilon_max R200c), masses, redshifts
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
    
    model : object, optional
        An object that generates profiles or displacements. For example, see `Baryonification2D` or `Pressure`
    
    use_ellipticity : bool, optional
        A flag indicating whether to use ellipticity in calculations. Default is False. 
        If set to True, a NotImplementedError is raised, as this mode has not yet been 
        implemented for curved, full-sky baryonification.
    
    mass_def : object, optional
        An instance of a mass definition object from the CCL (Core Cosmology Library), specifying 
        the mass definition to be used. Default is None, in which case the mass definition of `model` is used (or 200c, if `model` has none).
    
    verbose : bool, optional
        A flag to enable verbose output for logging or debugging purposes. Default is True.

    n_jobs : int, optional
        Number of threads used to process the halos. Default is 1 (serial). Use -1 for all available
        cores (-2 for all but one, and so on). The output does not depend on `n_jobs`: halos are processed
        in fixed chunks and their contributions are always added to the map in catalog order.

    Attributes
    ----------
    HaloLightConeCatalog : object
        The halo lightcone catalog instance.
    
    LightconeShell : object
        The lightcone shell instance.
    
    cosmo : object
        The cosmology object extracted from `HaloLightConeCatalog`.
    
    model : object
        The model used for baryonification or profile painting.
    
    epsilon_max : float
        The maximum radius, in halo radius units, of cutouts around halos.
    
    mass_def : object
        The mass definition object.
    
    verbose : bool, optional
        Whether verbose output is enabled. Defaults to True.
    
    include_pixel_size : bool, optional
        Only used when painting, not baryonifying.
        If True, then the returned map is multiplied by the area/volume of the pixel.
        Thus, painting with a density profile results in a Mass map.
        Defaults to False.

        Note that the pixel area is computed as `pixarea * D_A**2` with the *physical*
        angular diameter distance, so this only gives the right answer for a profile
        that has already been converted to physical units with
        `ComovingToPhysical(..., factor = -3)`. Painting a raw comoving surface density
        with this flag leaves the map a factor of `a**2` off.

    use_ellipticity : bool, optional
        Whether to use ellipticity in calculations. Defaults to False.
    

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


    #Largest number of (halo, pixel) pairs handled in one chunk. Bounds the memory of a chunk (~100 bytes
    #per pair), while keeping the per-chunk overheads (one pix2vec and one model call) negligible.
    _max_pairs_per_chunk = 1_000_000


    def _n_threads(self):
        """Number of threads to use, following the joblib convention for negative `n_jobs`."""

        return _n_threads(self.n_jobs)


    def _halo_table(self, cosmo, D_a, keys):
        """
        Quantities of every halo in the catalog, computed once rather than inside the loop over halos:
        mass `M`, scale factor `a`, angular diameter distance `D` (physical Mpc), unit vector `vec`,
        angular cutout radius `radius`, and the extra (tabulated) properties `other`.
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
                'radius' : R * self.epsilon_max / D,
                'other'  : {key : np.asarray(cat[key]) for key in keys}}


    def _halo_chunks(self, H, NSIDE):
        """
        Splits the catalog, in order, into chunks of consecutive halos with at most ~`_max_pairs_per_chunk`
        (halo, pixel) pairs each (estimated from the cutout areas), and with enough chunks to balance the
        threads. The chunking does not change the output.
        """

        n_pix = np.pi * H['radius']**2 / hp.nside2pixarea(NSIDE) + 4
        return _chunk_bounds(n_pix, self._max_pairs_per_chunk, self._n_threads())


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
        pixels in its cutout uses the 4 pixels nearest to its center instead.
        """

        pix = []

        for j in halos:
            p = hp.query_disc(NSIDE, H['vec'][j], H['radius'][j], inclusive = False, nest = False)

            if p.size < min_pixels:
                p = hp.get_interp_weights(NSIDE, H['ra'][j], H['dec'][j], lonlat = True)[0]
            pix.append(p)

        sizes = [p.size for p in pix]
        pix   = np.concatenate(pix).astype(np.int64) if len(pix) > 0 else np.zeros(0, dtype = np.int64)
        return pix, np.repeat(np.arange(len(halos)), sizes)


    def _chunk_geometry(self, halos, hid, pix, H, NSIDE, full = False):
        """
        For every (halo, pixel) pair: the distance between pixel and halo (physical Mpc, at the halo's
        distance; we assume flat cosmologies, where D_a is the right distance to use here). If `full`, also
        the pixel's unit vector (x, y, z), its position and its separation vector from the halo.
        """

        x, y, z          = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]
        r_sep, pos, diff = _pair_geometry(x, y, z, hid, np.ascontiguousarray(H['vec'][halos]), H['D'][halos], full)
        return ((x, y, z), pos, diff, r_sep) if full else r_sep


    def _evaluate(self, model, method, cosmo, r, hid, halos, H):
        """
        `model.<method>` (`'displacement'` or `'projected'`) for every (halo, pixel) pair of a chunk, where
        `r` are the comoving radii of the pairs and `hid` their chunk-local halo index. Uses the model's
        batched readout if it has one (eg. `Baryonification2D`, `TabulatedProfile`), and otherwise calls the
        model once per halo, as before.
        """

        keys = _check_p_keys(model)
        return _evaluate_pairs(model, method, cosmo, r, hid, H['M'][halos], H['a'][halos],
                               {k : H['other'][k][halos] for k in keys})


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
    subpixel_tracers : bool, optional
        If True, pixels near halo centers are represented by sub-pixel tracers, following Sec. 4.4 of Kovac et al.
        2026: the pixel containing a halo center is split into 16 tracers (its HEALPix children at 4 NSIDE), its 8
        neighbours into 4 tracers (children at 2 NSIDE), and all other pixels stay single tracers at their centers.
        Each pixel's mass is split among its tracers following the projected profile of its halo (the most massive
        halo whose center is in, or next to, the pixel; see `tracer_levels` for other subdivisions), every tracer is
        displaced by the displacement at its own
        position, and the tracers are deposited bilinearly. Unlike the paper, which deposits onto the map's pixels,
        each tracer is deposited bilinearly onto its own (finer) HEALPix grid and these fine pixels are summed into
        their parent pixels of the map. This approximates the overlap of each displaced sub-pixel cell with the map's
        pixels, so that the deposit keeps the sub-pixel information, and undisplaced tracers stay exactly in their
        pixel (a bilinear deposit onto the map's pixels from the off-center tracer positions would smooth the map
        even without any displacement). Default is False.
    tracer_levels : tuple of int, optional
        Subdivision level of each ring of pixels around a halo center, from the center outwards: ring 0 is the pixel
        with the halo center, and ring k the pixels k HEALPix neighbour steps away. A pixel at level L is split into
        4^L tracers (its children at 2^L NSIDE). The levels must be non-increasing. Default (2, 1) is the Kovac+26
        scheme (16 tracers in the center pixel, 4 in its neighbours); eg. (3, 2) is deeper, (2, 1, 1) wider.
        Where rings of different halos overlap, the pixel takes the highest level, and the most massive of its halos.
    model_correction : bool, optional
        If True, the discretization error of the whole-pixel transport is removed halo by halo, using the halo's model
        profiles, whose exact transport is known: the projected DMO profile moved by the 2D displacement is the
        projected DMB profile. With P the model's pixel masses (map units), b the map's mean per pixel (the uniform
        background), W_v[F] the whole-pixel transport of a pixel field F by offsets v (the map's bilinear deposit), o_h
        a halo's displacement and o the total offset of each pixel, the corrected map is

            W_o[map] + sum_h C_h - (W_o[b] - b),
            C_h = P_DMB - b - W_{o_h}[P_DMO - b] + X_h,

        over the pixels of each halo's cutout. The own term C_h replaces
        the whole-pixel transport of the halo's model by its exact one. The uniform background's whole-pixel transport is
        removed once, with the total offsets, rather than once per halo: it is not linear in the offset (its numerical
        diffusion goes as |o|), so the per-halo terms would overcount it where offsets of overlapping halos cancel.
        The cross term X_h is the error of moving the halo's compact one-halo profile by the OTHER halos' displacement,
        u = o - o_h: with Q the one-halo profile exactly transported by the halo's own displacement, the map receives
        [Q translated by u and compressed by div u] - Q (with the halo's one-halo mass kept), minus [W_o - W_{o_h}] of
        the one-halo pixel masses (what the map's transport did to them). Halos that merely overlap on the sky, far
        along the line of sight, must not move each other's cores as close companions would, so u is weighted by the
        halo's own share of each pixel's mass, w = P1 / (P1 + b) (P1 its one-halo model mass at the pixel centre):
        u = w u_3D + (1 - w) u_2D, where u_3D sums only the displacements of the halos near it in 3D (comoving
        separation below their cutout radius) and u_2D those of all the halos whose cutouts cover the pixel. The halo's
        own mass follows 3D, the background column the 2D transport; the weighting adapts to halo mass and to the shell
        thickness (through b).
        Pixel masses of halos smaller than 4 pixels (R200c) are exact integrals over rings about the halo: each ring (radii
        log-spaced in the core, then half a pixel apart) carries its exact mass from the tabulated enclosed masses, times the
        fraction of its circle inside the pixel, computed exactly in the halo's gnomonic plane; the translation by u is the
        same sum over the pixel shifted by -u, minus that over the pixel. This resolves the transport within the pixel
        holding such a halo at any resolution. Larger halos use 4^`correction_level` sub-pixel samples within
        `correction_epsilon` R200c, and the pixel-centre value beyond.
        The model must be a `Baryonification2D`, with a DMO profile that has a one-halo `DarkMatter` component (for
        the cross term), and the shell edges are needed (to convert model masses to map units with the shell's mean
        density). Not combined with `subpixel_tracers`. Default False.
    correction_epsilon : float, optional
        Radius, in R200c (comoving), within which the model's pixel masses of halos of at least 4 pixels use sub-pixel
        samples. The correction itself covers each halo's whole cutout. Default 1.5.
    correction_level : int, optional
        The sub-pixel samples are the 4^level children of each pixel. Default 3 (64 samples).
    tracer_profile : object, optional
        The profile whose `projected(cosmo, r, M, a)` splits each pixel's mass among its tracers (eg. the
        `Schneider25.DarkMatter` truncated NFW, with `proj_cutoff` set to half the shell thickness). It is
        tabulated at the shell's redshift on a grid of halo masses. If None, the mass is split equally.

    Methods
    -------
    process()
        Processes the lightcone shell by applying baryonification and returns the modified HEALPix map.
    """


    def __init__(self, HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity = False,
                 mass_def = None, include_pixel_size = False, verbose = True, n_jobs = 1,
                 *, subpixel_tracers = False, tracer_profile = None,
                 tracer_levels = (2, 1), model_correction = False, correction_epsilon = 1.5, correction_level = 3):
        super().__init__(HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity,
                         mass_def, include_pixel_size, verbose, n_jobs)
        self.subpixel_tracers = subpixel_tracers
        self.tracer_profile   = tracer_profile
        self.tracer_levels    = tuple(int(L) for L in tracer_levels)

        self.model_correction   = model_correction
        self.correction_epsilon = float(correction_epsilon)
        self.correction_level   = int(correction_level)

        if model_correction:
            if subpixel_tracers:
                raise ValueError("model_correction corrects the whole-pixel transport; it cannot be combined with subpixel_tracers.")

            if getattr(LightconeShell, 'z_min', None) is None:
                raise ValueError("model_correction needs the shell edges (to convert model masses to map units). Pass z_min and z_max to the LightconeShell.")

            if not (hasattr(model, 'DMO') and hasattr(model, 'DMB')):
                raise ValueError("model_correction needs a Baryonification2D model (with DMO and DMB profiles).")

            if not hasattr(model.DMO, 'DarkMatter'):
                raise ValueError("model_correction needs a DMO profile with a one-halo `DarkMatter` component (eg. Schneider25.DarkMatterOnly), for its cross term.")

        L = self.tracer_levels

        if (len(L) == 0) or (L[0] < 1) or any(l < 0 for l in L) or any(a < b for a, b in zip(L[:-1], L[1:])):
            raise ValueError(f"tracer_levels must be non-increasing, non-negative integers starting at >= 1, but got {tracer_levels}.")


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
        
        Notes
        -----
        - This method assumes flat cosmologies for distance calculations.
        - A `ParamTabulatedProfile` model is required if any property keys (eg. `cdelta`) are used in the model.
        - The method performs a quick check to ensure mass conservation by comparing the sum of the 
          new map with the original map.
        """

        cosmo     = _runner_cosmology(self.cosmo)
        orig_map  = self.LightconeShell.map
        NSIDE     = self.LightconeShell.NSIDE
        n_threads = self._n_threads()


        #If somehow the map is just zeros, then we don't need to
        #do anything and can just return the map back. I don't know
        #why you'd pass a zero-map though....
        if _all_close_to_zero(orig_map): #np.allclose(orig_map, 0), stopping at the first non-zero pixel
            return orig_map


        #There is nothing to displace when the catalog is empty. In particular, do not build a
        #redshift interpolator from an empty array.
        if self.HaloLightConeCatalog.cat.size == 0:
            return orig_map


        #Build interpolator between redshift and ang-diam-dist. Assume we never use z > 30
        z_m = np.max(self.HaloLightConeCatalog.cat['z'])
        z_t = np.linspace(0, z_m + 0.1, 1000)
        D_a = interpolate.CubicSpline(z_t, ccl.angular_diameter_distance(cosmo, 1/(1 + z_t)))

        assert np.max(self.HaloLightConeCatalog.cat['z']) <= 30, f"We assume max(z) = 30, but your catalog has max(z) = {np.max(self.HaloLightConeCatalog.cat['z'])}"
        keys = _check_p_keys(self.model) #Names of extra (tabulated) model parameters
        H    = self._halo_table(cosmo, D_a, keys)


        #Halos are projected as if at the center of the shell. Check the projection depth matches the shell
        self._check_projection_depth(cosmo)


        #Model correction of the whole-pixel discretization error: profile tables, map units per Msun, halo radii
        if self.model_correction:
            c_grids        = self._correction_tables(cosmo, H)
            c_zc           = 1/H['a'] - 1                                                           #second table coordinate
            chi_lo, chi_hi = self._shell_edges(cosmo)

            rho_m  = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
            q_unit = _sum(orig_map, n_threads) / (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3)) #Map units per Msun
            c_R    = _halo_radius(self.mass_def, cosmo, H['M'], H['a']) / H['a']               #Comoving R200c
            c_chi  = H['D'] / H['a']                                                           #Comoving distance
            c_area = 4*np.pi / orig_map.size                                                   #Pixel solid angle
            c_lvl  = self.correction_level
            c_bkg  = _sum(orig_map, n_threads) / orig_map.size                                 #Uniform background per pixel (map mean)

            #3D neighbours k of each halo j (comoving separation < k's cutout radius), CSR by j, for the cross term
            los_ptr, los_k = _los_neighbours(c_chi[:, None] * H['vec'], H['radius'] * c_chi)


        #Sub-pixel tracers near halo centers (pixels with count > 0 are represented by their tracers)
        if self.subpixel_tracers:
            t_start, t_count, t_parent, t_vec, t_mass = self._tracers(cosmo, H, NSIDE, orig_map)
        else:
            t_count = None

        def offsets(halos, hid, x, y, z):
            #Displacements of points with unit vectors (x, y, z), each paired with the chunk-local halo `hid`
            r_sep, pos, diff = _pair_geometry(x, y, z, hid, np.ascontiguousarray(H['vec'][halos]), H['D'][halos], True)
            a = H['a'][halos][hid]

            #Compute the displacement needed. Convert input distance from physical --> comoving.
            #Then convert the output from comoving --> physical since "pos" is in physical distance
            disp = self._evaluate(self.model, 'displacement', cosmo, r_sep/a, hid, halos, H) * a

            #Now convert the 3D offset (disp along diff/r_sep, set to 0 if it is weird) into a shift in the
            #unit vector of the pixel: the unit vector of the new position minus the original unit vector
            return _unit_vector_shift(x, y, z, pos, diff, r_sep, np.asarray(disp, dtype = float))

        def chunk_offsets(halos):
            #If there are less than 4 pixels in a cutout, use the 4 nearest pixels
            pix, hid   = self._chunk_pixels(halos, H, NSIDE, min_pixels = 4)
            tid, t_off = np.zeros(0, dtype = np.int64), np.zeros((0, 3))

            if t_count is not None:
                #Pairs with a split pixel are replaced by one pair per tracer of that pixel
                split    = t_count[pix] > 0
                n        = t_count[pix[split]]
                first    = np.repeat(t_start[pix[split]], n)
                tid      = first + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
                t_hid    = np.repeat(hid[split], n)
                pix, hid = pix[~split], hid[~split]

                if tid.size > 0:
                    t_off = offsets(halos, t_hid, *[np.ascontiguousarray(t_vec[tid, i]) for i in range(3)])

            x, y, z = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]
            return pix, offsets(halos, hid, x, y, z), tid, t_off


        #Accumulate the offsets in the UNIT VECTORS of the hpixels, halo by halo in catalog order. With threads,
        #the map-sized arrays are zeroed by all threads (rather than paged in one pixel at a time by the
        #accumulation), and each thread adds the offsets of one range of pixels, in the same order as a serial loop.
        pix_offsets = _zeros([orig_map.size, 3], n_threads)
        t_offsets   = _zeros([t_count.sum() if t_count is not None else 0, 3], n_threads)

        with _row_adder(n_threads) as add:
            for pix, offset, tid, t_off in self._run_chunks(chunk_offsets, self._halo_chunks(H, NSIDE), 'Baryonifying matter'):
                add(pix_offsets, pix, offset)
                if tid.size > 0: add(t_offsets, tid, t_off)


        #Model correction (second pass). For each (halo, pixel) pair: add the exactly transported model halo (its
        #pixel-averaged DMO -> DMB profile) and remove the whole-pixel transport of its pixel-averaged DMO profile by
        #this halo's displacement (the same bilinear deposit as used for the map). The halo's own displacement is used
        #(not the pixel's total one) since the model profiles include the background and 2-halo term, whose exact
        #transport is only known under the halo's own displacement.
        correction = None

        if self.model_correction:
            lnMg, zg, lnxg, tabs = c_grids

            #Enclosed (excess) mass of each table, M_k(< x) = int (Sigma_k - b) 2 pi x dx in units of R200c^2 (b: the DMO
            #table's value at the largest x for tables 0, 1; none for the one-halo tables), for exact ring masses in the polar
            #quadrature (whatever the ring width, eg. across the thin pile-up the cut displacement makes at the cutout)
            c_cum = []

            for k in range(len(tabs)):
                S  = np.exp(tabs[k]) - (np.exp(tabs[0][..., -1:]) if k < 2 else 0.0)
                Sx = S * np.exp(2 * lnxg)
                c  = np.concatenate([S[..., :1] * np.pi * np.exp(2 * lnxg[0]),
                                     S[..., :1] * np.pi * np.exp(2 * lnxg[0]) + np.cumsum(np.pi * (Sx[..., 1:] + Sx[..., :-1]) * np.diff(lnxg), axis = -1)], axis = -1)
                c_cum.append(c[..., 1:] if c.shape[-1] > lnxg.size else c)

            c_cum_arr = np.ascontiguousarray(np.stack(c_cum))

            def pixel_average(pix, hidx, lvl, k, shift = None):
                #Pixel average of table k over the 4^lvl children of each pixel (lvl = 0: the pixel centre), optionally of
                #the profile translated by `shift` (unit-vector offsets, per pixel)
                n_ch  = 4**lvl
                child = (hp.ring2nest(NSIDE, pix)[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                cv    = np.stack(hp.pix2vec(NSIDE * 2**lvl, child, nest = True), axis = 1)
                hs    = np.repeat(hidx, n_ch)

                if shift is None:
                    cosg = np.einsum('ij,ij->i', cv, H['vec'][hs])
                else:
                    cv   = cv - np.repeat(shift, n_ch, axis = 0)
                    cosg = np.einsum('ij,ij->i', cv, H['vec'][hs]) / np.sqrt(np.einsum('ij,ij->i', cv, cv))

                xs   = np.arccos(np.clip(cosg, -1, 1)) * c_chi[hs] / c_R[hs]
                pts  = [np.log(H['M'][hs]), c_zc[hs], np.log(np.clip(xs, 1e-3, None))]
                unit = c_area * c_chi[hidx]**2 * q_unit
                return np.exp(self._trilinear(tabs[k], (lnMg, zg, lnxg), pts)).reshape(pix.size, n_ch).mean(axis = 1) * unit

            c_pixsize = np.sqrt(c_area)

            def polar_quadrature(pix, hidx, upair):
                #Exact pixel masses of the model profiles of halos smaller than _POLAR_MAX_SIZE pixels (`_polar_masses`): each
                #halo's profiles are split into rings (radii log-spaced, dln r = 0.1, from 1e-3 R200c until a quarter pixel
                #apart, then uniform) with exact masses from the enclosed-mass tables c_cum, and a ring gives a pixel its mass
                #times the fraction of its circle inside the pixel, computed exactly in the halo's gnomonic plane (the circle
                #of angular radius r has radius tan r there, and the pixel is the quadrilateral of its corners). Tables 0, 1
                #(DMO, transported DMO) are integrated as their excess over the halo's background b (their value at the
                #largest radius), b c_area being added exactly per pixel. Also tables 2, 3 (one-halo, transported one-halo),
                #and the translation of table 3 by each pixel's u' (`upair`, unit-vector offsets of each pair): the same sum
                #over the pixel shifted by -u', minus that over the pixel (Qu - Q0). Returns a dict of per-pair masses (map units).
                uh, inv_h = np.unique(hidx, return_inverse = True)
                order     = np.lexsort((pix, inv_h))
                sp, sh    = pix[order], inv_h[order]
                starts    = np.searchsorted(sh, np.arange(uh.size + 1))

                v   = H['vec'][uh]
                ref = np.where(np.abs(v[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
                e1  = np.cross(v, ref); e1 /= np.linalg.norm(e1, axis = 1)[:, None]; e2 = np.cross(v, e1)

                #Pixel corners and offsets in each halo's gnomonic plane
                upx, inv = np.unique(sp, return_inverse = True)                     #corners once per pixel (shared by the halos)
                crn      = np.asarray(hp.boundaries(NSIDE, upx, step = 1))
                crn      = (crn[None] if crn.ndim == 2 else crn).transpose(0, 2, 1)[inv]
                cv       = np.einsum('nkj,nj->nk', crn, v[sh])
                PX       = np.einsum('nkj,nj->nk', crn, e1[sh]) / cv
                PY       = np.einsum('nkj,nj->nk', crn, e2[sh]) / cv
                pcv      = np.einsum('nj,nj->n', np.stack(hp.pix2vec(NSIDE, sp), axis = 1), v[sh])

                us = upair[order]
                DX = np.einsum('nj,nj->n', us, e1[sh]) / pcv
                DY = np.einsum('nj,nj->n', us, e2[sh]) / pcv

                rmax = np.zeros(uh.size); np.maximum.at(rmax, sh, np.arctan(np.hypot(PX, PY).max(axis = 1) + np.hypot(DX, DY)))
                raw  = np.zeros((5, pix.size))
                _polar_masses(_RING_DU * c_pixsize, _RING_DLN, c_R[uh] / c_chi[uh], rmax + _RING_DU * c_pixsize, c_cum_arr, lnMg, zg, lnxg,
                              np.log(H['M'][uh]), c_zc[uh], c_chi[uh] / c_R[uh], c_R[uh]**2, starts, np.ascontiguousarray(PX),
                              np.ascontiguousarray(PY), np.ascontiguousarray(DX), np.ascontiguousarray(DY), raw)

                raw[:, order] = raw.copy()
                bk            = np.exp(self._trilinear(tabs[0], (lnMg, zg, lnxg), [np.log(H['M'][uh]), c_zc[uh], np.full(uh.size, lnxg[-1])]))
                bk            = bk[inv_h] * c_area * c_chi[hidx]**2
                return dict(P0 = (raw[0] + bk) * q_unit, Pb = (raw[1] + bk) * q_unit, P1 = raw[2] * q_unit, Q0 = raw[3] * q_unit, dQu = raw[4] * q_unit)

            #The correction's pairs extend 1.5 pixels beyond the cutout: the displacement applied at its edge (small but
            #not zero) moves mass across it, which the exactly transported profile places just outside. There the halo's
            #own offset is zero, as in the applied transport.
            H_corr = dict(H); H_corr['radius'] = H['radius'] + _PAIR_MARGIN * c_pixsize

            def chunk_correction(halos):
                pix, hid = self._chunk_pixels(halos, H_corr, NSIDE, min_pixels = 4)
                if pix.size == 0: return np.zeros(0, dtype = np.int64), np.zeros(0)
                x, y, z = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]

                hidx  = np.asarray(halos)[hid]
                ang   = np.arccos(np.clip(x*H['vec'][hidx, 0] + y*H['vec'][hidx, 1] + z*H['vec'][hidx, 2], -1, 1))
                incut = ang < H['radius'][hidx]                                     #pairs of the applied transport
                own   = offsets(halos, hid, x, y, z) * incut[:, None]

                #Sub-pixel sampling level of each pair: correction_level within correction_epsilon R200c, else the centre.
                #Halos smaller than _POLAR_MAX_SIZE pixels: all their pixel masses from the polar quadrature (own and
                #cross terms alike); the others from the sub-pixel samples
                lv     = np.where(ang * c_chi[hidx] < self.correction_epsilon * c_R[hidx], c_lvl, 0)
                polar  = c_R[hidx] / c_chi[hidx] < _POLAR_MAX_SIZE * c_pixsize
                groups = [(np.where((lv == L) & ~polar)[0], int(L)) for L in np.unique(lv)]
                P0, Pb = np.zeros(pix.size), np.zeros(pix.size)

                for sel, lvl in groups:
                    if sel.size == 0: continue
                    P0[sel] = pixel_average(pix[sel], hidx[sel], lvl, 0)
                    Pb[sel] = pixel_average(pix[sel], hidx[sel], lvl, 1)

                psel = np.where(polar)[0]

                #u of each pair, the other halos' offset (for the cross term's translation): that of all the halos covering
                #the pixel (u2d), or only of those near this one in 3D (u3d), weighted by the halo's own share of the
                #pixel's mass (its own mass follows 3D, the background column the 2D transport)
                tot = pix_offsets[pix]
                u2d = tot - own
                u3d = np.zeros((pix.size, 3))
                cnt = los_ptr[hidx + 1] - los_ptr[hidx]

                if cnt.sum() > 0:
                    rp     = np.repeat(np.arange(pix.size), cnt)
                    st     = np.repeat(los_ptr[hidx] - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())
                    ks     = los_k[st]
                    ak     = np.arccos(np.clip(x[rp]*H['vec'][ks, 0] + y[rp]*H['vec'][ks, 1] + z[rp]*H['vec'][ks, 2], -1, 1))
                    inc    = ak < H['radius'][ks]
                    rp, ks = rp[inc], ks[inc]

                    if rp.size:
                        uk, ik = np.unique(ks, return_inverse = True)
                        np.add.at(u3d, rp, offsets(uk, ik, x[rp], y[rp], z[rp]))

                p1c = np.empty(pix.size)
                _table_at_centres(tabs[2], lnMg, zg, lnxg, H['vec'], np.log(H['M']), c_zc, c_chi / c_R, c_area * c_chi**2 * q_unit,
                                  hidx, x, y, z, p1c)

                w = (p1c / (p1c + c_bkg))[:, None]
                u = w * u3d + (1 - w) * u2d

                if psel.size > 0:
                    pq = polar_quadrature(pix[psel], hidx[psel], u[psel])
                    P0[psel], Pb[psel] = pq['P0'], pq['Pb']

                #Whole-pixel transport of P0 by this halo's offset (pixels with no offset stay in place, as for the map)
                moved      = np.any(own != 0, axis = 1)
                na         = np.stack(_vec2lonlat(np.stack([x, y, z], axis = 1) + own), axis = 1)
                cp, cw     = hp.get_interp_weights(NSIDE, na[:, 0], na[:, 1], lonlat = True)
                cp, cw     = cp.T.copy(), cw.T.copy()
                cp[~moved] = pix[~moved, None]; cw[~moved] = np.array([1.0, 0, 0, 0])

                dP    = Pb - P0
                c_idx = [pix, cp.ravel()]
                c_val = [P0 + dP, -(P0[:, None] * cw).ravel()]

                #Undo this halo's whole-pixel transport of the background, + (W_h[b] - b); it is applied once, with the
                #total offsets, after the chunks
                c_idx += [cp.ravel(), pix]; c_val += [(c_bkg * cw).ravel(), np.full(pix.size, -c_bkg)]

                #Cross term: [translation by u, compression by div u] of the transported one-halo mass, minus the
                #whole-pixel transport of the one-halo mass by the total offset (as the map) instead of the own one
                P1, Q0, Qu = np.zeros(pix.size), np.zeros(pix.size), np.zeros(pix.size)

                for sel, lvl in groups:
                    if sel.size == 0: continue
                    P1[sel] = pixel_average(pix[sel], hidx[sel], lvl, 2)
                    Q0[sel] = pixel_average(pix[sel], hidx[sel], lvl, 3)
                    Qu[sel] = pixel_average(pix[sel], hidx[sel], lvl, 3, shift = u[sel])

                if psel.size > 0:
                    P1[psel], Q0[psel], Qu[psel] = pq['P1'], pq['Q0'], pq['Q0'] + pq['dQu']
                moved_t      = np.any(tot != 0, axis = 1)
                nt           = np.stack(_vec2lonlat(np.stack([x, y, z], axis = 1) + tot), axis = 1)
                tp, tw       = hp.get_interp_weights(NSIDE, nt[:, 0], nt[:, 1], lonlat = True)
                tp, tw       = tp.T.copy(), tw.T.copy()
                tp[~moved_t] = pix[~moved_t, None]; tw[~moved_t] = np.array([1.0, 0, 0, 0])

                #Compression by u (continuity: -Q div u), which the translation by u does not include. div u from a
                #least-squares gradient of u over the 8 neighbours of the pixel within this halo's cutout
                q0h = np.zeros(halos.size if hasattr(halos, 'size') else len(halos)); np.maximum.at(q0h, hid, np.abs(Q0))
                divu = self._pair_divergence(NSIDE, pix, hidx, u, np.stack([x, y, z], axis = 1),
                                             rows = np.where(np.abs(Q0) > 1e-10 * q0h[hid])[0])      #where the one-halo mass is
                dQ = Qu - Q0 - Q0 * divu

                #Exact continuity conserves the halo's mass: remove the net of the truncated domain, in proportion to Q0
                dQ    -= (_per_group_sum(hid, dQ) / np.maximum(_per_group_sum(hid, Q0), 1e-300))[hid] * Q0
                c_idx += [pix, tp.ravel(), cp.ravel()]
                c_val += [dQ, -(P1[:, None] * tw).ravel(), (P1[:, None] * cw).ravel()]
                return np.concatenate(c_idx), np.concatenate(c_val)

            correction = _zeros(orig_map.size, n_threads)

            for c_idx, c_val in self._run_chunks(chunk_correction, self._halo_chunks(H, NSIDE), 'Model correction'):
                if c_idx.size > 0: _add_at(correction, c_idx, c_val)

            #The background's whole-pixel transport, once, with the total offsets: - (W_tot[b] - b)
            moved_all = np.where(np.any(pix_offsets != 0, axis = 1))[0]

            for s0 in range(0, moved_all.size, 2_000_000):
                mp     = moved_all[s0:s0 + 2_000_000]
                na     = np.stack(_vec2lonlat(np.stack(hp.pix2vec(NSIDE, mp), axis = 1) + pix_offsets[mp]), axis = 1)
                tp, tw = hp.get_interp_weights(NSIDE, na[:, 0], na[:, 1], lonlat = True)
                _add_at(correction, np.concatenate([tp.T.ravel(), mp]), np.concatenate([-(c_bkg * tw.T).ravel(), np.full(mp.size, c_bkg)]))


        #Only select regions with non-zero map-values. Zero value pixels don't matter.
        #Pixels split into tracers are handled separately below.
        p_pix = _nonzero(orig_map, n_threads) #np.where(orig_map != 0)[0], in threaded blocks
        if t_count is not None: p_pix = p_pix[t_count[p_pix] == 0]


        #Reassign each displaced pixel to the four pixels around its new position. Done in chunks of pixels
        #(threaded if n_jobs > 1) that are regridded in order, so the result does not depend on n_jobs.
        #Pixels that no halo displaced keep their value exactly, instead of being interpolated at their own
        #center, where healpy's weights are not exactly (1, 0, 0, 0): up to ~1e-10 of the value (most near the
        #poles, where angles from unit vectors lose precision) used to leak to the neighbouring pixels.
        def chunk_weights(pix):
            moved, offset, moved_values, fixed, fixed_values = _split_moved(pix, pix_offsets, orig_map)
            new_vec         = np.stack( hp.pix2vec(NSIDE, moved), axis = 1) + offset
            new_ang         = np.stack( _vec2lonlat(new_vec), axis = 1) #As hp.vec2ang(new_vec, lonlat = True)
            c_pix, c_weight = hp.get_interp_weights(NSIDE, new_ang[:, 0], new_ang[:, 1], lonlat = True)
            return moved_values, c_pix.T, c_weight.T, fixed, fixed_values

        new_map = _zeros(orig_map.size, n_threads)
        chunks  = np.array_split(p_pix, max(1, int(np.ceil(p_pix.size / 250_000))))

        for moved_values, c_pix, c_weight, fixed, fixed_values in self._run_chunks(chunk_weights, chunks):
            regrid_pixels_hpix(new_map, moved_values, c_pix, c_weight) #GIL-free kernels, so the threads keep working
            _add_at(new_map, fixed, fixed_values)


        #Split pixels: undisplaced tracers keep their mass in their pixel. Displaced tracers are deposited bilinearly
        #onto their own HEALPix grid (NSIDE * 2^L, L = 1 or 2), and each fine pixel is mapped to its parent pixel.
        if (t_count is not None) and (t_parent.size > 0):
            t_moved = np.any(t_offsets != 0, axis = 1)
            _add_at(new_map, t_parent[~t_moved], t_mass[~t_moved])
            t_level = np.rint(np.log2(t_count[t_parent]) / 2).astype(int) #count = 4^L

            def chunk_tracers(idx):
                out = []

                for L in sorted(set(self.tracer_levels) - {0}):
                    sel = idx[t_level[idx] == L]
                    if sel.size == 0: continue
                    ang             = np.stack(_vec2lonlat(t_vec[sel] + t_offsets[sel]), axis = 1)
                    c_pix, c_weight = hp.get_interp_weights(NSIDE * 2**L, ang[:, 0], ang[:, 1], lonlat = True)
                    coarse          = hp.nest2ring(NSIDE, hp.ring2nest(NSIDE * 2**L, c_pix) >> (2*L)) #Parent pixels of the map
                    out.append((t_mass[sel], coarse.T, c_weight.T))

                return out

            moved  = np.where(t_moved)[0]
            chunks = np.array_split(moved, max(1, int(np.ceil(moved.size / 250_000))))

            for out in self._run_chunks(chunk_tracers, chunks):
                for m, c_pix, c_weight in out: regrid_pixels_hpix(new_map, m, np.ascontiguousarray(c_pix), np.ascontiguousarray(c_weight))


        #Do a quick check that the sum is the same
        new_sum = _sum(new_map, n_threads)
        old_sum = _sum(orig_map, n_threads)
        assert np.isclose(new_sum, old_sum), "ERROR in pixel regridding, sum(new_map) [%0.14e] != sum(oldmap) [%0.14e]" % (new_sum, old_sum)


        #Model correction (its net mass is the model's DMB - DMO mass within the correction radii, ~0 for large radii)
        if self.model_correction:
            self.correction_net_mass = float(np.sum(correction))
            new_map += correction
        return new_map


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


    def _tracer_weights(self, cosmo, H, owner, vec, n_x = 256, n_M = 32):
        """
        Unnormalized mass weights of tracers at unit vectors `vec`, owned by the halos `owner`: the `tracer_profile`
        projected at the tracers' comoving separation from the halo center, tabulated in (log M, log r/R) at the
        shell redshift and interpolated bilinearly in log.
        """

        M   = H['M'][owner]
        a_s = 1/(1 + self.LightconeShell.redshift)
        R_h = _halo_radius(self.mass_def, cosmo, M, np.full(M.shape, a_s)) / a_s
        cos = np.clip(np.einsum('ij,ij->i', vec, H['vec'][owner]), -1, 1)
        x   = np.arccos(cos) * (H['D'][owner] / H['a'][owner]) / R_h #Comoving separation over comoving radius
        lnx = np.linspace(np.log(1e-3), np.log(max(self.epsilon_max, 1e-3*1.01)), n_x)
        lnM = np.log(M)

        lnMg  = np.linspace(lnM.min(), lnM.max(), n_M) if lnM.max() > lnM.min() else lnM.min() + np.zeros(2)
        Mg    = np.exp(lnMg)
        Rg    = _halo_radius(self.mass_def, cosmo, Mg, np.full(Mg.shape, a_s)) / a_s
        table = np.zeros([Mg.size, lnx.size])

        for i in range(Mg.size):
            S        = np.asarray(self.tracer_profile.projected(cosmo, np.exp(lnx) * Rg[i], Mg[i], a_s), dtype = float)
            S        = np.where(np.isfinite(S) & (S > 0), S, np.nan)
            table[i] = np.log(np.where(np.isnan(S), np.nanmin(S) if np.any(np.isfinite(S)) else 1, S))

        def index(v, grid):
            step = grid[1] - grid[0]
            t    = np.zeros(v.size) if step == 0 else np.clip((v - grid[0]) / step, 0, grid.size - 1 - 1e-9)
            i0   = t.astype(int)
            return i0, np.minimum(i0 + 1, grid.size - 1), t - i0

        m0, m1, fm = index(lnM, lnMg)
        x0, x1, fx = index(np.log(np.clip(x, 1e-3, None)), lnx)
        lnS = ((table[m0, x0] * (1 - fx) + table[m0, x1] * fx) * (1 - fm) +
               (table[m1, x0] * (1 - fx) + table[m1, x1] * fx) * fm)
        return np.exp(lnS)


    def _tracers(self, cosmo, H, NSIDE, orig_map):
        """
        The sub-pixel tracers (see `subpixel_tracers`). Returns `start` and `count`, the first tracer and the
        number of tracers of every pixel (count = 0 for pixels that are not split), and the tracers' parent
        pixels, unit vectors and masses. The tracers of a pixel are contiguous.
        """

        npix  = orig_map.size
        level = np.zeros(npix, dtype = np.int8)
        owner = np.full(npix, -1, dtype = np.int64)
        order = np.argsort(H['M'], kind = 'stable') #Ascending mass, so the most massive halo is written last
        cpix  = hp.ang2pix(NSIDE, H['ra'][order], H['dec'][order], lonlat = True)

        #Region k: the pixels within k neighbour steps of each halo's center pixel (one row per halo, padded with -1).
        #Assigned from the outermost region inwards, so that inner rings (higher levels) and, within a ring, more
        #massive halos (later rows) take precedence.
        regions = [cpix[:, None]]

        for k in range(1, len(self.tracer_levels)):
            prev = regions[-1]
            nbrs = hp.get_all_neighbours(NSIDE, np.where(prev >= 0, prev, 0).ravel()).T.reshape(prev.shape[0], -1)
            nbrs = np.where(np.repeat(prev >= 0, 8, axis = 1), nbrs, -1)
            cand = np.sort(np.concatenate([prev, nbrs], axis = 1), axis = 1)
            cand[:, 1:][cand[:, 1:] == cand[:, :-1]] = -1 #Remove duplicates within each row

            cand = -np.sort(-cand, axis = 1) #Valid pixels first
            regions.append(np.ascontiguousarray(cand[:, :int(np.max(np.sum(cand >= 0, axis = 1)))]))

        for k in reversed(range(len(self.tracer_levels))):
            flat = regions[k].ravel()
            rows = np.repeat(order, regions[k].shape[1])
            ok   = flat >= 0
            level[flat[ok]], owner[flat[ok]] = self.tracer_levels[k], rows[ok]

        del regions
        level[orig_map == 0]      = 0 #Empty pixels have nothing to split
        start, count              = np.full(npix, -1, dtype = np.int64), np.zeros(npix, dtype = np.int64)
        parent, vec, mass, n_done = [], [], [], 0

        for L in sorted(set(self.tracer_levels) - {0}):
            P = np.where(level == L)[0]
            if P.size == 0: continue
            n_child = 4**L
            child   = (hp.ring2nest(NSIDE, P)[:, None] * n_child + np.arange(n_child)[None, :]).ravel()
            v       = np.stack(hp.pix2vec(NSIDE * 2**L, child, nest = True), axis = 1)
            par     = np.repeat(P, n_child)

            if self.tracer_profile is None:
                w = np.full((P.size, n_child), 1 / n_child)
            else:
                w   = self._tracer_weights(cosmo, H, owner[par], v).reshape(P.size, n_child)
                w   = np.where(np.isfinite(w) & (w > 0), w, 0)
                tot = w.sum(axis = 1, keepdims = True)
                w   = np.where(tot > 0, w / np.where(tot > 0, tot, 1), 1 / n_child)

            start[P], count[P] = n_done + np.arange(P.size) * n_child, n_child
            parent.append(par); vec.append(v); mass.append((orig_map[P][:, None] * w).ravel())
            n_done += par.size

        if n_done == 0:
            return start, count, np.zeros(0, dtype = np.int64), np.zeros((0, 3)), np.zeros(0)
        return start, count, np.concatenate(parent), np.concatenate(vec), np.concatenate(mass)


    def _correction_tables(self, cosmo, H, n_x = None, n_M = None, n_z = None):
        """
        log of the projected DMO model profile (comoving surface density, Msun/Mpc^2) and of its exact transport by the
        runner's displacement, and the same for the one-halo DMO profile, on a grid of (log M, z, log x = log r/R200c),
        with r comoving. Returns the grids and the four tables. (The DMB profile itself is not needed: the transported
        tables are computed with the displacement the runner applies.)
        """

        n_x, n_M, n_z = n_x or _TABLE_NX, n_M or _TABLE_NM, n_z or _TABLE_NZ
        lnM           = np.log(H['M']); z = 1/H['a'] - 1
        lnMg          = np.linspace(lnM.min(), lnM.max(), n_M) if lnM.max() > lnM.min() else lnM.min() + np.zeros(2)
        zg            = np.linspace(z.min(), z.max(), n_z) if z.max() > z.min() else z.min() + np.zeros(2)
        lnxg          = np.linspace(np.log(1e-3), np.log(1.05 * max(self.correction_epsilon, self.epsilon_max)), n_x)
        tabs          = np.zeros([2, lnMg.size, zg.size, lnxg.size])

        #The two-halo term's correlation function depends only on z: tabulate it once per z node, not once per (M, z) node
        with _shared_xi([self.model.DMO], _TabulatedXi(cosmo)):
            for j, zz in enumerate(zg):
                a  = 1/(1 + zz)
                Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a

                for i in range(lnMg.size):
                    S             = np.asarray(self.model.DMO.projected(cosmo, np.exp(lnxg) * Rg[i], np.exp(lnMg[i]), a), dtype = float)
                    S             = np.where(np.isfinite(S) & (S > 0), S, np.nan)
                    tabs[0, i, j] = np.log(np.where(np.isnan(S), np.nanmin(S), S))

        #The displacement the runner applies (zero beyond the cutout, epsilon_max R200c), in units of R200c. The exact
        #transport of a profile is computed with it (`_transport_table`), so that it conserves mass like the map's
        #transport, rather than taken as the DMB profile (which differs from it near and beyond the cutout).
        self._c_disp = np.zeros([lnMg.size, zg.size, lnxg.size])

        for j, zz in enumerate(zg):
            a  = 1/(1 + zz)
            Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a

            for i in range(lnMg.size):
                d = np.asarray(self.model.displacement(np.exp(lnxg) * Rg[i], np.exp(lnMg[i]), a), dtype = float).reshape(-1) / Rg[i]
                self._c_disp[i, j] = np.where(np.exp(lnxg) < self.epsilon_max, np.nan_to_num(d), 0.0)

        tabs[1] = self._transport_table(lnxg, tabs[0])
        tabs[0] = self._transport_table(lnxg, tabs[0], moved = False)

        #One-halo DMO profile, and its exact transport by the halo's own displacement: f(x0(x)) Sigma_DMB(x)
        extra = np.zeros([2, lnMg.size, zg.size, lnxg.size])

        for j, zz in enumerate(zg):
            a  = 1/(1 + zz)
            Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a

            for i in range(lnMg.size):
                S              = np.asarray(self.model.DMO.DarkMatter.projected(cosmo, np.exp(lnxg) * Rg[i], np.exp(lnMg[i]), a), dtype = float)
                S              = np.where(np.isfinite(S) & (S > 0), S, np.nan)
                S              = np.where(np.isnan(S), np.nanmin(S) if np.any(np.isfinite(S)) else 1e-30, S)
                extra[0, i, j] = np.log(S)

        extra[1] = self._transport_table(lnxg, extra[0])
        extra[0] = self._transport_table(lnxg, extra[0], moved = False)
        tabs     = np.concatenate([tabs, extra])
        return lnMg, zg, lnxg, tabs


    def _transport_table(self, lnxg, lnS, moved = True):
        """
        Conservative radial remap of the tabulated profiles `lnS` (log Sigma on [M, z, lnxg]) by the displacement
        table `_c_disp` (in R200c; `moved = False` uses d = 0). The mass of each radial cell [x_k, x_k+1] moves to
        [x_k + d_k, x_k+1 + d_k+1], spread uniformly in area, and the result is the mean surface density of each cell,
        interpolated to the grid. Mass is conserved exactly (also across a discontinuity of d, eg. at the cutout),
        and with the same remap (d = 0) for the untransported profile, the two agree exactly where d = 0.
        """

        x   = np.exp(lnxg)
        out = np.empty_like(lnS)
        xc  = np.sqrt(x[1:] * x[:-1])
        A   = np.pi * (x[1:]**2 - x[:-1]**2)

        for i in range(lnS.shape[0]):
            for j in range(lnS.shape[1]):
                S   = np.exp(lnS[i, j])
                m   = 0.5 * (S[1:] + S[:-1]) * A                                  #Cell masses
                d   = self._c_disp[i, j] if moved else np.zeros(x.size)
                xn  = np.maximum(x + d, 0)
                lo2 = np.minimum(xn[:-1], xn[1:])**2; hi2 = np.maximum(xn[:-1], xn[1:])**2

                #Transported enclosed mass at the cell edges (inner disc, within x[0], stays)
                w         = np.clip((x[:, None]**2 - lo2[None, :]) / np.maximum(hi2 - lo2, 1e-300)[None, :], 0, 1)
                MT        = np.pi * x[0]**2 * S[0] + w @ m
                ST        = np.maximum(np.diff(MT) / A, 1e-300)
                out[i, j] = np.interp(lnxg, np.log(xc), np.log(ST))

        return out


    @staticmethod
    def _pair_divergence(NSIDE, pix, hidx, u, vec, rows = None):
        """
        Divergence (on the unit sphere) of the per-pair offset field `u` (rows, unit-vector shifts) at each (halo, pixel)
        pair, from a least-squares fit of u over the pixel's 8 neighbours that are pairs of the same halo. With `rows`, only
        at those pairs (0 elsewhere).
        """

        npix = 12 * NSIDE**2
        keys = hidx.astype(np.int64) * npix + pix
        srt  = np.argsort(keys)
        sk   = keys[srt]
        lo   = np.searchsorted(sk, hidx.astype(np.int64) * npix)                #the halo's pairs in sk: [lo, hi)
        hi   = np.searchsorted(sk, (hidx.astype(np.int64) + 1) * npix)
        rows = np.arange(pix.size) if rows is None else np.asarray(rows)

        out       = np.zeros(pix.size)
        upix, inv = np.unique(pix[rows], return_inverse = True)              #neighbours once per pixel (shared by the halos)
        _divergence_kernel(sk, srt, lo, hi, np.ascontiguousarray(hp.get_all_neighbours(NSIDE, upix)[:, inv]), hidx.astype(np.int64), npix,
                           np.ascontiguousarray(u, dtype = float), np.ascontiguousarray(vec, dtype = float), rows, out)
        return out


    @staticmethod
    def _trilinear(tab, grids, pts):
        """Trilinear interpolation of `tab` (shape of the three regular `grids`) at points `pts` (3 arrays), clamped."""

        idx, frac = [], []

        for g, p in zip(grids, pts):
            step = g[1] - g[0]
            t    = np.zeros(p.size) if step == 0 else np.clip((p - g[0]) / step, 0, g.size - 1 - 1e-9)
            i0   = t.astype(int); idx.append(i0); frac.append(t - i0)

        out = 0

        for c in range(8):
            b  = [(c >> d) & 1 for d in range(3)]
            w  = np.ones(pts[0].size)
            ii = []

            for d in range(3):
                w = w * (frac[d] if b[d] else 1 - frac[d])
                ii.append(np.minimum(idx[d] + b[d], grids[d].size - 1))
            out = out + w * tab[ii[0], ii[1], ii[2]]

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
#Module helpers (compiled kernels, geometry and table utilities) used by the runners above
#=======================================================================================================================

@njit(nogil = True, cache = True)
def _pair_geometry(x, y, z, hid, hvec, D, full):
    """
    For every (halo, pixel) pair, with (x, y, z) the pixel's unit vector and `hid` the index of its halo:
    the distance between the pixel and the halo (physical Mpc, at the halo's distance `D`), and, if `full`,
    the pixel position `vec * D` and the separation `vec * D - vec_halo * D`. Same arithmetic, in the same
    order, as the numpy expressions it replaces.
    """

    P    = x.size
    r    = np.empty(P)
    pos  = np.empty((P if full else 0, 3))
    diff = np.empty((P if full else 0, 3))

    for i in range(P):
        h          = hid[i]
        d          = D[h]
        px, py, pz = x[i]*d, y[i]*d, z[i]*d
        dx, dy, dz = px - hvec[h, 0]*d, py - hvec[h, 1]*d, pz - hvec[h, 2]*d
        r[i]       = np.sqrt((dx*dx + dy*dy) + dz*dz)

        if full:
            pos[i, 0],  pos[i, 1],  pos[i, 2]  = px, py, pz
            diff[i, 0], diff[i, 1], diff[i, 2] = dx, dy, dz

    return r, pos, diff


@njit(nogil = True, error_model = 'numpy', cache = True) #numpy semantics: 0/0 = nan for a pixel at the halo center, as before
def _unit_vector_shift(x, y, z, pos, diff, r, disp):
    """
    Change of each pixel's unit vector when its position `pos` moves by `disp` along `diff / r` (offsets that
    are not finite, eg. for a pixel at the halo center, are set to zero). Same arithmetic, in the same order,
    as the numpy expressions it replaces.
    """

    P   = x.size
    out = np.empty((P, 3))

    for i in range(P):
        ox = disp[i] * (diff[i, 0] / r[i])
        oy = disp[i] * (diff[i, 1] / r[i])
        oz = disp[i] * (diff[i, 2] / r[i])
        ox = ox if np.isfinite(ox) else 0.0
        oy = oy if np.isfinite(oy) else 0.0
        oz = oz if np.isfinite(oz) else 0.0

        nx, ny, nz = pos[i, 0] + ox, pos[i, 1] + oy, pos[i, 2] + oz
        norm       = np.sqrt((nx*nx + ny*ny) + nz*nz)
        out[i, 0], out[i, 1], out[i, 2] = nx/norm - x[i], ny/norm - y[i], nz/norm - z[i]

    return out


def _los_neighbours(pos, reach):
    """
    Halos near each other in 3D, for the line-of-sight cross term: k is a neighbour of j if their comoving separation is
    below k's cutout radius (comoving), `|pos_k - pos_j| < reach_k`. Returns (ptr, k) in compressed sparse row form
    over j: the neighbours of j are k[ptr[j]:ptr[j + 1]].
    """

    from scipy.spatial import cKDTree
    pr = cKDTree(pos).query_pairs(float(reach.max()), output_type = 'ndarray') if len(pos) > 1 else np.zeros((0, 2), dtype = np.int64)
    if pr.size == 0: pr = np.zeros((0, 2), dtype = np.int64)

    dd = np.linalg.norm(pos[pr[:, 0]] - pos[pr[:, 1]], axis = 1)
    jj = np.concatenate([pr[:, 0][dd < reach[pr[:, 1]]], pr[:, 1][dd < reach[pr[:, 0]]]]) #halo j ...
    kk = np.concatenate([pr[:, 1][dd < reach[pr[:, 1]]], pr[:, 0][dd < reach[pr[:, 0]]]]) #... moved by k
    o  = np.argsort(jj, kind = 'stable')
    return np.concatenate([[0], np.cumsum(np.bincount(jj, minlength = len(pos)))]), kk[o]


def _per_group_sum(group, values):
    """Sum of `values` over each group id (non-negative ints), indexed by group id."""

    return np.bincount(group, weights = values, minlength = int(group.max()) + 1 if group.size else 0)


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
        out = np.interp(lnr, self.lnr, self.tabs[a])
        far = (lnr < self.lnr[0]) | (lnr > self.lnr[-1])

        if np.any(far): out[far] = ccl.correlation_3d(self.cosmo, r = r[far], a = a)
        return out


@contextmanager
def _shared_xi(profiles, xi):
    """Within the context, every (sub-)profile of `profiles` with `xi_mm = None` uses the callable `xi` for the matter
    correlation function of its two-halo term (rather than calling `ccl.correlation_3d` on every evaluation)."""

    seen, changed = set(), []

    def walk(p):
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


@njit(nogil = True, cache = True)
def _split_moved(pix, pix_offsets, values):
    """
    Splits the pixels `pix` into those with a non-zero offset (row of `pix_offsets`), returned with their offsets
    and map `values`, and the others, with their values, both in the original order: the same as selecting with
    `np.any(pix_offsets[pix] != 0, axis = 1)`, without the intermediate arrays.
    """

    n = 0

    for i in range(pix.size):
        p = pix[i]
        if (pix_offsets[p, 0] != 0) or (pix_offsets[p, 1] != 0) or (pix_offsets[p, 2] != 0): n += 1

    moved, offsets, moved_values = np.empty(n, dtype = np.int64), np.empty((n, 3)), np.empty(n, dtype = values.dtype)
    fixed, fixed_values          = np.empty(pix.size - n, dtype = np.int64), np.empty(pix.size - n, dtype = values.dtype)
    a, b = 0, 0

    for i in range(pix.size):
        p          = pix[i]
        o0, o1, o2 = pix_offsets[p, 0], pix_offsets[p, 1], pix_offsets[p, 2]

        if (o0 != 0) or (o1 != 0) or (o2 != 0):
            moved[a], moved_values[a] = p, values[p]
            offsets[a, 0], offsets[a, 1], offsets[a, 2] = o0, o1, o2
            a += 1
        else:
            fixed[b], fixed_values[b] = p, values[p]
            b += 1

    return moved, offsets, moved_values, fixed, fixed_values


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


@njit(nogil = True, cache = True)
def _axis_weight(g, x):
    """Lower node and weight of x on the regular grid g, clamped (as BaryonifyShell._trilinear)."""

    step = g[1] - g[0]
    t    = 0.0 if step == 0 else min(max((x - g[0]) / step, 0.0), g.size - 1 - 1e-9)
    i    = np.int64(t)
    return i, min(i + 1, g.size - 1), t - i


@njit(nogil = True, cache = True)
def _cum_at(cm, k, xx, x0, lnx0, dlx):
    """Enclosed mass of table k at x (the halo's 1D table cm); the disc inside the first node scales as x^2."""

    if xx < x0: return cm[k, 0] * (xx / x0)**2
    t  = min(max((np.log(xx) - lnx0) / dlx, 0.0), cm.shape[1] - 1 - 1e-9)
    i  = np.int64(t)
    i1 = min(i + 1, cm.shape[1] - 1)
    return cm[k, i] * (1 - (t - i)) + cm[k, i1] * (t - i)


@njit(nogil = True, cache = True)
def _table_at_centres(tab, lnMg, zg, lnxg, vec, lnM, zc, xr, unit, hidx, x, y, z, out):
    """exp of the log-profile table tab (on lnMg, zg, lnxg) at each pixel centre (x, y, z) of halo hidx (trilinear, clamped,
    as BaryonifyShell._trilinear), times the halo's unit: the pixel-centre value of pixel_average at level 0."""

    for n in range(x.size):
        h  = hidx[n]
        cg = min(max(x[n] * vec[h, 0] + y[n] * vec[h, 1] + z[n] * vec[h, 2], -1.0), 1.0)
        lx = np.log(max(np.arccos(cg) * xr[h], 1e-3))

        i0, i1, f0 = _axis_weight(lnMg, lnM[h])
        j0, j1, f1 = _axis_weight(zg, zc[h])
        k0, k1, f2 = _axis_weight(lnxg, lx)
        v  = ((1 - f0) * ((1 - f1) * ((1 - f2) * tab[i0, j0, k0] + f2 * tab[i0, j0, k1]) + f1 * ((1 - f2) * tab[i0, j1, k0] + f2 * tab[i0, j1, k1])) +
              f0 * ((1 - f1) * ((1 - f2) * tab[i1, j0, k0] + f2 * tab[i1, j0, k1]) + f1 * ((1 - f2) * tab[i1, j1, k0] + f2 * tab[i1, j1, k1])))
        out[n] = np.exp(v) * unit[h]


@njit(nogil = True, cache = True)
def _poly_normals(px, py, psi, d):
    """Outward normal angle psi[e] of each edge e of the convex quadrilateral (px, py), and the distance d[e] of its line from
    the origin (positive if the origin is on the inner side)."""

    sgn = 1.0 if ((px[1] - px[0]) * (py[2] - py[0]) - (py[1] - py[0]) * (px[2] - px[0])) > 0 else -1.0

    for e in range(4):
        x0, y0 = px[e], py[e]
        dx, dy = px[(e + 1) % 4] - x0, py[(e + 1) % 4] - y0
        L      = max(np.sqrt(dx*dx + dy*dy), 1e-300)
        nx, ny = (dy / L, -dx / L) if sgn > 0 else (-dy / L, dx / L)
        psi[e] = np.arctan2(ny, nx)
        d[e]   = nx * x0 + ny * y0


@njit(nogil = True, cache = True)
def _poly_range(px, py, d):
    """Radial range of the quadrilateral (px, py) about the origin, with d its edge distances (_poly_normals): the distance
    to it (0 if the origin is inside), the radius of the largest circle about the origin inside it (0 if outside), and the
    farthest corner."""

    inside = d[0] > 0 and d[1] > 0 and d[2] > 0 and d[3] > 0
    dmax   = 0.0
    for e in range(4): dmax = max(dmax, np.hypot(px[e], py[e]))

    if inside: return 0.0, min(min(d[0], d[1]), min(d[2], d[3])), dmax
    dmin = 1e300

    for e in range(4):
        x0, y0 = px[e], py[e]
        dx, dy = px[(e + 1) % 4] - x0, py[(e + 1) % 4] - y0
        t      = min(max(-(x0*dx + y0*dy) / max(dx*dx + dy*dy, 1e-300), 0.0), 1.0)
        dmin   = min(dmin, np.hypot(x0 + t*dx, y0 + t*dy))

    return dmin, 0.0, dmax


@njit(nogil = True, cache = True)
def _arc_fraction(rho, psi, d, iv):
    """
    Fraction of the circle of radius rho about the origin inside the convex quadrilateral of edge normals (psi, d): the full
    circle less the union of the arcs outside each edge's line (centred on its normal, half-width arccos(d / rho)). iv is a
    work array (8, 2).
    """

    n = 0

    for e in range(4):
        if d[e] >= rho:  continue
        if d[e] <= -rho: return 0.0
        a = np.arccos(d[e] / rho)
        s = (psi[e] - a) % (2*np.pi)
        t = s + 2*a

        if t > 2*np.pi:
            iv[n, 0] = s;   iv[n, 1] = 2*np.pi;     n += 1
            iv[n, 0] = 0.0; iv[n, 1] = t - 2*np.pi; n += 1
        else:
            iv[n, 0] = s; iv[n, 1] = t; n += 1

    if n == 0: return 1.0

    for i in range(1, n):                                                       #insertion sort of the arcs by start
        j = i

        while j > 0 and iv[j - 1, 0] > iv[j, 0]:
            a0, a1       = iv[j - 1, 0], iv[j - 1, 1]
            iv[j - 1, 0] = iv[j, 0]; iv[j - 1, 1] = iv[j, 1]
            iv[j, 0]     = a0;           iv[j, 1] = a1
            j           -= 1

    tot, cs, ce = 0.0, iv[0, 0], iv[0, 1]

    for i in range(1, n):
        if iv[i, 0] <= ce: ce = max(ce, iv[i, 1])
        else:              tot += ce - cs; cs, ce = iv[i, 0], iv[i, 1]
    return max(1.0 - (tot + ce - cs) / (2*np.pi), 0.0)


@njit(nogil = True, cache = True)
def _ring_sums(rho, mr, cum_m, psi, d, iv, rmin, rin, rmax, k0, k1, n3, res):
    """
    res[k] = sum_i mr[i, k] f_i, k in [k0, k1), over the rings of radii rho for the polygon of edge normals (psi, d) and radial
    range (rmin, rin, rmax): the rings inside rin count whole (prefix sums cum_m), the others by their arc fraction. Returns the
    same sum of table 3 over the first n3 rings only.
    """

    n  = rho.size
    i0 = np.searchsorted(rho, rin, side = 'right')
    for k in range(k0, k1): res[k] = cum_m[i0, k]

    q3 = cum_m[min(i0, n3), 3]
    i1 = min(np.searchsorted(rho, rmax, side = 'right'), n)

    for i in range(max(i0, np.searchsorted(rho, rmin, side = 'left')), i1):
        f = _arc_fraction(rho[i], psi, d, iv)

        if f != 0.0:
            for k in range(k0, k1): res[k] += mr[i, k] * f
            if i < n3: q3 += mr[i, 3] * f

    return q3


@njit(nogil = True, cache = True)
def _polar_masses(du, dln, R_ang, rmax, cum, lnMg, zg, lnxg, lnM, zc, xr, R2, starts, PX, PY, DX, DY, out):
    """
    The pixel masses of BaryonifyShell's model correction for halos smaller than _POLAR_MAX_SIZE pixels. For each halo h (angular
    R200c R_ang, outer ring radius rmax, log mass lnM, second table coordinate zc, chi / R200c xr, R200c^2 R2), whose pairs are
    j in [starts[h], starts[h + 1]) with pixel corners (PX[j], PY[j]) and offsets u' (DX[j], DY[j]) in the halo's gnomonic plane:
    out[k, j] += the excess mass (Msun) of table k = 0..3 (DMO, transported DMO, one-halo, transported one-halo) in the pixel,
    and out[4, j] += that of table 3 in the pixel shifted by -u', minus that in the pixel (the translation by u').
    """

    nx  = lnxg.size
    x0  = np.exp(lnxg[0])
    dlx = lnxg[1] - lnxg[0]
    cm  = np.empty((4, nx))
    res = np.empty(4)
    qx  = np.empty(4)
    qy  = np.empty(4)

    iv   = np.empty((8, 2))
    nmax = 0
    for h in range(R_ang.size): nmax = max(nmax, starts[h + 1] - starts[h])

    psn = np.empty((nmax, 4)) #per pair of the halo: normals, distances
    ddn = np.empty((nmax, 4))
    dsn = np.empty((nmax, 4))
    rg  = np.empty((nmax, 6)) #radial ranges (pixel, shifted pixel)

    for h in range(R_ang.size):
        #The halo's enclosed-mass tables (bilinear in log M and the second coordinate)
        iM, iM1, fM = _axis_weight(lnMg, lnM[h])
        iz, iz1, fz = _axis_weight(zg, zc[h])

        for k in range(4):
            for ix in range(nx):
                cm[k, ix] = ((1 - fM) * ((1 - fz) * cum[k, iM, iz, ix] + fz * cum[k, iM, iz1, ix]) +
                             fM * ((1 - fz) * cum[k, iM1, iz, ix] + fz * cum[k, iM1, iz1, ix]))

        #Ring edges: log-spaced from 1e-3 R200c until a quarter pixel apart, then uniform
        r0   = 1e-3 * R_ang[h]
        top  = min(max(du / dln, r0), rmax[h])
        nlog = np.int64(np.ceil((np.log(top) - np.log(r0)) / dln)) if top > r0 else 0

        if nlog > 0:
            last     = np.exp(np.log(r0) + (nlog - 1) * dln)
            nuni     = max(np.int64(np.ceil((rmax[h] - last) / du)), 0)
            edges    = np.empty(1 + nlog + nuni)
            edges[0] = 0.0

            for i in range(nlog): edges[1 + i] = np.exp(np.log(r0) + i * dln)
            for i in range(nuni): edges[1 + nlog + i] = last + du + i * du
        else:
            nuni  = max(np.int64(np.ceil((rmax[h] + du) / du)), 0)
            edges = np.empty(nuni)
            for i in range(nuni): edges[i] = i * du

        #Each pair's pixel (and pixel shifted by -u'): edge normals and radial range about the halo
        np_h = starts[h + 1] - starts[h]

        for jj in range(np_h):
            j = starts[h] + jj
            _poly_normals(PX[j], PY[j], psn[jj], ddn[jj])
            rg[jj, 0], rg[jj, 1], rg[jj, 2] = _poly_range(PX[j], PY[j], ddn[jj])

            for e in range(4):
                qx[e]      = PX[j, e] - DX[j]
                qy[e]      = PY[j, e] - DY[j]
                dsn[jj, e] = ddn[jj, e] - (np.cos(psn[jj, e]) * DX[j] + np.sin(psn[jj, e]) * DY[j])

            rg[jj, 3], rg[jj, 4], rg[jj, 5] = _poly_range(qx, qy, dsn[jj])

        #Ring radii in the gnomonic plane; the rings inside every pixel's inscribed circle (or nearer than its distance) are only
        #counted whole, so their masses are only needed through the prefix sums, which are the enclosed masses at the edges
        nr  = edges.size - 1
        rho = np.empty(nr)
        for i in range(nr): rho[i] = np.tan(np.sqrt(edges[i] * edges[i + 1]) if edges[i] > 0 else 0.5 * edges[i + 1])

        rneed = 1e300
        for jj in range(np_h): rneed = min(rneed, max(rg[jj, 0], rg[jj, 1]), max(rg[jj, 3], rg[jj, 4]))
        ilo   = np.searchsorted(rho, rneed, side = 'right') if np_h > 0 else nr
        cum_m = np.zeros((nr + 1, 4))
        mr    = np.zeros((nr, 4))

        for i in range(ilo, nr + 1):
            for k in range(4): cum_m[i, k] = _cum_at(cm, k, edges[i] * xr[h], x0, lnxg[0], dlx) * R2[h]

        for i in range(ilo, nr):
            for k in range(4): mr[i, k] = cum_m[i + 1, k] - cum_m[i, k]

        #The translation only needs the rings holding the one-halo mass (it is truncated within a few R200c): those up to
        #where the remaining |mass| of table 3 is below 1e-7 of its total
        n3, tail, tot3 = nr, 0.0, abs(cum_m[nr, 3]) if nr > 0 else 0.0
        for i in range(ilo, nr): tot3 = max(tot3, abs(cum_m[i + 1, 3]))

        while n3 > ilo and tail + abs(mr[n3 - 1, 3]) < 1e-7 * tot3:
            tail += abs(mr[n3 - 1, 3])
            n3   -= 1
        rho3 = rho[:n3]

        for jj in range(np_h):
            j  = starts[h] + jj
            q3 = _ring_sums(rho, mr, cum_m, psn[jj], ddn[jj], iv, rg[jj, 0], rg[jj, 1], rg[jj, 2], 0, 4, n3, res)
            for k in range(4): out[k, j] += res[k]

            #The translation by u': the same edges, each moved along its normal by n.u'
            if DX[j] == 0.0 and DY[j] == 0.0: continue
            if n3 == 0 or (rg[jj, 0] > rho3[n3 - 1] and rg[jj, 3] > rho3[n3 - 1]): continue   #beyond the one-halo mass
            _ring_sums(rho3, mr, cum_m, psn[jj], dsn[jj], iv, rg[jj, 3], rg[jj, 4], rg[jj, 5], 3, 4, n3, res)
            out[4, j] += res[3] - q3


@njit(nogil = True, cache = True)
def _divergence_kernel(sk, srt, slo, shi, nb, hidx, npix, u, vec, rows, out):
    """
    BaryonifyShell._pair_divergence for each pair n: a least-squares fit of the gradient G of u over the pixel's 8 neighbours
    nb[:, n] that are pairs of the same halo (sorted keys sk = halo * npix + pixel, with srt the pair of each, and the halo's
    keys in [slo[n], shi[n])), the radial
    direction regularized, div = tr G - v.G.v; 0 with fewer than 3 such neighbours. Only for the pairs n = rows[r] (with their
    neighbours nb[:, r]).
    """

    A = np.empty((3, 3))
    B = np.empty((3, 3))

    for r in range(rows.size):
        n    = rows[r]
        A[:] = 0.0
        B[:] = 0.0
        cnt  = 0

        for k in range(8):
            if nb[k, r] < 0: continue
            key    = hidx[n] * npix + nb[k, r]
            lo, hi = slo[n], shi[n]

            while lo < hi:
                mid = (lo + hi) >> 1

                if sk[mid] < key: lo = mid + 1
                else:             hi = mid

            if lo >= shi[n] or sk[lo] != key: continue
            m    = srt[lo]
            cnt += 1

            for i in range(3):
                ei = vec[m, i] - vec[n, i]

                for j in range(3):
                    A[i, j] += ei * (vec[m, j] - vec[n, j])
                    B[j, i] += (u[m, j] - u[n, j]) * ei

        if cnt < 3:
            out[n] = 0.0
            continue

        #The radial direction is not sampled: regularize it (the offsets are tangential to first order)
        tr  = A[0, 0] + A[1, 1] + A[2, 2]
        reg = 1e-6 * tr + (1.0 if tr == 0 else 0.0)

        for i in range(3):
            for j in range(3): A[i, j] += vec[n, i] * vec[n, j] * (tr / 2)
            A[i, i] += reg

        #G = B A^-1 (explicit 3x3 inverse), div = tr G - v.G.v
        c00 = A[1, 1]*A[2, 2] - A[1, 2]*A[2, 1]; c01 = A[0, 2]*A[2, 1] - A[0, 1]*A[2, 2]; c02 = A[0, 1]*A[1, 2] - A[0, 2]*A[1, 1]
        c10 = A[1, 2]*A[2, 0] - A[1, 0]*A[2, 2]; c11 = A[0, 0]*A[2, 2] - A[0, 2]*A[2, 0]; c12 = A[0, 2]*A[1, 0] - A[0, 0]*A[1, 2]
        c20 = A[1, 0]*A[2, 1] - A[1, 1]*A[2, 0]; c21 = A[0, 1]*A[2, 0] - A[0, 0]*A[2, 1]; c22 = A[0, 0]*A[1, 1] - A[0, 1]*A[1, 0]

        det = A[0, 0]*c00 + A[0, 1]*c10 + A[0, 2]*c20
        Ai  = np.array([[c00, c01, c02], [c10, c11, c12], [c20, c21, c22]]) / det
        div = 0.0

        for i in range(3):
            for j in range(3):
                g    = B[i, 0]*Ai[0, j] + B[i, 1]*Ai[1, j] + B[i, 2]*Ai[2, j]
                div += g * ((1.0 if i == j else 0.0) - vec[n, i] * vec[n, j])

        out[n] = div


@njit(nogil = True, cache = True)
def regrid_pixels_hpix(hmap, parent_pix_vals, child_pix, child_weights):
    """
    Reassigns displaced HEALPix pixels back to the original map grid.

    This function modifies a HEALPix map (`hmap`) by redistributing pixel values
    from displaced pixels (`parent_pix_vals`) to their corresponding positions
    in the original grid. Each displaced pixel's value contributes to four 
    neighboring pixels, determined by `child_pix`, with contributions weighted 
    by `child_weights`.

    Parameters
    ----------
    hmap : ndarray
        The HEALPix map array to which the displaced pixel values will be assigned.
        This array will be modified in place by having values added to it.

    parent_pix_vals : ndarray of shape (N,)
        The array containing the values of displaced pixels. These are the values
        to be re-assigned to the original map grid.

    child_pix : ndarray of shape (N, 4)
        A 2D array where N is the number of displaced pixels. Each row contains the 
        indices of the four pixels in `hmap` to which the corresponding displaced 
        pixel contributes.

    child_weights : ndarray of shape (N, 4)
        A 2D array where N is the number of displaced pixels. Each row contains the 
        weights of the contributions of the corresponding displaced pixel to the four 
        pixels in `hmap`. The weights should sum to 1 for each displaced pixel.

    Returns
    -------
    hmap : ndarray
        The modified HEALPix map with the displaced pixel values assigned back
        to the original grid.

    Notes
    -----
    - This function utilizes Numba's `@njit` decorator for just-in-time compilation,
      optimizing performance.
    - The `child_pix` and `child_weights` arrays can be obtained using 
      `hp.interp_values()` from the HEALPix library.
    - The code runs this function once before import so that it's already compiled and
      ready for the njit speedup
    """

    for i in range(parent_pix_vals.size):
        for j in range(4):
            hmap[child_pix[i, j]] += child_weights[i, j] * parent_pix_vals[i]
    return hmap


def _precompile():
    """
    Compiles (or loads from numba's cache) the runners' kernels at import, for the argument types the runners call them
    with, so that no run pays for it: the transport kernels (both array orders of regrid_pixels_hpix), and the model
    correction's kernels.
    """

    from numba import types as T
    f, i8, b = T.float64, T.int64, T.boolean
    f1, f2, f3, f4, f2F = T.float64[::1], T.float64[:, ::1], T.float64[:, :, ::1], T.float64[:, :, :, ::1], T.float64[::1, :]
    i1, i2, i2F = T.int64[::1], T.int64[:, ::1], T.int64[::1, :]
    sigs = [(_pair_geometry,     (f1, f1, f1, i1, f2, f1, b)),
            (_unit_vector_shift, (f1, f1, f1, f2, f2, f1, f1)),
            (_split_moved,       (i1, f2, f1)),
            (regrid_pixels_hpix, (f1, f1, i2, f2)),
            (regrid_pixels_hpix, (f1, f1, i2F, f2F)),
            (_table_at_centres,  (f3, f1, f1, f1, f2F, f1, f1, f1, f1, i1, f1, f1, f1, f1)),
            (_table_at_centres,  (f3, f1, f1, f1, f2, f1, f1, f1, f1, i1, f1, f1, f1, f1)),
            (_polar_masses,      (f, f, f1, f1, f4, f1, f1, f1, f1, f1, f1, f1, i1, f2, f2, f1, f1, f2)),
            (_divergence_kernel, (i1, i1, i1, i1, i2, i1, i8, f2, f2, i1, f1))]
    for fn, s in sigs:
        try: fn.compile(s)
        except Exception: pass #compiled lazily at the first call instead

_precompile()
