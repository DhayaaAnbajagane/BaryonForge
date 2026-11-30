
import numpy as np
import pyccl as ccl
import healpy as hp
from numba import njit
import warnings
from contextlib import contextmanager

from scipy import interpolate, integrate
from tqdm import tqdm
from ..utils.Tabulate import _get_parameter, _set_parameter
from ..utils.misc import _default_mass_def, _runner_cosmology, _check_p_keys, _halo_radius
from ._chunks import _add_at, _row_adder, _zeros, _all_close_to_zero, _nonzero, _sum, _n_threads, _chunk_bounds, _run_chunks, _evaluate_pairs

__all__ = ['DefaultRunner', 'BaryonifyShell', 'PaintProfilesShell', 'PaintProfilesAnisShell',
           'regrid_pixels_hpix']


@njit(nogil = True)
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
        h  = hid[i]
        d  = D[h]
        px, py, pz = x[i]*d, y[i]*d, z[i]*d
        dx, dy, dz = px - hvec[h, 0]*d, py - hvec[h, 1]*d, pz - hvec[h, 2]*d
        r[i] = np.sqrt((dx*dx + dy*dy) + dz*dz)
        if full:
            pos[i, 0],  pos[i, 1],  pos[i, 2]  = px, py, pz
            diff[i, 0], diff[i, 1], diff[i, 2] = dx, dy, dz

    return r, pos, diff


@njit(nogil = True, error_model = 'numpy') #numpy semantics: 0/0 = nan for a pixel at the halo center, as before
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
        norm = np.sqrt((nx*nx + ny*ny) + nz*nz)
        out[i, 0], out[i, 1], out[i, 2] = nx/norm - x[i], ny/norm - y[i], nz/norm - z[i]

    return out


def _fine_deposit(NSIDE, L, q, m):
    """Bilinear deposit of sample masses `m` at unit vectors `q` onto the HEALPix grid at NSIDE * 2^L, mapped to their parent
    pixels at NSIDE (RING). Returns (parent pixel indices, values); linear in sub-sample shifts, unlike a nearest-pixel binning."""
    th, ph = hp.vec2ang(q)
    fp, fw = hp.get_interp_weights(NSIDE * 2**L, th, ph)
    par    = hp.nest2ring(NSIDE, hp.ring2nest(NSIDE * 2**L, fp.ravel()) >> (2 * L))
    return par, (fw * m[None, :]).ravel()


def _per_group_sum(group, values):
    """Sum of `values` over each group id (non-negative ints), indexed by group id."""
    return np.bincount(group, weights = values, minlength = int(group.max()) + 1 if group.size else 0)


class _TabulatedXi(object):
    """`ccl.correlation_3d(cosmo, r, a)`, computed once per scale factor on a log grid in r and interpolated linearly in
    log r (relative error ~1e-6). Radii outside the grid are computed directly. Same call signature as `xi_mm`."""

    def __init__(self, cosmo, r_min = 1e-4, r_max = 1e4, n = 4000):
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


@njit(nogil = True)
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
        p = pix[i]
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

    dnorm = np.sqrt(np.sum(np.square(vec), axis = 1))
    theta = np.arccos(vec[:, 2] / dnorm)
    phi   = np.arctan2(np.ascontiguousarray(vec[:, 1]), np.ascontiguousarray(vec[:, 0]))
    phi[phi < 0] += 2 * np.pi

    return np.degrees(phi), 90.0 - np.degrees(theta)


def _shell_fraction(r, d_lo, d_hi):
    """
    Fraction of the surface of a sphere of (comoving) radius `r`, centered on a halo, that lies within a
    shell bounded by two parallel planes. `d_lo` and `d_hi` are the signed distances from the halo to the
    inner and outer edges, ie. `chi_halo - chi_min` and `chi_max - chi_halo`, which are both positive for a
    halo inside the shell. For a direction cosine `mu` uniform in [-1, 1] the sphere point lies inside when
    `-d_lo/r <= mu <= d_hi/r`, so the fraction is `(min(1, d_hi/r) - max(-1, -d_lo/r))/2`, clipped to [0, 1].
    The planar limit is accurate since halo radii are much smaller than the shell's comoving distance.
    """

    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        f = (np.minimum(1, d_hi/r) - np.maximum(-1, -d_lo/r)) / 2
    return np.clip(np.where(np.isfinite(f), f, 0), 0, 1)


@njit(nogil = True)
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

#Quickly run the function once so it compiles and initializes
regrid_pixels_hpix(np.zeros(10), np.ones(5), np.ones([5, 4], dtype = int), np.ones([5, 4]) * 0.25)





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
        self.cosmo = HaloLightConeCatalog.cosmology
        self.model = model


        self.epsilon_max = epsilon_max
        self.mass_def    = _default_mass_def(model) if mass_def is None else mass_def
        self.verbose     = verbose
        self.n_jobs      = n_jobs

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
        D   = np.asarray(D_a(z), dtype = float) #also physical Mpc since Ang. Diam. Dist.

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

        x, y, z = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]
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
        ang  = np.arctan2(A[0]*ref[1] - A[1]*ref[0], np.dot(A, ref))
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
    shell_completeness : bool, optional
        If True, the displacement of every halo is multiplied by the fraction of its (one-halo) mass that lies
        within the shell, following Eq. 4.3 of Kovac et al. 2026 (arXiv:2611.21733),

        .. math::

            I = \frac{\int_0^{\epsilon_{\rm max} R} dr\, r^2 \rho(r) f_{\rm shell}(r)}
                     {\int_0^{\epsilon_{\rm max} R} dr\, r^2 \rho(r)},

        where :math:`f_{\rm shell}(r)` is the fraction of a sphere of radius `r` around the halo's true
        comoving position that is within the shell. `I -> 1` for halos far from the shell edges, `I = 1/2` for
        halos on an edge, and `I < 1/2` for halos outside the shell (whose outskirts still overlap it), so halos
        from a buffer around the shell can also be included. Requires the shell edges `z_min`, `z_max` of the
        `LightconeShell`. Default is False.
    completeness_profile : object, optional
        The one-halo 3D density profile, :math:`\rho(r)`, used for the completeness (eg.
        `Schneider25.DarkMatter`). Needed if `shell_completeness = True`. Its `real(cosmo, r, M, a)` is
        evaluated at the shell's redshift on a grid of halo masses, and interpolated in log-mass.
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
        If True, the discretization error of the whole-pixel transport is removed halo by halo, using the halo's own
        model profile, for which the exact answer is known: transporting the projected DMO profile by the 2D
        displacement gives the projected DMB profile. For every (halo, pixel) pair within `correction_epsilon` R of
        the halo, the pixel-averaged model masses P_DMO, P_DMB are computed with 4^`correction_level` sub-pixel samples,
        and the map receives `P_DMO + I (P_DMB - P_DMO)` minus the whole-pixel transport of `P_DMO` (moved by this halo's
        displacement and deposited with the same bilinear weights), with I the shell completeness (1 if not used).
        For every (halo, pixel) pair of the cutout, the pixel-averaged model masses are computed with sub-pixel samples
        near the halo (see `correction_epsilon`, `correction_level`).
        To linear order in the displacement this leaves only the discretization error of transporting the residual
        (map minus the halo's expected profile), and the correction vanishes in the continuum limit. The model must
        be a `Baryonification2D` (its `DMO` and `DMB` profiles are tabulated), and the shell edges are needed (to
        convert model masses to map units with the shell's mean density). Not combined with `subpixel_tracers`.
    correction_epsilon : float, optional
        The correction is applied to every pixel of each halo's cutout (out to `epsilon_max`, where the displacement
        vanishes, so that mass is conserved). Within `correction_epsilon` R200c (comoving) the pixel averages of the
        model profiles use 4^`correction_level` sub-pixel samples; beyond, the pixel-center value. Default 4.
    correction_level : int, optional
        Pixel averages of the model profiles within `correction_epsilon` use the 4^level children of each pixel.
        Default 2 (16 samples).
    correction_cross : bool, optional
        If True, the model correction also removes the discretization error of each halo's one-halo profile under the
        displacement of the OTHER halos (eg. a group in the outskirts of a cluster, whose cusp is moved by the cluster's
        displacement). The map is moved by the total offset of each pixel, while the per-halo correction above only
        treats each halo's own displacement. With u = (total - own) offset at the pixel, and T_own(P_1h) the exact
        transport of the halo's one-halo profile (`model.DMO.DarkMatter`) by its own displacement
        (= f(x0(x)) Sigma_DMB(x), f = Sigma_1h / Sigma_DMO), the map receives [T_own(P_1h) translated by u - T_own(P_1h)]
        minus [whole-pixel transport of P_1h by the total offset - that by the own offset]. Only the compact one-halo
        part is treated this way: the model's two-halo / background part would be counted once per overlapping halo.
        Default False.
    correction_tracers : HaloLightConeCatalog, optional
        Halos below the catalog's mass cut, which are not displaced, but whose one-halo profiles are moved by the
        catalog halos' displacements. Each gets the `correction_cross` term with its own displacement set to zero
        (u = the pixel's total offset), out to `tracer_epsilon` R200c of its center (sub-pixel samples within
        `correction_epsilon`, pixel centers beyond). Needs `correction_cross`. Default None.
    tracer_epsilon : float, optional
        Extent of the `correction_tracers` cross term, in R200c. Default 4.
    tracer_transport : str, optional
        'translate' (default): the cross term of `correction_tracers` uses the translation by the local offset plus the
        first-order compression. 'exact': each pixel of the halo (within `correction_epsilon` R200c) is split into
        4^`tracer_level` sub-pixel samples carrying the model one-halo mass, each sample is moved by the total offset
        interpolated at its own position, and deposited bilinearly on the grid at NSIDE 2^`tracer_level` (summed to the
        parent pixels); the whole-pixel
        transport of the same profile is subtracted as before. Exactly mass-conserving, and converges with `tracer_level`.
    tracer_level : int, optional
        Sub-pixel level of the 'exact' tracer transport. Default 2.
    cross_transport : str, optional
        'translate' (default): the `correction_cross` term uses the translation by the other halos' offset u plus the
        first-order compression. 'exact': within `correction_epsilon` R200c, each pixel's one-halo model mass is split
        into 4^`cross_level` sub-pixel samples, each moved by the halo's own displacement at the sample plus u (the
        pair's), and deposited bilinearly on the grid at NSIDE 2^`cross_level` (summed to the parent pixels); the exact
        part of the cross term is [deposit at own + u] - [deposit at own]. (A nearest-pixel binning of the samples cannot
        resolve offsets smaller than the sample spacing.) Exactly
        mass-conserving and converges with `cross_level`; the translation is kept beyond `correction_epsilon`.
    cross_level : int, optional
        Sub-pixel level of the 'exact' cross transport. Default 2.
    correction_min_size : float, optional
        Halos whose angular R200c is smaller than this many pixel sizes (sqrt of the pixel area) get no model correction
        (own or cross term); they are only displaced by whole pixels. Default 0 (all halos are corrected).
    correction_mass_fix : bool, optional
        If True, the net mass of each halo's own-term correction, sum over its pixels of I (P_b - P_0) (zero for the exact
        pixel averages, but not for their sampled estimates when the halo is not resolved by the samples), is removed in
        proportion to P_0. Default False.
    correction_inner_pixels : float, optional
        Pixels whose centres are within this many pixel sizes of the halo centre are also pixel-averaged with
        4^`correction_level` samples (in addition to those within `correction_epsilon` R200c). Default 0.
    correction_twohalo : bool, optional
        If False, the profiles of the model correction are built without the two-halo clustering (xi = 0: the one-halo
        term plus the excluded mean background), eg. when the neighbouring halos are treated explicitly by the cross
        term. The displacement is not changed. Default True.
    correction_background_total : bool, optional
        If True, the whole-pixel transport of the uniform background b (the map mean) is removed from every halo's
        correction, sum_h (W_h[b] - b), and applied once with the total offsets, -(W_tot[b] - b). The whole-pixel
        transport is not linear in the offset (its numerical diffusion goes as |u|), so the per-halo terms, with
        |u_h| summed over the halos overlapping a pixel, overcount the background's diffusion where offsets partly
        cancel. The exact transport of the background (linear in u) stays per halo. Default False.
    cross_min_size : float, optional
        The one-halo cross term is applied only to halos whose angular R200c is at least this many pixel sizes. Its
        translation of the halo's one-halo profile by the other halos' offset at the pixel centre assumes the profile
        is spread over pixels; for a halo within a pixel it is not consistent with the whole-pixel part. Default 0.
    cross_field : str, optional
        The other halos' displacement u' used in the exact part of the one-halo cross term (the whole-pixel part always
        uses the pixel-centre offsets, as the whole-pixel transport does). 'center': u' at the pixel centre and div u'
        from a least-squares gradient over the neighbouring pixels. 'average': the pixel averages of u' and of div u'
        (to first order, the exact change of a pixel's mass is -int div(Q u') dA = -<u'>.int grad Q - Q int div u' when
        either Q or u' is smooth over the pixel). Each halo's displacement and its analytic divergence, du/dr + u/r,
        are averaged over 4^`cross_field_level` sub-samples in the pixels within `cross_field_radius` R200c of the halo
        (or within `correction_inner_pixels`) and taken at the centre elsewhere, and summed over halos. This matters when u' comes from halos within a pixel, whose
        displacement fields vary within it. Default 'center'.
    cross_field_level : int, optional
        Sub-pixel level of the averages for cross_field = 'average'. Default 3.
    correction_richardson : bool, optional
        If True, the sub-sampled pixel averages of the model profiles (4^`correction_level` child-centre samples) are
        Richardson-extrapolated with those at the level below, (4 P_L - P_(L-1)) / 3: the child-centre (midpoint)
        average has an error ~ h^2 (curvature of the profile), which is not small for the cuspy DMO profile in the pixel
        holding the halo when the halo is about a pixel in size (eg. +0.7% of that pixel's mass at level 3 for
        R200c = 0.75 pixel), and over-estimates the mass the whole-pixel transport moves out of it. Default False.
    correction_adaptive_level : bool, optional
        If True, the pixels within max(2.5 R200c, 1 pixel) of a halo are pixel-averaged with sub-samples spaced by
        ~`correction_adaptive_spacing` R200c (level ceil(log2(pixel / spacing)), between `correction_level` and 6), the others with
        `correction_level`. For a halo smaller than the pixel the transport moves mass within the pixel holding it on
        scales of R200c, which a fixed level does not resolve (eg. at level 3 the centre of a halo of 0.3 pixel keeps
        ~24% too much of the mass it loses). Default False.
    correction_adaptive_spacing : float, optional
        Target sample spacing of correction_adaptive_level, in units of R200c. Default 0.1.
    correction_polar : bool, optional
        If True, all the pixel masses of the model profiles (own and cross terms) of halos smaller than
        `polar_max_size` pixels (R200c) are computed with a polar quadrature centred on the halo rather than by
        sub-sampling each pixel: the profiles are radial about the halo, so one grid (radii log-spaced in the core and
        a quarter pixel apart beyond, angles a quarter pixel apart; each node given to the pixel it is in) resolves
        how the transport moves mass within and around the pixel holding a halo smaller than it, at any resolution.
        The DMO and transported DMO profiles are integrated as their excess over the background (added exactly), and
        the cross term's translation of each pixel by its u' is done on the quadrature nodes (a node counts for a
        pixel when moved by that pixel's u' it falls in it), so that thin features are translated whole. Larger halos (resolved by the sub-pixel samples) keep them.
        Default False.
    polar_max_size : float, optional
        Halos with R200c below this many pixels use the polar quadrature (correction_polar). Default 4.
    cross_field_radius : float, optional
        For cross_field = 'average': each halo's displacement and divergence are averaged over sub-samples in the pixels
        within this many R200c of it (where its field varies within a pixel) or within `correction_inner_pixels`,
        and taken at the pixel centre elsewhere. Default 3.
    correction_calibration : bool or dict, optional
        If True, the model correction uses the mean profile of the input map around halos instead of the model's DMO
        profile: Sigma(x, M) = f(x, M) Sigma_DMO(x, M), with f piecewise linear in log x on `calibration_knots`
        (constant beyond them) and linear in log M between the `calibration_mass_edges` bins. In each mass bin, f is
        a linear least-squares fit of the pixel values of the map within 1.25 max(knots) R200c of up to
        `calibration_halos` halos, with the model averaged over 64 sub-pixel samples per pixel (so the fit
        deconvolves the pixel). Its exact transport by the same 2D displacement is computed from the enclosed
        masses: M_new(x) = M_f(x0(x)), where x0 maps to x under the displacement, M_DMB(x) = M_DMO(x0), ie.
        Sigma_new(x) = f(x0(x)) Sigma_DMB(x) (the DMB profile for f = 1). The fit is stored in `correction_fit`; a fit (dict) can also be passed here, to
        use it as is (eg. one fitted on the full map, for a subsample of its particles). Default False.
    calibration_knots : sequence of float, optional
        Knots of f, in units of R200c (comoving). Default (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2).
    correction_miscentering : dict, optional
        Offsets of the halos' true centres from the catalogue positions, for the model correction's profiles:
        dict(lnM = log M200c of each mass bin (increasing), offsets = list of arrays of offsets in units of R200c, one per
        bin). The DMO (and one-halo) profiles of the correction are then their azimuthal averages over the offsets
        (each mass node takes the nearest bin), before their exact transport: the halo's displacement is radial about the
        catalogue position, so the transport of the offset-averaged profile is exact for the ensemble. Default None.
    correction_concentration : str, optional
        Name of a catalogue column with each halo's concentration c200c: the model correction's DMO (and one-halo)
        profiles are then those of the halo's own concentration (the DMO profile's `cdelta`), tabulated on a grid of
        log c in place of the redshift axis (at the median redshift of the halos; for thin shells), while the
        displacement remains the model's. Default None (the model's concentration-mass relation).
    cross_los : bool, optional
        If True (with `correction_cross` and `cross_field = 'center'`), the cross term of each halo's one-halo profile uses
        only the displacements of the halos that are near it in 3D (comoving separation, including the line-of-sight
        distance, within their cutout radius), instead of all the halos whose 2D cutouts cover the pixel. The halos
        merely projected onto it (far along the line of sight) then no longer move its one-halo mass, as in 3D; the
        map's whole-pixel transport is unchanged. Default False.
    cross_los_radius : float, optional
        With `cross_los`: apply the 3D-neighbour restriction only to the pixels within `cross_los_radius` R200c (comoving)
        of each halo (its core), keeping the full cross term (all the halos covering the pixel) beyond. Default None (all
        the pixels of the halo).
    cross_los_weight : bool, optional
        With `cross_los`: instead of a hard core radius, weight the two fields in every pixel by the halo's own-mass
        fraction w = P1 / (P1 + b) (P1 its one-halo model mass in the pixel, at the pixel centre; b the map's mean per
        pixel, the background column): u = w u_3D + (1 - w) (total - own). No free parameter. Default False.
    calibration_mass_edges : sequence of float, optional
        log10 M200c [Msun] edges of the mass bins in which f is fitted. Default (13, 13.25, 13.5, 13.75, 14, 14.5, 16).
    calibration_halos : int, optional
        Maximum number of halos (randomly chosen, fixed seed) per mass bin used in the fit. Default 20000.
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
                 *, shell_completeness = False, completeness_profile = None, subpixel_tracers = False, tracer_profile = None,
                 tracer_levels = (2, 1), model_correction = False, correction_epsilon = 4, correction_level = 2,
                 correction_calibration = False, calibration_knots = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2),
                 calibration_mass_edges = (13, 13.25, 13.5, 13.75, 14, 14.5, 16), calibration_halos = 20000, correction_cross = False,
                 correction_tracers = None, tracer_epsilon = 4, tracer_transport = 'translate', tracer_level = 2,
                 cross_transport = 'translate', cross_level = 2, correction_min_size = 0, correction_mass_fix = False,
                 correction_inner_pixels = 0, correction_twohalo = True, correction_background_total = False, cross_min_size = 0,
                 cross_field = 'center', cross_field_level = 3, cross_field_radius = 3, correction_richardson = False,
                 correction_adaptive_level = False, correction_adaptive_spacing = 0.1, correction_polar = False,
                 polar_max_size = 4, correction_miscentering = None, correction_concentration = None, cross_los = False,
                 cross_los_radius = None, cross_los_weight = False):

        super().__init__(HaloLightConeCatalog, LightconeShell, epsilon_max, model, use_ellipticity,
                         mass_def, include_pixel_size, verbose, n_jobs)

        self.shell_completeness   = shell_completeness
        self.completeness_profile = completeness_profile
        self.subpixel_tracers     = subpixel_tracers
        self.tracer_profile       = tracer_profile
        self.tracer_levels        = tuple(int(L) for L in tracer_levels)
        self.model_correction     = model_correction
        self.correction_epsilon   = float(correction_epsilon)
        self.correction_level     = int(correction_level)
        self.correction_calibration = correction_calibration
        self.calibration_knots      = np.asarray(calibration_knots, dtype = float)
        self.calibration_mass_edges = np.asarray(calibration_mass_edges, dtype = float)
        self.calibration_halos      = int(calibration_halos)
        self.correction_cross       = correction_cross
        self.correction_tracers     = correction_tracers
        self.tracer_epsilon         = float(tracer_epsilon)
        self.tracer_transport       = tracer_transport
        self.tracer_level           = int(tracer_level)
        self.cross_transport        = cross_transport
        self.cross_level            = int(cross_level)
        self.correction_min_size    = float(correction_min_size)
        self.correction_mass_fix    = bool(correction_mass_fix)
        self.correction_inner_pixels = float(correction_inner_pixels)
        self.correction_twohalo     = bool(correction_twohalo)
        self.correction_background_total = bool(correction_background_total)
        self.cross_min_size         = float(cross_min_size)
        self.correction_miscentering = correction_miscentering
        self.correction_concentration = correction_concentration
        self.cross_field            = cross_field
        self.cross_field_level      = int(cross_field_level)
        self.cross_field_radius     = float(cross_field_radius)
        self.correction_richardson  = bool(correction_richardson)
        self.correction_adaptive_level = bool(correction_adaptive_level)
        self.correction_adaptive_spacing = float(correction_adaptive_spacing)
        self.correction_polar       = bool(correction_polar)
        self.polar_max_size         = float(polar_max_size)
        self.cross_los              = bool(cross_los)
        self.cross_los_radius       = None if cross_los_radius is None else float(cross_los_radius)
        self.cross_los_weight       = bool(cross_los_weight)
        if self.cross_los and not (model_correction and correction_cross and cross_field == 'center'):
            raise ValueError("cross_los needs model_correction, correction_cross and cross_field = 'center'.")

        if model_correction:
            if subpixel_tracers:
                raise ValueError("model_correction corrects the whole-pixel transport; it cannot be combined with subpixel_tracers.")
            if getattr(LightconeShell, 'z_min', None) is None:
                raise ValueError("model_correction needs the shell edges (to convert model masses to map units). Pass z_min and z_max to the LightconeShell.")
            if not (hasattr(model, 'DMO') and hasattr(model, 'DMB')):
                raise ValueError("model_correction needs a Baryonification2D model (with DMO and DMB profiles).")
            if correction_cross and not hasattr(model.DMO, 'DarkMatter'):
                raise ValueError("correction_cross needs a DMO profile with a one-halo `DarkMatter` component (eg. Schneider25.DarkMatterOnly).")
            if (correction_tracers is not None) and not correction_cross:
                raise ValueError("correction_tracers needs correction_cross = True.")
            if correction_cross and shell_completeness:
                raise ValueError("correction_cross is not implemented with shell_completeness.")

        L = self.tracer_levels
        if (len(L) == 0) or (L[0] < 1) or any(l < 0 for l in L) or any(a < b for a, b in zip(L[:-1], L[1:])):
            raise ValueError(f"tracer_levels must be non-increasing, non-negative integers starting at >= 1, but got {tracer_levels}.")

        if shell_completeness:
            if completeness_profile is None:
                raise ValueError("shell_completeness = True needs a completeness_profile (the one-halo 3D density profile).")
            if getattr(LightconeShell, 'z_min', None) is None:
                raise ValueError("shell_completeness = True needs the shell edges. Pass z_min and z_max to the LightconeShell.")


    def _shell_edges(self, cosmo):
        """Comoving distances (Mpc) of the inner and outer shell edges, or None if the edges are unknown."""

        Shell = self.LightconeShell
        if getattr(Shell, 'z_min', None) is None: return None
        return ccl.comoving_radial_distance(cosmo, 1/(1 + np.array([Shell.z_min, Shell.z_max], dtype = float)))


    def _check_projection_depth(self, cosmo):
        """Warns if the projection half-depth of the model is not half the comoving thickness of the shell."""

        edges = self._shell_edges(cosmo)
        if edges is None: return
        half  = (edges[1] - edges[0]) / 2
        proj  = _get_parameter(self.model, 'proj_cutoff')
        if (proj is None) or (not np.isclose(proj, half, rtol = 1e-2)):
            warnings.warn(f"The model projects halos over proj_cutoff = {proj} Mpc (half-length), but the shell "
                          f"is {2*half:0.3f} Mpc thick. Set proj_cutoff = {half:0.3f} so halos are projected as if at "
                          f"the center of the shell, without double counting between adjacent shells.")


    def _completeness(self, cosmo, H, n_x = 256, n_M = 48, chunk = 100_000):
        """
        The fraction of each halo's one-halo mass, out to `epsilon_max * R`, that lies within the shell
        (see `shell_completeness`). Returns an array with one entry per halo of the catalog.
        """

        chi_lo, chi_hi = self._shell_edges(cosmo)
        M     = H['M']
        chi_h = H['D'] / H['a'] #Comoving distance of the halos (flat cosmology), consistent with D_A
        a_s   = 1/(1 + self.LightconeShell.redshift)
        #Comoving halo radius at the shell redshift, the same as for the profile weights below (so the profile's
        #shape in r/R is consistent). The halo's true position within the shell only enters through chi_h.
        R_h   = _halo_radius(self.mass_def, cosmo, M, np.full(M.shape, a_s)) / a_s

        #Profile weights, x^2 rho(x R), on a grid of masses at the shell redshift, normalized to unit integral
        x    = np.geomspace(1e-3, self.epsilon_max, n_x)
        lnM  = np.log(M)
        lnMg = np.linspace(lnM.min(), lnM.max(), n_M) if lnM.max() > lnM.min() else lnM.min() + np.zeros(2)
        Mg   = np.exp(lnMg)
        Rg   = _halo_radius(self.mass_def, cosmo, Mg, np.full(Mg.shape, a_s)) / a_s
        W    = np.zeros([Mg.size, x.size])
        for i in range(Mg.size):
            rho  = np.asarray(self.completeness_profile.real(cosmo, x * Rg[i], Mg[i], a_s), dtype = float)
            W[i] = x**2 * np.clip(np.where(np.isfinite(rho), rho, 0), 0, None)
        norm = np.trapz(W, x, axis = 1)
        assert np.all(norm > 0), "The completeness_profile has no positive mass within epsilon_max * R for some halo masses."
        W    = W / norm[:, None]

        #Linear interpolation of the weights in log-mass, and the shell fraction at the halo's true position
        dlnM = lnMg[1] - lnMg[0]
        I    = np.ones(M.size)
        for start in range(0, M.size, chunk):
            s  = slice(start, start + chunk)
            t  = np.zeros(lnM[s].size) if dlnM == 0 else np.clip((lnM[s] - lnMg[0]) / dlnM, 0, Mg.size - 1 - 1e-9)
            i0 = t.astype(int)
            f  = (t - i0)[:, None]
            w  = W[i0] * (1 - f) + W[np.minimum(i0 + 1, Mg.size - 1)] * f
            fs = _shell_fraction(x[None, :] * R_h[s, None], (chi_h[s] - chi_lo)[:, None], (chi_hi - chi_h[s])[:, None])
            I[s] = np.trapz(w * fs, x, axis = 1) / np.trapz(w, x, axis = 1)

        return I


    def _tracer_weights(self, cosmo, H, owner, vec, n_x = 256, n_M = 32):
        """
        Unnormalized mass weights of tracers at unit vectors `vec`, owned by the halos `owner`: the `tracer_profile`
        projected at the tracers' comoving separation from the halo center, tabulated in (log M, log r/R) at the
        shell redshift and interpolated bilinearly in log.
        """

        M     = H['M'][owner]
        a_s   = 1/(1 + self.LightconeShell.redshift)
        R_h   = _halo_radius(self.mass_def, cosmo, M, np.full(M.shape, a_s)) / a_s
        cos   = np.clip(np.einsum('ij,ij->i', vec, H['vec'][owner]), -1, 1)
        x     = np.arccos(cos) * (H['D'][owner] / H['a'][owner]) / R_h #Comoving separation over comoving radius

        lnx   = np.linspace(np.log(1e-3), np.log(max(self.epsilon_max, 1e-3*1.01)), n_x)
        lnM   = np.log(M)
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

        npix   = orig_map.size
        level  = np.zeros(npix, dtype = np.int8)
        owner  = np.full(npix, -1, dtype = np.int64)
        order  = np.argsort(H['M'], kind = 'stable') #Ascending mass, so the most massive halo is written last
        cpix   = hp.ang2pix(NSIDE, H['ra'][order], H['dec'][order], lonlat = True)

        #Region k: the pixels within k neighbour steps of each halo's center pixel (one row per halo, padded with -1).
        #Assigned from the outermost region inwards, so that inner rings (higher levels) and, within a ring, more
        #massive halos (later rows) take precedence.
        regions = [cpix[:, None]]
        for k in range(1, len(self.tracer_levels)):
            prev  = regions[-1]
            nbrs  = hp.get_all_neighbours(NSIDE, np.where(prev >= 0, prev, 0).ravel()).T.reshape(prev.shape[0], -1)
            nbrs  = np.where(np.repeat(prev >= 0, 8, axis = 1), nbrs, -1)
            cand  = np.sort(np.concatenate([prev, nbrs], axis = 1), axis = 1)
            cand[:, 1:][cand[:, 1:] == cand[:, :-1]] = -1 #Remove duplicates within each row
            cand  = -np.sort(-cand, axis = 1) #Valid pixels first
            regions.append(np.ascontiguousarray(cand[:, :int(np.max(np.sum(cand >= 0, axis = 1)))]))
        for k in reversed(range(len(self.tracer_levels))):
            flat = regions[k].ravel()
            rows = np.repeat(order, regions[k].shape[1])
            ok   = flat >= 0
            level[flat[ok]], owner[flat[ok]] = self.tracer_levels[k], rows[ok]
        del regions
        level[orig_map == 0] = 0 #Empty pixels have nothing to split

        start, count = np.full(npix, -1, dtype = np.int64), np.zeros(npix, dtype = np.int64)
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
                w = self._tracer_weights(cosmo, H, owner[par], v).reshape(P.size, n_child)
                w = np.where(np.isfinite(w) & (w > 0), w, 0)
                tot = w.sum(axis = 1, keepdims = True)
                w = np.where(tot > 0, w / np.where(tot > 0, tot, 1), 1 / n_child)
            start[P], count[P] = n_done + np.arange(P.size) * n_child, n_child
            parent.append(par); vec.append(v); mass.append((orig_map[P][:, None] * w).ravel())
            n_done += par.size

        if n_done == 0:
            return start, count, np.zeros(0, dtype = np.int64), np.zeros((0, 3)), np.zeros(0)
        return start, count, np.concatenate(parent), np.concatenate(vec), np.concatenate(mass)

    def _correction_tables(self, cosmo, H, n_x = 400, n_M = 32, n_z = 4):
        """
        log of the projected DMO and DMB model profiles (comoving surface density, Msun/Mpc^2) on a grid of
        (log M, z, log x = log r/R200c), with r comoving. Returns the grids and the two tables.
        """

        lnM  = np.log(H['M']); z = 1/H['a'] - 1
        lnMg = np.linspace(lnM.min(), lnM.max(), n_M) if lnM.max() > lnM.min() else lnM.min() + np.zeros(2)
        zg   = np.linspace(z.min(), z.max(), n_z) if z.max() > z.min() else z.min() + np.zeros(2)
        c_mode = self.correction_concentration is not None
        if c_mode: #the second table axis is log c200c (at the median redshift)
            lnc  = np.log(H['c_corr']); z_ref = float(np.median(z))
            zg   = np.linspace(lnc.min(), lnc.max(), 12) if lnc.max() > lnc.min() else lnc.min() + np.zeros(2)
        a_of = (lambda zz: 1/(1 + z_ref)) if c_mode else (lambda zz: 1/(1 + zz))
        def set_c(j): #the DMO profile's concentration for table node j (None: the model's c-M relation)
            if c_mode: _set_parameter(self.model.DMO, 'cdelta', None if j is None else float(np.exp(zg[j])))
        lnxg = np.linspace(np.log(1e-3), np.log(1.05 * max(self.correction_epsilon, self.epsilon_max)), n_x)
        tabs = np.zeros([2, lnMg.size, zg.size, lnxg.size])
        #The two-halo term's correlation function depends only on z: tabulate it once per z node, not once per (M, z) node
        xi = _TabulatedXi(cosmo) if self.correction_twohalo else (lambda r, a: np.zeros(np.shape(r)))
        with _shared_xi([self.model.DMO, self.model.DMB], xi):
            for j, zz in enumerate(zg):
                a  = a_of(zz); set_c(j)
                Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a
                for i in range(lnMg.size):
                    for k, prof in enumerate([self.model.DMO, self.model.DMB]):
                        S = np.asarray(prof.projected(cosmo, np.exp(lnxg) * Rg[i], np.exp(lnMg[i]), a), dtype = float)
                        S = np.where(np.isfinite(S) & (S > 0), S, np.nan)
                        tabs[k, i, j] = np.log(np.where(np.isnan(S), np.nanmin(S), S))
        if self.correction_miscentering is not None: tabs = self._miscentred_tables(lnMg, lnxg, tabs)
        #The displacement the runner applies (zero beyond the cutout, epsilon_max R200c), in units of R200c. The exact
        #transport of a profile is computed with it (`_transport_table`), so that it conserves mass like the map's
        #transport, rather than taken as the DMB profile (which differs from it near and beyond the cutout).
        set_c(None)
        self._c_disp = np.zeros([lnMg.size, zg.size, lnxg.size])
        for j, zz in enumerate(zg):
            a  = a_of(zz)
            Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a
            for i in range(lnMg.size):
                d = np.asarray(self.model.displacement(np.exp(lnxg) * Rg[i], np.exp(lnMg[i]), a), dtype = float).reshape(-1) / Rg[i]
                self._c_disp[i, j] = np.where(np.exp(lnxg) < self.epsilon_max, np.nan_to_num(d), 0.0)
        self._c_raw0 = tabs[0].copy() #log Sigma_DMO on the grid (before the remap; used by the calibration)
        tabs[1] = self._transport_table(lnxg, tabs[0])
        tabs[0] = self._transport_table(lnxg, tabs[0], moved = False)
        if self.correction_cross:
            #One-halo DMO profile, and its exact transport by the halo's own displacement: f(x0(x)) Sigma_DMB(x)
            x     = np.exp(lnxg)
            extra = np.zeros([2, lnMg.size, zg.size, lnxg.size])
            for j, zz in enumerate(zg):
                a  = a_of(zz); set_c(j)
                Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMg), np.full(lnMg.shape, a)) / a
                for i in range(lnMg.size):
                    S  = np.asarray(self.model.DMO.DarkMatter.projected(cosmo, np.exp(lnxg) * Rg[i], np.exp(lnMg[i]), a), dtype = float)
                    S  = np.where(np.isfinite(S) & (S > 0), S, np.nan)
                    S  = np.where(np.isnan(S), np.nanmin(S) if np.any(np.isfinite(S)) else 1e-30, S)
                    extra[0, i, j] = np.log(S)
            set_c(None)
            if self.correction_miscentering is not None: extra = self._miscentred_tables(lnMg, lnxg, extra)
            extra[1] = self._transport_table(lnxg, extra[0])
            extra[0] = self._transport_table(lnxg, extra[0], moved = False)
            tabs = np.concatenate([tabs, extra])
        return lnMg, zg, lnxg, tabs


    def _miscentred_tables(self, lnMg, lnxg, tabs, n_q = 48, n_phi = 64):
        """
        Azimuthal averages over the catalogue-centre offsets (`correction_miscentering`) of the log-profile tables
        tabs[0] (on [M, z, lnxg]; the other tables are returned unchanged): Sigma_mc(x) = < Sigma(|x - s|) >, with each
        offset distribution represented by n_q quantiles and the angle by n_phi points.
        """

        mc   = self.correction_miscentering
        lnMb = np.asarray(mc['lnM'], dtype = float)
        x    = np.exp(lnxg); phi = (np.arange(n_phi) + 0.5) * 2*np.pi / n_phi
        out  = tabs.copy()
        for i in range(lnMg.size):
            s  = np.quantile(np.asarray(mc['offsets'][int(np.argmin(np.abs(lnMb - lnMg[i])))], dtype = float), (np.arange(n_q) + 0.5) / n_q)
            d  = np.sqrt(x[:, None, None]**2 + s[None, :, None]**2 - 2 * x[:, None, None] * s[None, :, None] * np.cos(phi)[None, None, :])
            ld = np.log(np.clip(d, x[0], x[-1]))
            for j in range(tabs.shape[2]):
                S = np.exp(np.interp(ld, lnxg, tabs[0, i, j])).mean(axis = (1, 2))
                out[0, i, j] = np.log(S)
        return out


    def _calibration_factor(self, fit, lnM, lnx):
        """f(x, M) of a calibration fit: linear in log x between the knots and in log M between the bin nodes, clamped."""

        lnk  = np.log(self.calibration_knots)
        f_x  = np.stack([np.interp(lnx, lnk, a) for a in fit['a']])           #(n_bins, n_x)
        out  = np.empty((np.size(lnM), np.size(lnx)))
        for i, m in enumerate(np.atleast_1d(lnM)):
            out[i] = [np.interp(m, fit['lnM'], f_x[:, k]) for k in range(f_x.shape[1])]
        return out


    def _calibrate_correction(self, H, NSIDE, orig_map, grids, q_unit, c_R, c_chi, c_area, level = 3, chunk = 500_000):
        """
        Least-squares fit of the map's mean profile around halos, Sigma = f Sigma_DMO, in mass bins (see
        `correction_calibration`). Returns dict(lnM = bin nodes (mean log M of the fitted halos), a = f at the knots
        per bin, n = number of halos per bin).
        """

        lnMg, zg, lnxg, tabs = grids
        lnk   = np.log(self.calibration_knots)
        x_fit = 1.25 * self.calibration_knots.max()
        rng   = np.random.default_rng(0)
        logM  = np.log10(H['M'])
        nodes, amps, nums = [], [], []
        for lo, hi in zip(self.calibration_mass_edges[:-1], self.calibration_mass_edges[1:]):
            inbin = np.where((logM >= lo) & (logM < hi))[0]
            if inbin.size == 0: continue
            hsel  = rng.choice(inbin, size = min(self.calibration_halos, inbin.size), replace = False)
            pix   = [hp.query_disc(NSIDE, H['vec'][h], x_fit * c_R[h] / c_chi[h]) for h in hsel]
            hid   = np.repeat(hsel, [p.size for p in pix]); pix = np.concatenate(pix)
            AtA, Aty = np.zeros((lnk.size, lnk.size)), np.zeros(lnk.size)
            n_ch  = 4**level
            for s0 in range(0, pix.size, chunk):
                p, h  = pix[s0:s0 + chunk], hid[s0:s0 + chunk]
                child = (hp.ring2nest(NSIDE, p)[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                cv    = np.stack(hp.pix2vec(NSIDE * 2**level, child, nest = True), axis = 1)
                hs    = np.repeat(h, n_ch)
                lnx   = np.log(np.clip(np.arccos(np.clip(np.einsum('ij,ij->i', cv, H['vec'][hs]), -1, 1)) * c_chi[hs] / c_R[hs], 1e-3, None))
                P0    = np.exp(self._trilinear(tabs[0], (lnMg, zg, lnxg), [np.log(H['M'][hs]), 1/H['a'][hs] - 1, lnx]))
                #Hat functions in log x (a partition of unity, constant beyond the end knots)
                t     = np.interp(lnx, lnk, np.arange(lnk.size)); i0 = np.minimum(t.astype(int), lnk.size - 2); w1 = t - i0
                A     = np.zeros((p.size * n_ch, lnk.size))
                A[np.arange(A.shape[0]), i0] = P0 * (1 - w1); A[np.arange(A.shape[0]), i0 + 1] += P0 * w1
                A     = A.reshape(p.size, n_ch, lnk.size).mean(axis = 1) * (c_area * c_chi[h]**2 * q_unit)[:, None]
                y     = np.asarray(orig_map[p], dtype = float)
                AtA  += A.T @ A; Aty += A.T @ y
            amps.append(np.linalg.lstsq(AtA, Aty, rcond = None)[0]); nodes.append(np.log(H['M'][hsel]).mean()); nums.append(hsel.size)
        if len(amps) == 0: #No halos in the mass bins: the model profile (f = 1)
            return dict(lnM = np.log(H['M'][:1]), a = np.ones((1, lnk.size)), n = np.zeros(1, dtype = int))
        return dict(lnM = np.array(nodes), a = np.array(amps), n = np.array(nums))


    def _calibrated_tables(self, grids, fit):
        """
        Tables of the calibrated profile Sigma_f = f Sigma_DMO and of its exact transport by the 2D displacement, in
        place of the DMO / DMB tables: with enclosed masses M(x) = int 2 pi x^2 Sigma dlnx (x = r/R200c), a ring at
        x0 moves to x with M_DMB(x) = M_DMO(x0), so the transported enclosed mass is M_f(x0(x)), and its profile is
        f(x0(x)) Sigma_DMB(x).
        """

        lnMg, zg, lnxg, tabs = grids
        x    = np.exp(lnxg)
        f    = np.clip(self._calibration_factor(fit, lnMg, lnxg), 1e-3, None)
        out  = tabs.copy() #Extra tables (correction_cross) are kept as they are
        for i in range(lnMg.size):
            for j in range(zg.size):
                out[0, i, j] = self._c_raw0[i, j] + np.log(f[i])
        out[1] = self._transport_table(lnxg, out[0])
        out[0] = self._transport_table(lnxg, out[0], moved = False)
        return lnMg, zg, lnxg, out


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
                S    = np.exp(lnS[i, j])
                m    = 0.5 * (S[1:] + S[:-1]) * A                                  #Cell masses
                d    = self._c_disp[i, j] if moved else np.zeros(x.size)
                xn   = np.maximum(x + d, 0)
                lo2  = np.minimum(xn[:-1], xn[1:])**2; hi2 = np.maximum(xn[:-1], xn[1:])**2
                #Transported enclosed mass at the cell edges (inner disc, within x[0], stays)
                w    = np.clip((x[:, None]**2 - lo2[None, :]) / np.maximum(hi2 - lo2, 1e-300)[None, :], 0, 1)
                MT   = np.pi * x[0]**2 * S[0] + w @ m
                ST   = np.maximum(np.diff(MT) / A, 1e-300)
                out[i, j] = np.interp(lnxg, np.log(xc), np.log(ST))
        return out


    @staticmethod
    def _pair_divergence(NSIDE, pix, hidx, u, vec, return_gradient = False):
        """
        Divergence (on the unit sphere) of the per-pair offset field `u` (rows, unit-vector shifts) at each (halo, pixel)
        pair, from a least-squares fit of u over the pixel's 8 neighbours that are pairs of the same halo. With
        `return_gradient`, also the fitted gradient (rows: d u / d vec, 3x3 per pair).
        """

        npix = 12 * NSIDE**2
        keys = hidx.astype(np.int64) * npix + pix
        srt  = np.argsort(keys); sk = keys[srt]
        nb   = hp.get_all_neighbours(NSIDE, pix)                              #(8, n), -1 if missing
        nk   = hidx[None, :].astype(np.int64) * npix + nb
        j    = np.clip(np.searchsorted(sk, nk), 0, sk.size - 1)
        ok   = (nb >= 0) & (sk[j] == nk)
        jj   = srt[j]
        du   = np.where(ok[..., None], u[jj] - u[None], 0.0)                 #(8, n, 3)
        nv   = np.stack(hp.pix2vec(NSIDE, np.where(nb >= 0, nb, pix[None, :])), axis = -1)
        e    = np.where(ok[..., None], nv - vec[None], 0.0)                  #(8, n, 3)
        A    = np.einsum('kni,knj->nij', e, e)
        B    = np.einsum('kni,knj->nij', du, e)
        #The radial direction is not sampled: regularize it (the offsets are tangential to first order)
        tr   = np.trace(A, axis1 = 1, axis2 = 2)
        A   += np.einsum('ni,nj->nij', vec, vec) * (tr / 2)[:, None, None] + (1e-6 * tr + (tr == 0))[:, None, None] * np.eye(3)[None]
        G    = np.einsum('nij,njk->nik', B, np.linalg.inv(A))
        div  = np.trace(G, axis1 = 1, axis2 = 2) - np.einsum('ni,nij,nj->n', vec, G, vec)
        good = ok.sum(axis = 0) >= 3
        if return_gradient: return np.where(good, div, 0.0), np.where(good[:, None, None], G, 0.0)
        return np.where(good, div, 0.0)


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
            b = [(c >> d) & 1 for d in range(3)]
            w = np.ones(pts[0].size)
            ii = []
            for d in range(3):
                w  = w * (frac[d] if b[d] else 1 - frac[d])
                ii.append(np.minimum(idx[d] + b[d], grids[d].size - 1))
            out = out + w * tab[ii[0], ii[1], ii[2]]
        return out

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

        cosmo = _runner_cosmology(self.cosmo)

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
        if self.correction_concentration is not None: #each halo's c200c, for the model correction's profiles
            H['c_corr'] = np.clip(np.asarray(self.HaloLightConeCatalog.cat[self.correction_concentration], dtype = float), 1.0, 40.0)

        #Halos are projected as if at the center of the shell. Check the projection depth matches the shell,
        #and (if requested) scale each halo's displacement by the fraction of its mass within the shell.
        self._check_projection_depth(cosmo)
        I_shell = self._completeness(cosmo, H) if self.shell_completeness else None

        #Model correction of the whole-pixel discretization error: profile tables, map units per Msun, halo radii
        if self.model_correction:
            c_grids = self._correction_tables(cosmo, H)
            #second table coordinate of each halo: its redshift, or its log c200c (correction_concentration)
            c_zc    = np.log(H['c_corr']) if self.correction_concentration is not None else 1/H['a'] - 1
            chi_lo, chi_hi = self._shell_edges(cosmo)
            rho_m   = ccl.rho_x(cosmo, 1.0, 'matter', is_comoving = True)
            q_unit  = _sum(orig_map, n_threads) / (rho_m * 4*np.pi/3 * (chi_hi**3 - chi_lo**3)) #Map units per Msun
            c_R     = _halo_radius(self.mass_def, cosmo, H['M'], H['a']) / H['a']               #Comoving R200c
            c_chi   = H['D'] / H['a']                                                        #Comoving distance
            c_area  = 4*np.pi / orig_map.size                                                #Pixel solid angle
            c_lvl   = self.correction_level
            c_bkg   = _sum(orig_map, n_threads) / orig_map.size                                 #Uniform background per pixel (map mean)
            if self.cross_los: #3D neighbours k of each halo j: comoving separation < k's cutout radius (comoving), CSR by j
                from scipy.spatial import cKDTree
                P3    = c_chi[:, None] * H['vec']; reach = H['radius'] * c_chi
                pr    = cKDTree(P3).query_pairs(float(reach.max()), output_type = 'ndarray')
                if pr.size == 0: pr = np.zeros((0, 2), dtype = np.int64)
                dd    = np.linalg.norm(P3[pr[:, 0]] - P3[pr[:, 1]], axis = 1)
                jj    = np.concatenate([pr[:, 0][dd < reach[pr[:, 1]]], pr[:, 1][dd < reach[pr[:, 0]]]])   #halo j ...
                kk    = np.concatenate([pr[:, 1][dd < reach[pr[:, 1]]], pr[:, 0][dd < reach[pr[:, 0]]]])   #... moved by k
                o     = np.argsort(jj, kind = 'stable'); los_k = kk[o]
                los_ptr = np.concatenate([[0], np.cumsum(np.bincount(jj, minlength = len(H['M'])))])
            if isinstance(self.correction_calibration, dict): #A previous fit (eg. from the full map, for a subsample of it)
                self.correction_fit = self.correction_calibration
                c_grids = self._calibrated_tables(c_grids, self.correction_fit)
            elif self.correction_calibration:
                self.correction_fit = self._calibrate_correction(H, NSIDE, orig_map, c_grids, q_unit, c_R, c_chi, c_area)
                c_grids = self._calibrated_tables(c_grids, self.correction_fit)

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
            if I_shell is not None: disp = disp * I_shell[halos][hid]

            #Now convert the 3D offset (disp along diff/r_sep, set to 0 if it is weird) into a shift in the
            #unit vector of the pixel: the unit vector of the new position minus the original unit vector
            return _unit_vector_shift(x, y, z, pos, diff, r_sep, np.asarray(disp, dtype = float))

        def own_field(halos, hid, x, y, z):
            #Offsets (as `offsets`) and the divergence of the halo's displacement field, d disp/dr + disp/r (2D radial field)
            r_sep, pos, diff = _pair_geometry(x, y, z, hid, np.ascontiguousarray(H['vec'][halos]), H['D'][halos], True)
            a  = H['a'][halos][hid]
            dr = 1e-3 * r_sep + 1e-12
            d0 = np.asarray(self._evaluate(self.model, 'displacement', cosmo, r_sep/a, hid, halos, H), dtype = float) * a
            d1 = np.asarray(self._evaluate(self.model, 'displacement', cosmo, (r_sep + dr)/a, hid, halos, H), dtype = float) * a
            if I_shell is not None: d0, d1 = d0 * I_shell[halos][hid], d1 * I_shell[halos][hid]
            div = np.where(r_sep > 0, (d1 - d0) / dr + d0 / np.where(r_sep > 0, r_sep, 1), 0.0)
            return _unit_vector_shift(x, y, z, pos, diff, r_sep, d0), np.nan_to_num(div)

        f_avg = self.model_correction and self.correction_cross and self.cross_field == 'average'
        if f_avg:
            f_pixsize = np.sqrt(4*np.pi / orig_map.size)
        def field_average(halos, hid, pix, x, y, z):
            #Pixel averages of each pair's own offset and divergence: over sub-samples in the inner pixels, else at the centre
            hidx  = np.asarray(halos)[hid]
            ang   = np.arccos(np.clip(x*H['vec'][hidx, 0] + y*H['vec'][hidx, 1] + z*H['vec'][hidx, 2], -1, 1))
            inner = np.where((ang * c_chi[hidx] < self.cross_field_radius * c_R[hidx]) | (ang < self.correction_inner_pixels * f_pixsize))[0]
            off, div = own_field(halos, hid, x, y, z)
            if inner.size > 0:
                L     = self.cross_field_level; n_ch = 4**L
                child = (hp.ring2nest(NSIDE, pix[inner])[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                cv    = np.stack(hp.pix2vec(NSIDE * 2**L, child, nest = True), axis = 1)
                o, d  = own_field(halos, np.repeat(hid[inner], n_ch), *[cv[:, i].copy() for i in range(3)])
                #The sub-samples' offsets are shifts of their own unit vectors; as a field on the pixel, average them
                off[inner] = o.reshape(inner.size, n_ch, 3).mean(axis = 1); div[inner] = d.reshape(inner.size, n_ch).mean(axis = 1)
            return off, div

        def chunk_offsets(halos):

            #If there are less than 4 pixels in a cutout, use the 4 nearest pixels
            pix, hid = self._chunk_pixels(halos, H, NSIDE, min_pixels = 4)
            tid, t_off = np.zeros(0, dtype = np.int64), np.zeros((0, 3))
            if t_count is not None:
                #Pairs with a split pixel are replaced by one pair per tracer of that pixel
                split  = t_count[pix] > 0
                n      = t_count[pix[split]]
                first  = np.repeat(t_start[pix[split]], n)
                tid    = first + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
                t_hid  = np.repeat(hid[split], n)
                pix, hid = pix[~split], hid[~split]
                if tid.size > 0:
                    t_off = offsets(halos, t_hid, *[np.ascontiguousarray(t_vec[tid, i]) for i in range(3)])

            x, y, z = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]
            fa = field_average(halos, hid, pix, x, y, z) if f_avg else None
            return pix, offsets(halos, hid, x, y, z), tid, t_off, fa

        #Accumulate the offsets in the UNIT VECTORS of the hpixels, halo by halo in catalog order. With threads,
        #the map-sized arrays are zeroed by all threads (rather than paged in one pixel at a time by the
        #accumulation), and each thread adds the offsets of one range of pixels, in the same order as a serial loop.
        pix_offsets = _zeros([orig_map.size, 3], n_threads)
        t_offsets   = _zeros([t_count.sum() if t_count is not None else 0, 3], n_threads)
        if f_avg: #Pixel averages of the total offset and of its divergence (for the cross term's exact part)
            f_offsets, f_div = _zeros([orig_map.size, 3], n_threads), _zeros([orig_map.size, 1], n_threads)
        with _row_adder(n_threads) as add:
            for pix, offset, tid, t_off, fa in self._run_chunks(chunk_offsets, self._halo_chunks(H, NSIDE), 'Baryonifying matter'):
                add(pix_offsets, pix, offset)
                if tid.size > 0: add(t_offsets, tid, t_off)
                if fa is not None: add(f_offsets, pix, fa[0]); add(f_div, pix, fa[1][:, None])
        if getattr(self, 'keep_offsets', False): self.pixel_offsets = pix_offsets #Diagnostics: the total offset of every pixel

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
            def pixel_average(pix, hidx, lvl, k, shift = None):
                #Pixel average of table k, optionally of the profile translated by `shift` (unit-vector offsets, per pixel);
                #Richardson-extrapolated with the level below if correction_richardson (the midpoint error is ~ 4^-level)
                if self.correction_richardson and lvl >= 1:
                    return (4 * pixel_average_level(pix, hidx, lvl, k, shift) - pixel_average_level(pix, hidx, lvl - 1, k, shift)) / 3
                return pixel_average_level(pix, hidx, lvl, k, shift)

            def pixel_average_level(pix, hidx, lvl, k, shift = None):
                n_ch  = 4**lvl
                child = (hp.ring2nest(NSIDE, pix)[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                cv    = np.stack(hp.pix2vec(NSIDE * 2**lvl, child, nest = True), axis = 1)
                hs    = np.repeat(hidx, n_ch)
                if shift is None:
                    cosg = np.einsum('ij,ij->i', cv, H['vec'][hs])
                else:
                    cv   = cv - np.repeat(shift, n_ch, axis = 0)
                    cosg = np.einsum('ij,ij->i', cv, H['vec'][hs]) / np.sqrt(np.einsum('ij,ij->i', cv, cv))
                xs    = np.arccos(np.clip(cosg, -1, 1)) * c_chi[hs] / c_R[hs]
                pts   = [np.log(H['M'][hs]), c_zc[hs], np.log(np.clip(xs, 1e-3, None))]
                unit  = c_area * c_chi[hidx]**2 * q_unit
                return np.exp(self._trilinear(tabs[k], (lnMg, zg, lnxg), pts)).reshape(pix.size, n_ch).mean(axis = 1) * unit

            c_pixsize = np.sqrt(c_area)
            c_use     = c_R / c_chi >= self.correction_min_size * c_pixsize #Halos resolved enough to be corrected
            def polar_quadrature(pix, hidx, upair = None):
                #Exact pixel masses of the model profiles of halos smaller than polar_max_size pixels, from one polar grid per
                #halo (the profiles are radial about it): ring radii log-spaced (dln r = 0.1) from 1e-3 R200c until their
                #spacing reaches a quarter pixel, then uniform (a quarter pixel) to the farthest pair's pixel + 0.8 pixel;
                #ring angles spaced by at most a quarter pixel (and >= 16), staggered between rings; each node's mass is
                #given to the pixel it falls in, each ring carrying its exact mass (from the enclosed-mass tables c_cum).
                #Tables 0, 1 (DMO, transported DMO) are integrated as their excess over the halo's background b (their value at
                #the largest radius), b c_area being added exactly per pixel. With
                #`upair` (u' of each pair, unit-vector offsets): also tables 2, 3 (one-halo, transported one-halo) and the
                #translation of table 3 by each pixel's u' (Qu - Q0), with the nodes moved. Returns a dict of per-pair masses
                #(map units).
                cross = upair is not None
                out   = {k: np.zeros(pix.size) for k in (['P0', 'Pb'] + (['P1', 'Q0', 'dQu'] if cross else []))}
                uh, inv_h = np.unique(hidx, return_inverse = True)
                npx   = 12 * NSIDE**2; du = getattr(self, '_polar_du', 0.25) * c_pixsize
                dln   = getattr(self, '_polar_dln', 0.1); ntmin = getattr(self, '_polar_ntmin', 16)  #diagnostics overrides
                pv    = np.stack(hp.pix2vec(NSIDE, pix), axis = 1)
                dist  = np.arccos(np.clip(np.einsum('ij,ij->i', pv, H['vec'][hidx]), -1, 1))
                rmax  = np.zeros(uh.size); np.maximum.at(rmax, inv_h, dist); rmax += 0.8 * c_pixsize
                def tab(k, h_of, lnx):
                    return np.exp(self._trilinear(tabs[k], (lnMg, zg, lnxg), [np.log(H['M'][h_of]), c_zc[h_of], lnx]))
                for b0 in range(0, uh.size, 200):
                    hb = uh[b0:b0 + 200]; nb = hb.size
                    #Rings (ragged over halos)
                    R_ang = c_R[hb] / c_chi[hb]
                    edges = []
                    for t in range(nb):
                        r0 = 1e-3 * R_ang[t]; rt = max(du / dln, r0)
                        e  = np.exp(np.arange(np.log(r0), np.log(min(rt, rmax[b0 + t])), dln))
                        e  = np.concatenate([[0.0], e, np.arange(e[-1] + du if e.size else r0, rmax[b0 + t] + du, du)]) if e.size else np.arange(0, rmax[b0 + t] + du, du)
                        edges.append(e)
                    nr    = np.array([e.size - 1 for e in edges])
                    rh    = np.repeat(np.arange(nb), nr)                                       #ring -> local halo
                    lo    = np.concatenate([e[:-1] for e in edges]); hi = np.concatenate([e[1:] for e in edges])
                    r     = np.where(lo > 0, np.sqrt(lo * hi), 0.5 * hi); dr = hi - lo           #ring radius, width
                    #Angles: a quarter pixel apart on the uniform rings; on the (narrower) log-spaced rings, which carry the
                    #core's mass, a sixteenth of a pixel, since a ring crossing a pixel edge is split between the pixels
                    #to within one node's mass (ring mass / nt), whatever its radius
                    dang  = np.where(dr < 0.999 * du, getattr(self, '_polar_dt_log', 0.25) * du, du)
                    nt    = np.maximum(ntmin, np.ceil(2*np.pi * r / dang)).astype(int)
                    hg    = hb[rh]
                    lnx   = np.log(r * c_chi[hg] / c_R[hg])
                    bkg   = tab(0, hb, np.full(nb, lnxg[-1]))[rh]
                    #Exact ring masses (Msun) from the enclosed-mass tables; the disc inside the first table radius scales as x^2
                    x0   = np.exp(lnxg[0])
                    def ring_mass(k):
                        def Mc(xx):
                            v  = self._trilinear(c_cum[k], (lnMg, zg, lnxg), [np.log(H['M'][hg]), c_zc[hg], np.log(np.maximum(xx, x0))])
                            c0 = self._trilinear(c_cum[k], (lnMg, zg, lnxg), [np.log(H['M'][hg]), c_zc[hg], np.full(xx.size, lnxg[0])])
                            return np.where(xx < x0, c0 * (xx / x0)**2, v)
                        xr = c_chi[hg] / c_R[hg]
                        return (Mc(hi * xr) - Mc(lo * xr)) * c_R[hg]**2
                    m0, m1 = ring_mass(0), ring_mass(1)
                    if cross:
                        m2, m3 = ring_mass(2), ring_mass(3)
                    #Nodes (nt per ring, staggered between rings)
                    v     = H['vec'][hg]
                    ref   = np.where(np.abs(v[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
                    e1    = np.cross(v, ref); e1 /= np.linalg.norm(e1, axis = 1)[:, None]; e2 = np.cross(v, e1)
                    def ring_nodes(ntv):
                        nh_ = np.repeat(np.arange(r.size), ntv)                                #node -> ring
                        j   = np.arange(nh_.size) - np.repeat(np.cumsum(ntv) - ntv, ntv)
                        th  = 2*np.pi * (j + 0.5 * (np.arange(r.size) % 2)[nh_]) / ntv[nh_]
                        q_  = np.cos(r)[nh_, None] * v[nh_] + np.sin(r)[nh_, None] * (np.cos(th)[:, None] * e1[nh_] + np.sin(th)[:, None] * e2[nh_])
                        return nh_, q_, hp.vec2pix(NSIDE, q_[:, 0], q_[:, 1], q_[:, 2])
                    nh, q, npix_ = ring_nodes(nt)
                    dA    = (np.sin(r) * dr * 2*np.pi / nt)[nh]
                    keys  = rh[nh].astype(np.int64) * npx + npix_
                    uk, ik = np.unique(keys, return_inverse = True)
                    sel   = np.where((inv_h >= b0) & (inv_h < b0 + nb))[0]
                    pk    = (inv_h[sel] - b0).astype(np.int64) * npx + pix[sel]
                    loc   = np.clip(np.searchsorted(uk, pk), 0, uk.size - 1); ok = uk[loc] == pk
                    unit  = c_chi[hidx[sel]]**2 * q_unit
                    acc   = lambda w: np.where(ok, np.bincount(ik, weights = w, minlength = uk.size)[loc], 0.0)
                    perring = lambda m: (m / nt)[nh]                                           #ring mass shared by its nodes
                    bk = bkg[np.searchsorted(rh, inv_h[sel] - b0)] * c_area * c_chi[hidx[sel]]**2
                    out['P0'][sel] = (acc(perring(m0)) + bk) * q_unit
                    out['Pb'][sel] = (acc(perring(m1)) + bk) * q_unit
                    if cross:
                        out['P1'][sel] = acc(perring(m2)) * q_unit
                        out['Q0'][sel] = acc(perring(m3)) * q_unit
                        #Translation of the transported one-halo mass by each pixel's u' (as the sub-sampled pixel averages:
                        #Qu(p) = mass of Q in the pixel p translated by -u'_p; the compression by u' is the separate
                        #-Q0 div u' term). A point node would cross a pixel edge all at once, so that for |u'| below the node
                        #spacing the change would be quantized (erratic with the halo's position in its pixel). Each node is
                        #instead its cell's mass spread along a segment of length h (the cell size) in the direction of u'_c:
                        #for each candidate pixel c (the node's own, and those its stretches reach), moving the segment by |u'_c| adds
                        #the mass of its leading stretch [h/2, h/2 + |u'_c|] in c and removes that of its trailing stretch
                        #[-h/2, -h/2 + |u'_c|] in c (exact for any |u'_c|; each stretch by a 2-point midpoint rule): continuous
                        #and linear in u' for small u', a whole-cell move for large u', the point-node limit as h -> 0.
                        #The segments smooth the translation, so it takes the coarser nodes (a quarter pixel apart on all rings).
                        upix = np.zeros((uk.size, 3)); upix[loc[ok]] = upair[sel][ok]          #u' by (halo, pixel) key
                        ntc  = np.maximum(ntmin, np.ceil(2*np.pi * r / du)).astype(int)
                        nhc, q, npix_ = ring_nodes(ntc)
                        hk   = rh[nhc].astype(np.int64) * npx
                        wq   = (m3 / ntc)[nhc]; hn = np.maximum(dr, 2*np.pi * r / ntc)[nhc]  #node mass, segment length
                        def lookup(c, idx):   #u' of candidate pixels c (of the nodes idx): keys, u', found
                            kk = hk[idx] + c; ll = np.clip(np.searchsorted(uk, kk), 0, uk.size - 1)
                            return kk, upix[ll], uk[ll] == kk
                        def stretches(idx, uc):   #pixels of the stretch midpoints (lead, trail at 1/4, 3/4 of |u'|), |u'| / h
                            un = np.linalg.norm(uc, axis = 1); ud = uc / un[:, None]; h = hn[idx]; P = []
                            for f in (0.25, 0.75):
                                for s0 in (0.5, -0.5):
                                    pp = q[idx] + (s0 * h + f * un)[:, None] * ud; pp /= np.linalg.norm(pp, axis = 1)[:, None]
                                    P.append(hp.vec2pix(NSIDE, pp[:, 0], pp[:, 1], pp[:, 2]))
                            return np.stack(P, axis = 1), un / h
                        sgn  = np.array([0.5, -0.5, 0.5, -0.5])
                        Qkeys, Qw = [], []
                        #Candidates: the node's own pixel (with its u'), and any other pixel a stretch midpoint reaches with
                        #that u' (re-evaluated with its own u'_c; a pixel reached only through u'_c - u'_own is missed, a
                        #second-order omission). Nodes whose stretches stay in their own pixel contribute nothing.
                        idx0 = np.arange(nhc.size); kk0, u0, f0 = lookup(npix_, idx0)
                        f0  &= np.any(u0 != 0, axis = 1); idx0, kk0, u0 = idx0[f0], kk0[f0], u0[f0]
                        P0, a0 = stretches(idx0, u0)
                        Qkeys.append(kk0); Qw.append(wq[idx0] * a0 * ((P0 == npix_[idx0, None]) * sgn).sum(axis = 1))
                        for k in range(4):
                            ck  = P0[:, k]; new = ck != npix_[idx0]
                            for jj in range(k): new &= ck != P0[:, jj]
                            idx = idx0[new]; ck = ck[new]
                            if idx.size == 0: continue
                            kk, uc, fc = lookup(ck, idx); fc &= np.any(uc != 0, axis = 1)
                            idx, ck, kk, uc = idx[fc], ck[fc], kk[fc], uc[fc]
                            if idx.size == 0: continue
                            P, a = stretches(idx, uc)
                            Qkeys.append(kk); Qw.append(wq[idx] * a * ((P == ck[:, None]) * sgn).sum(axis = 1))
                        Qkeys = np.concatenate(Qkeys) if Qkeys else np.zeros(0, dtype = np.int64)
                        Qw    = np.concatenate(Qw) if Qw else np.zeros(0)
                        if Qkeys.size:
                            uk2, ik2 = np.unique(Qkeys, return_inverse = True)
                            l2  = np.clip(np.searchsorted(uk2, pk), 0, uk2.size - 1)
                            out['dQu'][sel] = np.where(uk2[l2] == pk, np.bincount(ik2, weights = Qw, minlength = uk2.size)[l2], 0.0) * q_unit
                return out

            #The correction's pairs extend 1.5 pixels beyond the cutout: the displacement applied at its edge (small but
            #not zero) moves mass across it, which the exactly transported profile places just outside. There the halo's
            #own offset is zero, as in the applied transport.
            H_corr = dict(H); H_corr['radius'] = H['radius'] + 1.5 * c_pixsize
            def chunk_correction(halos):
                pix, hid = self._chunk_pixels(halos, H_corr, NSIDE, min_pixels = 4)
                if self.correction_min_size > 0:
                    keep = c_use[np.asarray(halos)[hid]]; pix, hid = pix[keep], hid[keep]
                if pix.size == 0: return np.zeros(0, dtype = np.int64), np.zeros(0)
                x, y, z = [np.asarray(v, dtype = float) for v in hp.pix2vec(nside = NSIDE, ipix = pix)]
                hidx  = np.asarray(halos)[hid]
                ang   = np.arccos(np.clip(x*H['vec'][hidx, 0] + y*H['vec'][hidx, 1] + z*H['vec'][hidx, 2], -1, 1))
                incut = ang < H['radius'][hidx]                                     #pairs of the applied transport
                own   = offsets(halos, hid, x, y, z) * incut[:, None]
                inner = (ang * c_chi[hidx] < self.correction_epsilon * c_R[hidx]) | (ang < self.correction_inner_pixels * c_pixsize)
                #Sub-pixel sampling level of each pair: correction_level in the inner pixels (0 outside); with
                #correction_adaptive_level, finer in the pixels within max(2.5 R200c, 1 pixel) of a halo that is small
                #compared with the pixel (sample spacing ~ correction_adaptive_spacing R200c, at most level 6)
                lv = np.where(inner, c_lvl, 0)
                if self.correction_adaptive_level:
                    Rang = c_R[hidx] / c_chi[hidx]
                    lv_a = np.clip(np.ceil(np.log2(c_pixsize / (self.correction_adaptive_spacing * Rang))), c_lvl, 6).astype(int)
                    lv   = np.where(inner & (ang < np.maximum(2.5 * Rang, c_pixsize)), lv_a, lv)
                #Halos smaller than polar_max_size pixels: all their pixel masses from the polar quadrature (own and cross
                #terms alike); the others from sub-pixel samples
                polar  = (c_R[hidx] / c_chi[hidx] < self.polar_max_size * c_pixsize) if self.correction_polar else np.zeros(pix.size, dtype = bool)
                groups = [(np.where((lv == L) & ~polar)[0], int(L)) for L in np.unique(lv)]
                P0, Pb = np.zeros(pix.size), np.zeros(pix.size)
                for sel, lvl in groups:
                    if sel.size == 0: continue
                    P0[sel] = pixel_average(pix[sel], hidx[sel], lvl, 0)
                    Pb[sel] = pixel_average(pix[sel], hidx[sel], lvl, 1)
                psel = np.where(polar)[0]
                if self.correction_cross: #u' of each pair (for the cross term's translation)
                    tot = pix_offsets[pix]
                    u   = tot - own
                    if self.cross_los: #only the halos near this one in 3D move its one-halo mass (in its core, with cross_los_radius)
                        u2d  = u
                        core = np.ones(pix.size, dtype = bool) if (self.cross_los_radius is None or self.cross_los_weight) else ang * c_chi[hidx] < self.cross_los_radius * c_R[hidx]
                        cnt = np.where(core, los_ptr[hidx + 1] - los_ptr[hidx], 0)
                        u   = np.where(core[:, None], 0.0, u)
                        if cnt.sum() > 0:
                            rp  = np.repeat(np.arange(pix.size), cnt)
                            st  = np.repeat(los_ptr[hidx] - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())
                            ks  = los_k[st]
                            ak  = np.arccos(np.clip(x[rp]*H['vec'][ks, 0] + y[rp]*H['vec'][ks, 1] + z[rp]*H['vec'][ks, 2], -1, 1))
                            inc = ak < H['radius'][ks]
                            rp, ks = rp[inc], ks[inc]
                            if rp.size:
                                uk, ik = np.unique(ks, return_inverse = True)
                                np.add.at(u, rp, offsets(uk, ik, x[rp], y[rp], z[rp]))
                        if self.cross_los_weight: #ownership weighting: the halo's own fraction of the pixel's mass follows 3D
                            p1c = pixel_average_level(pix, hidx, 0, 2)
                            w   = (p1c / (p1c + c_bkg))[:, None]
                            u   = w * u + (1 - w) * u2d
                    if f_avg:
                        o_avg, d_avg = field_average(halos, hid, pix, x, y, z)
                        o_avg, d_avg = o_avg * incut[:, None], d_avg * incut
                        u_x, divu_x  = f_offsets[pix] - o_avg, f_div[pix, 0] - d_avg
                    else:
                        u_x = u
                if psel.size > 0:
                    pq = polar_quadrature(pix[psel], hidx[psel], u_x[psel] if self.correction_cross else None)
                    P0[psel], Pb[psel] = pq['P0'], pq['Pb']
                    if getattr(self, '_debug_polar', None) is not None: self._debug_polar.append((pix[psel], hidx[psel], pq['P0'], pq['Pb'])) #Diagnostics
                I     = I_shell[hidx] if I_shell is not None else 1.0
                #Whole-pixel transport of P0 by this halo's offset (pixels with no offset stay in place, as for the map)
                moved = np.any(own != 0, axis = 1)
                na    = np.stack(_vec2lonlat(np.stack([x, y, z], axis = 1) + own), axis = 1)
                cp, cw = hp.get_interp_weights(NSIDE, na[:, 0], na[:, 1], lonlat = True)
                cp, cw = cp.T.copy(), cw.T.copy()
                cp[~moved] = pix[~moved, None]; cw[~moved] = np.array([1.0, 0, 0, 0])
                dP    = I * (Pb - P0)
                if self.correction_mass_fix: #Net of the sampled own term (zero for exact pixel averages), removed in proportion to P0
                    dP = dP - (_per_group_sum(hid, dP) / np.maximum(_per_group_sum(hid, P0), 1e-300))[hid] * P0
                c_idx = [pix, cp.ravel()]
                c_val = [P0 + dP, -(P0[:, None] * cw).ravel()]
                if self.correction_background_total: #Undo this halo's whole-pixel transport of the background: + (W_h[b] - b)
                    c_idx += [cp.ravel(), pix]; c_val += [(c_bkg * cw).ravel(), np.full(pix.size, -c_bkg)]
                if self.correction_cross:
                    P1, Q0, Qu = np.zeros(pix.size), np.zeros(pix.size), np.zeros(pix.size)
                    for sel, lvl in groups:
                        if sel.size == 0: continue
                        P1[sel] = pixel_average(pix[sel], hidx[sel], lvl, 2)
                        Q0[sel] = pixel_average(pix[sel], hidx[sel], lvl, 3)
                        Qu[sel] = pixel_average(pix[sel], hidx[sel], lvl, 3, shift = u_x[sel])
                    if psel.size > 0:
                        P1[psel], Q0[psel], Qu[psel] = pq['P1'], pq['Q0'], pq['Q0'] + pq['dQu']
                    moved_t = np.any(tot != 0, axis = 1)
                    nt      = np.stack(_vec2lonlat(np.stack([x, y, z], axis = 1) + tot), axis = 1)
                    tp, tw  = hp.get_interp_weights(NSIDE, nt[:, 0], nt[:, 1], lonlat = True)
                    tp, tw  = tp.T.copy(), tw.T.copy()
                    tp[~moved_t] = pix[~moved_t, None]; tw[~moved_t] = np.array([1.0, 0, 0, 0])
                    #Compression by u (continuity: -Q div u), which the translation by u does not include. div u from a
                    #least-squares gradient of u over the 8 neighbours of the pixel within this halo's cutout
                    if f_avg and getattr(self, '_cross_div', 'analytic') == 'lsq': #Diagnostics: least-squares divergence of the averaged u'
                        divu = self._pair_divergence(NSIDE, pix, hidx, u_x, np.stack([x, y, z], axis = 1))
                    else:
                        divu = divu_x if f_avg else self._pair_divergence(NSIDE, pix, hidx, u, np.stack([x, y, z], axis = 1))
                    dQ      = Qu - Q0 - Q0 * divu
                    ex_idx, ex_val = [], []
                    if self.cross_transport == 'exact':
                        #Exact sampled transport within correction_epsilon: samples moved by own(sample) + u vs own(sample)
                        sel  = np.where(inner)[0]
                        if sel.size > 0:
                            Lx   = self.cross_level; n_ch = 4**Lx
                            ch   = (hp.ring2nest(NSIDE, pix[sel])[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                            cv   = np.stack(hp.pix2vec(NSIDE * 2**Lx, ch, nest = True), axis = 1)
                            hl   = np.repeat(hid[sel], n_ch); hg = np.repeat(hidx[sel], n_ch)
                            xs   = np.arccos(np.clip(np.einsum('ij,ij->i', cv, H['vec'][hg]), -1, 1)) * c_chi[hg] / c_R[hg]
                            pts  = [np.log(H['M'][hg]), c_zc[hg], np.log(np.clip(xs, 1e-3, None))]
                            mc   = np.exp(self._trilinear(tabs[2], (lnMg, zg, lnxg), pts)) * np.repeat(c_area * c_chi[hidx[sel]]**2 * q_unit, n_ch) / n_ch
                            oc   = offsets(halos, hl, cv[:, 0].copy(), cv[:, 1].copy(), cv[:, 2].copy())
                            uc   = np.repeat(u[sel], n_ch, axis = 0)
                            q1   = cv + oc + uc; q0 = cv + oc
                            i1, v1 = _fine_deposit(NSIDE, Lx, q1, mc); i0, v0 = _fine_deposit(NSIDE, Lx, q0, mc)
                            ex_idx, ex_val = [i1, i0], [v1, -v0]
                            P1[sel] = mc.reshape(sel.size, n_ch).sum(axis = 1) #Same sampled mass in the whole-pixel parts
                        dQ[inner] = 0.0
                    #Exact continuity conserves the halo's mass: remove the net of the truncated domain, in proportion to Q0
                    wQ      = Q0 * (~inner) if self.cross_transport == 'exact' else Q0
                    dQ     -= (_per_group_sum(hid, dQ) / np.maximum(_per_group_sum(hid, wQ), 1e-300))[hid] * wQ
                    #Diagnostics (`_cross_parts`): 'exact' keeps only the exact part (dQ), 'whole' only the whole-pixel part
                    #(W_own - W_tot of P1), 'nocomp' drops the compression term from dQ
                    parts   = getattr(self, '_cross_parts', 'all')
                    if parts == 'nocomp':
                        dQ += Q0 * divu
                        dQ -= (_per_group_sum(hid, dQ) / np.maximum(_per_group_sum(hid, wQ), 1e-300))[hid] * wQ
                    W1      = 0.0 if parts == 'exact' else 1.0
                    dQ      = 0.0 * dQ if parts == 'whole' else dQ
                    if self.cross_min_size > 0: #Only halos resolved by the pixels
                        res = (c_R[hidx] / c_chi[hidx] >= self.cross_min_size * c_pixsize).astype(float)
                        dQ  = dQ * res; W1 = W1 * res[:, None]
                    c_idx  += [pix, tp.ravel(), cp.ravel()] + ex_idx
                    c_val  += [dQ, -(W1 * P1[:, None] * tw).ravel(), (W1 * P1[:, None] * cw).ravel()] + ex_val
                    if keep_1h: c_idx += [pix + orig_map.size]; c_val += [P1] #Diagnostics: the model one-halo mass map
                return np.concatenate(c_idx), np.concatenate(c_val)

            keep_1h    = bool(getattr(self, 'keep_offsets', False) and self.correction_cross)
            correction = _zeros(orig_map.size * (2 if keep_1h else 1), n_threads)
            for c_idx, c_val in self._run_chunks(chunk_correction, self._halo_chunks(H, NSIDE), 'Model correction'):
                if c_idx.size > 0: _add_at(correction, c_idx, c_val)
            if self.correction_background_total: #The background's whole-pixel transport, once, with the total offsets: - (W_tot[b] - b)
                moved_all = np.where(np.any(pix_offsets != 0, axis = 1))[0]
                for s0 in range(0, moved_all.size, 2_000_000):
                    mp  = moved_all[s0:s0 + 2_000_000]
                    na  = np.stack(_vec2lonlat(np.stack(hp.pix2vec(NSIDE, mp), axis = 1) + pix_offsets[mp]), axis = 1)
                    tp, tw = hp.get_interp_weights(NSIDE, na[:, 0], na[:, 1], lonlat = True)
                    _add_at(correction, np.concatenate([tp.T.ravel(), mp]), np.concatenate([-(c_bkg * tw.T).ravel(), np.full(mp.size, c_bkg)]))
            if keep_1h:
                self.model_1h_map = np.array(correction[orig_map.size:])
                correction = correction[:orig_map.size]

            if self.correction_tracers is not None:
                #Correction-only halos (not displaced): one-halo cross term under the total offset
                main = self.HaloLightConeCatalog
                self.HaloLightConeCatalog = self.correction_tracers
                try:
                    Ht = self._halo_table(cosmo, D_a, [])
                finally:
                    self.HaloLightConeCatalog = main
                Rt   = _halo_radius(self.mass_def, cosmo, Ht['M'], Ht['a'])
                Ht['radius'] = Rt * max(self.tracer_epsilon, self.correction_epsilon) / Ht['D']
                t_R, t_chi = Rt / Ht['a'], Ht['D'] / Ht['a']
                lnMt = np.log(Ht['M']); zt = 1/Ht['a'] - 1
                lnMgt = np.linspace(lnMt.min(), lnMt.max(), 16) if lnMt.max() > lnMt.min() else lnMt.min() + np.zeros(2)
                zgt   = np.linspace(zt.min(), zt.max(), 3) if zt.max() > zt.min() else zt.min() + np.zeros(2)
                tabt  = np.zeros([lnMgt.size, zgt.size, lnxg.size])
                for j, zz in enumerate(zgt):
                    a  = 1/(1 + zz)
                    Rg = _halo_radius(self.mass_def, cosmo, np.exp(lnMgt), np.full(lnMgt.shape, a)) / a
                    for i in range(lnMgt.size):
                        S = np.asarray(self.model.DMO.DarkMatter.projected(cosmo, np.exp(lnxg) * Rg[i], np.exp(lnMgt[i]), a), dtype = float)
                        S = np.where(np.isfinite(S) & (S > 0), S, np.nan)
                        tabt[i, j] = np.log(np.where(np.isnan(S), np.nanmin(S), S))

                def tracer_average(pix, hidx, shift = None, lvl = None):
                    lvl   = c_lvl if lvl is None else lvl
                    n_ch  = 4**lvl
                    child = (hp.ring2nest(NSIDE, pix)[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                    cv    = np.stack(hp.pix2vec(NSIDE * 2**lvl, child, nest = True), axis = 1)
                    hs    = np.repeat(hidx, n_ch)
                    if shift is not None: cv = cv - np.repeat(shift, n_ch, axis = 0)
                    cosg  = np.einsum('ij,ij->i', cv, Ht['vec'][hs]) / np.sqrt(np.einsum('ij,ij->i', cv, cv))
                    xs    = np.arccos(np.clip(cosg, -1, 1)) * t_chi[hs] / t_R[hs]
                    pts   = [np.log(Ht['M'][hs]), 1/Ht['a'][hs] - 1, np.log(np.clip(xs, 1e-3, None))]
                    unit  = c_area * t_chi[hidx]**2 * q_unit
                    return np.exp(self._trilinear(tabt, (lnMgt, zgt, lnxg), pts)).reshape(pix.size, n_ch).mean(axis = 1) * unit

                def chunk_tracers_exact(halos):
                    #Exact sampled transport of the halos' one-halo profiles by the total offsets (within correction_epsilon)
                    pix, hid = self._chunk_pixels(halos, Ht, NSIDE, min_pixels = 4)
                    if pix.size == 0: return np.zeros(0, dtype = np.int64), np.zeros(0)
                    tot  = pix_offsets[pix]
                    keep = np.any(tot != 0, axis = 1)
                    pix, hid, tot = pix[keep], hid[keep], tot[keep]
                    if pix.size == 0: return np.zeros(0, dtype = np.int64), np.zeros(0)
                    hidx = np.asarray(halos)[hid]
                    vec  = np.stack(hp.pix2vec(NSIDE, pix), axis = 1)
                    L    = self.tracer_level; n_ch = 4**L
                    child = (hp.ring2nest(NSIDE, pix)[:, None] * n_ch + np.arange(n_ch)[None, :]).ravel()
                    cv    = np.stack(hp.pix2vec(NSIDE * 2**L, child, nest = True), axis = 1)
                    hs    = np.repeat(hidx, n_ch)
                    xs    = np.arccos(np.clip(np.einsum('ij,ij->i', cv, Ht['vec'][hs]), -1, 1)) * t_chi[hs] / t_R[hs]
                    pts   = [np.log(Ht['M'][hs]), 1/Ht['a'][hs] - 1, np.log(np.clip(xs, 1e-3, None))]
                    mc    = np.exp(self._trilinear(tabt, (lnMgt, zgt, lnxg), pts)) * np.repeat(c_area * t_chi[hidx]**2 * q_unit, n_ch) / n_ch
                    P1    = mc.reshape(pix.size, n_ch).sum(axis = 1)
                    #Total offset at each sample: bilinear interpolation of the pixel offsets
                    th, ph = hp.vec2ang(cv)
                    ip, iw = hp.get_interp_weights(NSIDE, th, ph)
                    uc    = np.einsum('kn,kni->ni', iw, pix_offsets[ip])
                    q     = cv + uc; q /= np.linalg.norm(q, axis = 1)[:, None]
                    tgt, mcd = _fine_deposit(NSIDE, L, q, mc)
                    nt    = np.stack(_vec2lonlat(vec + tot), axis = 1)
                    tp, tw = hp.get_interp_weights(NSIDE, nt[:, 0], nt[:, 1], lonlat = True)
                    #[T_tot(P1)] - [WP_tot(P1)]
                    return np.concatenate([tgt, tp.T.ravel()]), np.concatenate([mcd, -(P1[:, None] * tw.T).ravel()])

                def chunk_tracers(halos):
                    pix, hid = self._chunk_pixels(halos, Ht, NSIDE, min_pixels = 4)
                    if pix.size == 0: return np.zeros(0, dtype = np.int64), np.zeros(0)
                    tot  = pix_offsets[pix]
                    keep = np.any(tot != 0, axis = 1)
                    pix, hid, tot = pix[keep], hid[keep], tot[keep]
                    if pix.size == 0: return np.zeros(0, dtype = np.int64), np.zeros(0)
                    hidx = np.asarray(halos)[hid]
                    vec  = np.stack(hp.pix2vec(NSIDE, pix), axis = 1)
                    ang  = np.arccos(np.clip(np.einsum('ij,ij->i', vec, Ht['vec'][hidx]), -1, 1))
                    inner = ang * t_chi[hidx] < self.correction_epsilon * t_R[hidx]
                    P1, Qu = np.zeros(pix.size), np.zeros(pix.size)
                    for sel, lvl in [(np.where(inner)[0], c_lvl), (np.where(~inner)[0], 0)]:
                        if sel.size == 0: continue
                        P1[sel] = tracer_average(pix[sel], hidx[sel], lvl = lvl)
                        Qu[sel] = tracer_average(pix[sel], hidx[sel], shift = tot[sel], lvl = lvl)
                    divu = self._pair_divergence(NSIDE, pix, hidx, tot, vec)
                    T    = Qu - P1 * divu
                    #Exact continuity conserves the halo's mass: remove the net of the truncated domain, in proportion to P1
                    T   -= (_per_group_sum(hid, T - P1) / np.maximum(_per_group_sum(hid, P1), 1e-300))[hid] * P1
                    nt   = np.stack(_vec2lonlat(vec + tot), axis = 1)
                    tp, tw = hp.get_interp_weights(NSIDE, nt[:, 0], nt[:, 1], lonlat = True)
                    #[T_tot(P1) - P1] - [WP_tot(P1) - P1]
                    return np.concatenate([pix, tp.T.ravel()]), np.concatenate([T, -(P1[:, None] * tw.T).ravel()])

                if self.tracer_transport == 'exact': Ht['radius'] = Rt * self.correction_epsilon / Ht['D']
                fn = chunk_tracers_exact if self.tracer_transport == 'exact' else chunk_tracers
                for c_idx, c_val in self._run_chunks(fn, self._halo_chunks(Ht, NSIDE), 'Tracer correction'):
                    if c_idx.size > 0: _add_at(correction, c_idx, c_val)

        #Only select regions with non-zero map-values. Zero value pixels don't matter.
        #Pixels split into tracers are handled separately below.
        p_pix   = _nonzero(orig_map, n_threads) #np.where(orig_map != 0)[0], in threaded blocks
        if t_count is not None: p_pix = p_pix[t_count[p_pix] == 0]

        #Reassign each displaced pixel to the four pixels around its new position. Done in chunks of pixels
        #(threaded if n_jobs > 1) that are regridded in order, so the result does not depend on n_jobs.
        #Pixels that no halo displaced keep their value exactly, instead of being interpolated at their own
        #center, where healpy's weights are not exactly (1, 0, 0, 0): up to ~1e-10 of the value (most near the
        #poles, where angles from unit vectors lose precision) used to leak to the neighbouring pixels.
        def chunk_weights(pix):
            moved, offset, moved_values, fixed, fixed_values = _split_moved(pix, pix_offsets, orig_map)
            new_vec = np.stack( hp.pix2vec(NSIDE, moved), axis = 1) + offset
            new_ang = np.stack( _vec2lonlat(new_vec), axis = 1) #As hp.vec2ang(new_vec, lonlat = True)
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
                    ang = np.stack(_vec2lonlat(t_vec[sel] + t_offsets[sel]), axis = 1)
                    c_pix, c_weight = hp.get_interp_weights(NSIDE * 2**L, ang[:, 0], ang[:, 1], lonlat = True)
                    coarse = hp.nest2ring(NSIDE, hp.ring2nest(NSIDE * 2**L, c_pix) >> (2*L)) #Parent pixels of the map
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

        cosmo = _runner_cosmology(self.cosmo)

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

        self.Tracer_model   = Tracer_model
        self.Mtot_model     = Mtot_model
        self.background_val = background_val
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

        cosmo = _runner_cosmology(self.cosmo)

        orig_map = self.LightconeShell.map
        new_map  = np.zeros(orig_map.shape, dtype = np.float64) #One map-sized allocation (zeros_like().astype() made two)
        NSIDE    = self.LightconeShell.NSIDE
        pixarea  = hp.nside2pixarea(NSIDE, degrees = False)

        assert self.LightconeShell.redshift is not None, "The LightconeShell must have a redshift to use PaintProfilesAnisShell"

        #Include the shell redshift because the catalog can be empty or span a narrower redshift range.
        #Assume we never use z > 30.
        z_m = max(np.max(self.HaloLightConeCatalog.cat['z'], initial = 0.0), self.LightconeShell.redshift)
        z_t = np.linspace(0, z_m + 0.1, 1000)
        D_a = interpolate.CubicSpline(z_t, ccl.angular_diameter_distance(cosmo, 1/(1 + z_t)))
        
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
        a_shell = 1/(1 + self.LightconeShell.redshift)
        dL = (2 * _get_parameter(self.Mtot_model, 'proj_cutoff')) * a_shell #Factor of 2 since proj_cutoff == Lproj/2
        dD = D_a(self.LightconeShell.redshift)
        dV = pixarea * ((dD + dL/2)**3 - np.clip(dD - dL/2, 0, None)**3) / 3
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
            r    = r_sep/H['a'][halos][hid]
            area = pixarea * H['D'][halos][hid]**2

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
        Mfrac    = np.divide(dV * drho_m, Mtot_map, out = np.zeros_like(Mtot_map), where = Mtot_map > 0)
        Mfrac   *= orig_map
        Mfrac   *= self.background_val * self.global_tracer_fraction #The background, Bkg
        #Same pixel-size factor as the halo terms above, using the shell's distance
        if self.include_pixel_size: Mfrac *= (pixarea * dD**2)
        new_map += Mfrac

        new_map  = new_map.reshape(orig_map.shape)

        return new_map
