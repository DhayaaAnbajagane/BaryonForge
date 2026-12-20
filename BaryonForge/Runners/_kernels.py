"""
Numba kernels of the HEALPix runners, in order: the kernels the runners call (the pairs' pixels and their displacement, the
whole-pixel transport), the kernels of BaryonifyShell's model correction (the per-chunk correction `_correction_pairs`, the
halos near each other in 3D, the background term) and their internals (the polar quadrature of the pixel masses, the divergence
of u, the deposits), ports of the HEALPix (RING) geometry that healpy wraps, and elementary functions inlined in the
correction's kernels. The kernels are compiled at import (`_precompile`), from numba's cache after the first time.

The HEALPix ports follow healpix_cxx's T_Healpix_Base (pix2loc, ring2xyf, xyf2ring, xyf2loc, neighbors, boundaries,
get_interpol, query_disc) line by line, and agree with healpy (tests/test_kernels.py).
"""

import numpy as np
from numba import njit

from ._chunks import _bucket_of


_JRLL     = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype = np.int64)
_JPLL     = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype = np.int64)
_NB_X     = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype = np.int64) #neighbour offsets (healpy order: SW, W, NW, N, NE, E, SE, S)
_NB_Y     = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype = np.int64)
_EDGE_NB  = np.array([2, 0, 6, 4], dtype = np.int64)   #the neighbour across each pixel edge (hp_corners N-W, W-S, S-E, E-N: NW, SW, SE, NE)
_NB_FACE  = np.array([[ 8,  9, 10, 11, -1, -1, -1, -1, 10, 11,  8,  9],
                      [ 5,  6,  7,  4,  8,  9, 10, 11,  9, 10, 11,  8],
                      [-1, -1, -1, -1,  5,  6,  7,  4, -1, -1, -1, -1],
                      [ 4,  5,  6,  7, 11,  8,  9, 10, 11,  8,  9, 10],
                      [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11],
                      [ 1,  2,  3,  0,  0,  1,  2,  3,  5,  6,  7,  4],
                      [-1, -1, -1, -1,  7,  4,  5,  6, -1, -1, -1, -1],
                      [ 3,  0,  1,  2,  3,  0,  1,  2,  4,  5,  6,  7],
                      [ 2,  3,  0,  1, -1, -1, -1, -1,  0,  1,  2,  3]], dtype = np.int64)
_NB_SWAP  = np.array([[0, 0, 3], [0, 0, 6], [0, 0, 0], [0, 0, 5], [0, 0, 0], [5, 0, 0], [0, 0, 0], [6, 0, 0], [3, 0, 0]], dtype = np.int64)
_PIO4     = 7.85398163397448309616E-1   #(the inline elementary functions)
_MOREBITS = 6.123233995736765886130E-17


#=======================================================================================================================
#Kernels of the runners: pixel geometry of the pairs, the displacement of a pixel, the whole-pixel transport
#=======================================================================================================================


@njit(nogil = True, cache = True)
def _discs(nside, hvec, radius, halos, min_pixels, rt0, rt1, rt2, rt3):
    """The pixels within the cutout (radius) of every halo in `halos` (hp_query_disc), each halo's in increasing order and halos in
    order; a halo with fewer than min_pixels uses the 4 pixels of HEALPix interpolation at its centre. Returns pixels and the
    chunk-local halo index of each (as DefaultRunner._chunk_pixels)."""

    cnt = np.empty(halos.size, dtype = np.int64)
    dum = np.empty(0, dtype = np.int64)

    for i in range(halos.size):
        h      = halos[i]
        cnt[i] = hp_query_disc(nside, hvec[h, 0], hvec[h, 1], hvec[h, 2], radius[h], dum, False)
        if cnt[i] < min_pixels: cnt[i] = 4

    pix = np.empty(cnt.sum(), dtype = np.int64)
    hid = np.empty(cnt.sum(), dtype = np.int64)
    tp  = np.empty(4, dtype = np.int64)
    tw  = np.empty(4)
    a   = 0

    for i in range(halos.size):
        h = halos[i]

        if cnt[i] == 4 and hp_query_disc(nside, hvec[h, 0], hvec[h, 1], hvec[h, 2], radius[h], dum, False) < min_pixels:
            hp_interp_tab(nside, hvec[h, 0], hvec[h, 1], hvec[h, 2], rt0, rt1, rt2, rt3, tp, tw)
            for k in range(4): pix[a + k] = tp[k]
        else:
            hp_query_disc(nside, hvec[h, 0], hvec[h, 1], hvec[h, 2], radius[h], pix[a:a + cnt[i]], True)

        hid[a:a + cnt[i]] = i
        a += cnt[i]

    return pix, hid


@njit(nogil = True, cache = True)
def _pix_vectors(nside, pix, x, y, z):
    """The unit vector (x, y, z) of each pixel centre (healpy.pix2vec), computed once per distinct pixel."""

    upix, uid = _unique_pixels(pix)
    u         = np.empty((upix.size, 3))
    for q in range(upix.size): u[q, 0], u[q, 1], u[q, 2] = hp_pix2vec(nside, upix[q])
    for n in range(pix.size):  x[n], y[n], z[n] = u[uid[n], 0], u[uid[n], 1], u[uid[n], 2]


@njit(nogil = True, cache = True)
def _pair_vectors(nside, pix, hidx, hvec, x, y, z, ang):
    """The unit vector (x, y, z) of each pair's pixel centre (healpy.pix2vec, once per distinct pixel) and its angle from the
    pair's halo hidx (arccos of the clipped dot product)."""

    _pix_vectors(nside, pix, x, y, z)

    for n in range(pix.size):
        h      = hidx[n]
        ang[n] = np.arccos(min(max(x[n] * hvec[h, 0] + y[n] * hvec[h, 1] + z[n] * hvec[h, 2], -1.0), 1.0))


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
def _unit_vector_shift(x, y, z, hid, hvec, D, r, disp):
    """
    Change of each pixel's unit vector when its position moves by `disp` along its separation from its halo (`hid`), with
    the position, the separation and its length `r` as in `_pair_geometry` (offsets that are not finite, eg. for a pixel at
    the halo center, are set to zero). Same arithmetic, in the same order, as the numpy expressions it replaces.
    """

    P   = x.size
    out = np.empty((P, 3))

    for i in range(P):
        h          = hid[i]
        d          = D[h]
        px, py, pz = x[i]*d, y[i]*d, z[i]*d
        dx, dy, dz = px - hvec[h, 0]*d, py - hvec[h, 1]*d, pz - hvec[h, 2]*d

        ox = disp[i] * (dx / r[i])
        oy = disp[i] * (dy / r[i])
        oz = disp[i] * (dz / r[i])
        ox = ox if np.isfinite(ox) else 0.0
        oy = oy if np.isfinite(oy) else 0.0
        oz = oz if np.isfinite(oz) else 0.0

        nx, ny, nz = px + ox, py + oy, pz + oz
        norm       = np.sqrt((nx*nx + ny*ny) + nz*nz)
        out[i, 0], out[i, 1], out[i, 2] = nx/norm - x[i], ny/norm - y[i], nz/norm - z[i]

    return out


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
        for j in range(child_pix.shape[1]):
            hmap[child_pix[i, j]] += child_weights[i, j] * parent_pix_vals[i]
    return hmap


@njit(nogil = True, cache = True)
def _moved_pixels(offsets):
    """The rows of `offsets` (pixels) with a non-zero offset (as np.where(np.any(offsets != 0, axis = 1))[0])."""

    m = 0

    for p in range(offsets.shape[0]):
        if offsets[p, 0] != 0.0 or offsets[p, 1] != 0.0 or offsets[p, 2] != 0.0: m += 1
    out = np.empty(m, dtype = np.int64)
    m   = 0

    for p in range(offsets.shape[0]):
        if offsets[p, 0] != 0.0 or offsets[p, 1] != 0.0 or offsets[p, 2] != 0.0: out[m] = p; m += 1
    return out


#=======================================================================================================================
#Kernels of BaryonifyShell's model correction: the per-chunk correction, 
#the halos near each in 3D, the background term, tables
#=======================================================================================================================


@njit(nogil = True, cache = True)
def _correction_pairs(nside, pix, hseg, hvec, lnM, zc, R_ang, xr, R2, unit, bk, polar, quad, own, Pnp, cum,
                      lnMg, zg, lnxg, du, dln, c_bkg, q_unit, rt0, rt1, rt2, rt3, ang, px, py, pz, idx, val, p1h, core, upush,
                      bounds, count, cubic):
    """
    The model correction of BaryonifyShell for one chunk of (halo, pixel) pairs, sorted by halo and, within a halo, by pixel
    (halo h: pairs hseg[h]..hseg[h + 1]). Per halo (unit vector hvec, log mass lnM, second table coordinate zc, angular R200c
    R_ang, chi / R200c xr, R200c^2 R2, map units per table mass unit = pixel area chi^2 q_unit unit, background bk, polar flag):
    the pixel masses (the polar quadrature `_polar_halo` of its pairs flagged `quad`, for the polar halos, else the given
    Pnp = P0, Pb, P1 of the pair) and the deposits of each pair: its pixel (Pb - c_bkg), and the deposit of its pixel by its
    own offset ((c_bkg - P0 + P1) times the nw weights, nw = 4 for the bilinear deposit, 16 with `cubic`, as the map's
    transport), with the pixel term folded into the entry of its own pixel. The pair's one-halo pixel mass P1 is written to
    p1h: its transport by the total offset (-W_tot[P1]) is done once for all halos, with the map's (BaryonifyShell). The cores'
    motion by the other halos (the cross term), for the pairs core (sorted indices, all in the quadrature), with the other
    halos' push upush of every pair: the own-moved one-halo mass crossing each edge of a core pixel (`_edge_flux`), moved by
    the mean push of the pixels on either side, from the upwind pixel (none from a pixel outside the core, whose one-halo mass
    the other halos do not push); each edge once. The non-zero deposits are written to idx, val (size 1 + nw per pair, 5 more
    per core pair; combined per pixel for each halo), and counted in count[b + 1] for the range b of their pixel (`bounds`, the accumulating threads' ranges; not counted for a single range);
    returns their number.
    """

    n    = pix.size
    nh   = hseg.size - 1
    inv  = (bounds.size - 1) / (12 * nside * nside)
    x0   = np.exp(lnxg[0])
    lnx0 = lnxg[0]
    dlx  = lnxg[1] - lnxg[0]
    vec  = np.empty((n, 3))

    res = np.empty(4)
    nb  = np.empty(8, dtype = np.int64)
    iv  = np.empty((8, 2))
    cp  = np.empty(16, dtype = np.int64)

    cw   = np.empty(16)
    nw   = 16 if cubic else 4
    e1   = np.empty(3)
    e2   = np.empty(3)
    nmax = 0
    nd   = 0

    for h in range(nh): nmax = max(nmax, hseg[h + 1] - hseg[h])
    psn = np.empty((nmax, 4))
    ddn = np.empty((nmax, 4))
    rg  = np.empty((nmax, 3))
    PX  = np.empty((nmax, 4))                                              #the polygons (a halo's pairs in the quadrature): corners in the
    PY  = np.empty((nmax, 4))                                              #gnomonic plane, the move of the matter at each edge,
    DX  = np.empty((nmax, 4))                                              #the mass crossing it, the pixel across it and if
    DY  = np.empty((nmax, 4))                                              #that pixel is in the core
    fl  = np.empty((nmax, 4))
    nbe = np.empty((nmax, 4), dtype = np.int64)
    nbc = np.empty((nmax, 4), dtype = np.bool_)
    raw = np.empty((4, nmax))

    P    = np.empty((3, nmax))
    pair = np.empty(nmax, dtype = np.int64)                                #each polygon's pair (in the halo), each pair's polygon
    poly = np.empty(nmax, dtype = np.int64)                                #(-1: not in the quadrature)
    gu   = np.empty((n, 2))                                                #the pairs' push in their halo's gnomonic plane
    isc  = np.zeros(n, dtype = np.bool_)
    for c in range(core.size): isc[core[c]] = True
    cseg = np.searchsorted(core, hseg)                                     #halo h's core pairs: core[cseg[h]:cseg[h + 1]]

    #A hash of the pixels of a halo's deposits, which are combined per pixel (its pairs deposit into overlapping pixels)
    hsz = 1
    while hsz < 2 * (1 + nw + 5) * nmax: hsz *= 2
    hk, hpos, hts = np.full(hsz, -1, dtype = np.int64), np.empty(hsz, dtype = np.int64), np.empty(hsz, dtype = np.int64)
    hmask = hsz - 1

    #The corners of the quadrature's pixels, once per pixel (pairs of neighbouring halos share pixels): a hash of the pixels;
    #je counts the quadrature's pairs of the previous halos (their index in uid)
    ucrn, uid = _chunk_corners(nside, pix[quad])
    je        = 0

    for j in range(n): vec[j, 0], vec[j, 1], vec[j, 2] = px[j], py[j], pz[j]   #the pixel centres (_pair_vectors)

    for h in range(nh):
        a, b = hseg[h], hseg[h + 1]
        m    = b - a
        ne   = 0

        for jj in range(m):
            poly[jj] = -1
            if quad[a + jj]: poly[jj] = ne; pair[ne] = jj; ne += 1
            if not (polar[h] and quad[a + jj]):
                for k in range(3): P[k, jj] = Pnp[k, a + jj]

        if ne > 0:
            #The quadrature's pixel corners in the halo's gnomonic plane, the polar quadrature
            hv = hvec[h]

            if abs(hv[2]) < 0.9: rx, ry, rz = 0.0, 0.0, 1.0
            else:                rx, ry, rz = 1.0, 0.0, 0.0
            e1[0], e1[1], e1[2] = hv[1]*rz - hv[2]*ry, hv[2]*rx - hv[0]*rz, hv[0]*ry - hv[1]*rx
            nn = np.sqrt(e1[0]**2 + e1[1]**2 + e1[2]**2)

            for i in range(3): e1[i] /= nn
            e2[0], e2[1], e2[2] = hv[1]*e1[2] - hv[2]*e1[1], hv[2]*e1[0] - hv[0]*e1[2], hv[0]*e1[1] - hv[1]*e1[0]
            rmax = 0.0

            for i in range(ne):
                crn  = ucrn[uid[je + i]]
                cmax = 0.0

                for k in range(4):
                    cv       = crn[k, 0]*hv[0] + crn[k, 1]*hv[1] + crn[k, 2]*hv[2]
                    PX[i, k] = (crn[k, 0]*e1[0] + crn[k, 1]*e1[1] + crn[k, 2]*e1[2]) / cv
                    PY[i, k] = (crn[k, 0]*e2[0] + crn[k, 1]*e2[1] + crn[k, 2]*e2[2]) / cv
                    cmax     = max(cmax, np.hypot(PX[i, k], PY[i, k]))

                DX[i, :], DY[i, :] = 0.0, 0.0
                rmax = max(rmax, np.arctan(cmax))
            je += ne

            #The cross term: the pairs' push in the gnomonic plane (the projection's derivative at the pixel centre), if the halo
            #has a core pair; the move at each edge of a core pixel: the mean of the two pixels' (each edge once: between two
            #core pixels, by the one with the lower pixel index)
            if cseg[h + 1] > cseg[h]:
                for j in range(a, b):
                    cv = vec[j, 0]*hv[0] + vec[j, 1]*hv[1] + vec[j, 2]*hv[2]
                    X  = (vec[j, 0]*e1[0] + vec[j, 1]*e1[1] + vec[j, 2]*e1[2]) / cv
                    Y  = (vec[j, 0]*e2[0] + vec[j, 1]*e2[1] + vec[j, 2]*e2[2]) / cv
                    uh = upush[j, 0]*hv[0] + upush[j, 1]*hv[1] + upush[j, 2]*hv[2]
                    gu[j, 0] = (upush[j, 0]*e1[0] + upush[j, 1]*e1[1] + upush[j, 2]*e1[2] - X * uh) / cv
                    gu[j, 1] = (upush[j, 0]*e2[0] + upush[j, 1]*e2[1] + upush[j, 2]*e2[2] - Y * uh) / cv

            for c in range(cseg[h], cseg[h + 1]):
                j, i = core[c], poly[core[c] - a]
                hp_neighbours(nside, pix[j], nb)

                for e in range(4):
                    q         = nb[_EDGE_NB[e]]
                    jq        = _seg_find(pix, a, b, q)
                    nbe[i, e] = q
                    nbc[i, e] = jq >= 0 and isc[jq]
                    if nbc[i, e] and q < pix[j]: continue                  #(counted by the other core pixel)
                    if jq < 0: DX[i, e], DY[i, e] = gu[j, 0], gu[j, 1]
                    else:      DX[i, e], DY[i, e] = 0.5 * (gu[j, 0] + gu[jq, 0]), 0.5 * (gu[j, 1] + gu[jq, 1])

            raw[:, :ne] = 0.0
            fl[:ne]     = 0.0
            _polar_halo(du, dln, R_ang[h], rmax + du, cum, _axis_weight(lnMg, lnM[h]), _axis_weight(zg, zc[h]), x0, lnx0, dlx, xr[h], R2[h],
                        PX[:ne], PY[:ne], DX[:ne], DY[:ne], raw[:, :ne], fl, psn, ddn, rg, iv, res)

            for i in range(ne if polar[h] else 0):                         #(the pixel masses of the polar halos)
                P[0, pair[i]] = (raw[0, i] + bk[h]) * q_unit
                P[1, pair[i]] = (raw[1, i] + bk[h]) * q_unit
                P[2, pair[i]] = raw[2, i] * q_unit

        nd0 = nd

        for jj in range(m):
            j      = a + jj
            p1h[j] = P[2, jj]
            v0     = P[1, jj] - c_bkg                                  #the pixel term
            a_o    = c_bkg - P[0, jj] + P[2, jj]                       #the own-offset deposit's mass
            _deposit_weights(nside, pix[j], vec[j, 0], vec[j, 1], vec[j, 2], own[j], rt0, rt1, rt2, rt3, cp, cw, cubic)

            for q in range(nw):
                v = a_o * cw[q]
                if (v0 != 0.0) and (cp[q] == pix[j]):
                    v += v0; v0 = 0.0
                if v != 0.0: idx[nd] = cp[q]; val[nd] = v; nd += 1
            if v0 != 0.0: idx[nd] = pix[j]; val[nd] = v0; nd += 1

        #the cross term of the core pairs: the mass crossing each edge, into (or, from a core pixel, out of) the edge neighbour
        for c in range(cseg[h], cseg[h + 1]):
            j, i = core[c], poly[core[c] - a]
            out  = 0.0

            for e in range(4):
                f = fl[i, e] * q_unit
                if f < 0.0 and not nbc[i, e]: f = 0.0                       #(no inflow from outside the core)
                if f != 0.0:
                    idx[nd] = nbe[i, e]; val[nd] = f; nd += 1
                    out    += f
            if out != 0.0: idx[nd] = pix[j]; val[nd] = -out; nd += 1

        #the halo's deposits combined per pixel, in place (each pixel's entry where it first appears)
        nu = nd0
        for q in range(nd0, nd):
            p = idx[q]
            s = (p * 2654435761) & hmask
            while hk[s] != -1 and hk[s] != p: s = (s + 1) & hmask
            if hk[s] == -1:
                hk[s] = p; hpos[s] = nu; hts[nu - nd0] = s
                idx[nu] = p; val[nu] = val[q]; nu += 1
            else:
                val[hpos[s]] += val[q]
        for q in range(nu - nd0): hk[hts[q]] = -1
        nd = nu

        #the halo's deposits counted in the threads' ranges (after they are written: counting inside the writes slows the kernel)
        if bounds.size > 2:
            for q in range(nd0, nd): count[_bucket_of(idx[q], bounds, bounds.size - 1, inv) + 1] += 1

    return nd


@njit(nogil = True, cache = True)
def _cell_neighbours(pos, reach, order, cstart, cell, dims, j0, j1, count, out, ptr):
    """
    For halos j in [j0, j1): the halos k with |pos_k - pos_j| < reach_k (k != j), from the cells (side >= max reach) around j's
    cell: halos sorted by cell (order), cell c holding order[cstart[c]:cstart[c + 1]], cell[j] = (ix, iy, iz) of halo j. With
    count = True, ptr[j] = their number; else written to out[ptr[j]:ptr[j + 1]] in increasing k.
    """

    for j in range(j0, j1):
        m = ptr[j] if not count else 0

        for dx in range(-1, 2):
            cx = cell[j, 0] + dx
            if cx < 0 or cx >= dims[0]: continue

            for dy in range(-1, 2):
                cy = cell[j, 1] + dy
                if cy < 0 or cy >= dims[1]: continue

                for dz in range(-1, 2):
                    cz = cell[j, 2] + dz
                    if cz < 0 or cz >= dims[2]: continue
                    c = (cx * dims[1] + cy) * dims[2] + cz

                    for q in range(cstart[c], cstart[c + 1]):
                        k = order[q]
                        if k == j: continue
                        d2 = (pos[k, 0] - pos[j, 0])**2 + (pos[k, 1] - pos[j, 1])**2 + (pos[k, 2] - pos[j, 2])**2

                        if d2 < reach[k]**2:
                            if not count: out[m] = k
                            m += 1

        if count: ptr[j] = m
        else:
            #increasing k (insertion sort; few neighbours)
            for a in range(ptr[j] + 1, m):
                v, b = out[a], a

                while b > ptr[j] and out[b - 1] > v:
                    out[b] = out[b - 1]; b -= 1
                out[b] = v


@njit(nogil = True, cache = True)
def _table_at_centres(tab, lnMg, zg, lnxg, vec, lnM, zc, xr, unit, hidx, x, y, z, out):
    """exp of the log-profile table tab (on lnMg, zg, lnxg) at each pixel centre (x, y, z) of halo hidx (trilinear in
    (log M, z, log x) on the regular grids, clamped), times the halo's unit."""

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
def _table_at_x(tab, lnMg, zg, lnxg, lnM, zc, lx, out):
    """exp of the log table tab (on lnMg, zg, lnxg) at (lnM[n], zc[n], lx) for every n (trilinear on the regular
    grids, clamped): eg. the background of each halo's tables (lx at the largest radius)."""

    k0, k1, f2 = _axis_weight(lnxg, lx)

    for n in range(lnM.size):
        i0, i1, f0 = _axis_weight(lnMg, lnM[n])
        j0, j1, f1 = _axis_weight(zg, zc[n])
        v = ((1 - f0) * ((1 - f1) * ((1 - f2) * tab[i0, j0, k0] + f2 * tab[i0, j0, k1]) + f1 * ((1 - f2) * tab[i0, j1, k0] + f2 * tab[i0, j1, k1])) +
             f0 * ((1 - f1) * ((1 - f2) * tab[i1, j0, k0] + f2 * tab[i1, j0, k1]) + f1 * ((1 - f2) * tab[i1, j1, k0] + f2 * tab[i1, j1, k1])))
        out[n] = np.exp(v)


#=======================================================================================================================
#The correction's internals: the polar quadrature (rings, arc fractions, pixel geometry), the divergence of u, deposits
#=======================================================================================================================


@njit(nogil = True, cache = True)
def _polar_halo(du, dln, R_ang, rmax, cum, wM, wz, x0, lnx0, dlx, xr, R2, PX, PY, DX, DY, out, flux, psn, ddn, rg, iv, res):
    """
    The polar quadrature of one halo: its rings (log-spaced from 1e-3 R200c until du apart, then uniform, to rmax) with masses
    from the enclosed-mass tables cum (4, M, z, x; on log x from x0, spacing dlx) at the halo's mass and second coordinate
    (bilinear weights wM, wz: lower node, upper node, fraction), and out[k, j] += the masses of its pairs j (pixel
    corners PX[j], PY[j] in its gnomonic plane). For each edge e with a move (DX[j, e], DY[j, e]) != 0 of the matter at it:
    flux[j, e] = the mass of table 3 crossing it outward (`_edge_flux`). psn, ddn, rg, iv, res: work
    arrays.
    """

    #Ring edges: log-spaced from 1e-3 R200c until a quarter pixel apart (by multiplication), then uniform
    r0   = 1e-3 * R_ang
    top  = min(max(du / dln, r0), rmax)
    nlog = np.int64(np.ceil((np.log(top) - np.log(r0)) / dln)) if top > r0 else 0

    if nlog > 0:
        q        = np.exp(dln)
        edges    = np.empty(1 + nlog + max(np.int64(np.ceil((rmax - r0 * np.exp((nlog - 1) * dln)) / du)), 0))
        edges[0] = 0.0
        edges[1] = r0

        for i in range(1, nlog): edges[1 + i] = edges[i] * q
        last = edges[nlog]
        nuni = edges.size - 1 - nlog
        for i in range(nuni): edges[1 + nlog + i] = last + du + i * du
    else:
        nuni  = max(np.int64(np.ceil((rmax + du) / du)), 0)
        edges = np.empty(nuni)
        for i in range(nuni): edges[i] = i * du

    #Each pair's pixel: edge normals and radial range about the halo
    np_h = PX.shape[0]

    for j in range(np_h):
        _poly_normals(PX[j], PY[j], psn[j], ddn[j])
        rg[j, 0], rg[j, 1], rg[j, 2] = _poly_range(PX[j], PY[j], ddn[j])

    #Ring radii in the gnomonic plane; the rings inside every pixel's inscribed circle (or nearer than its distance) are only
    #counted whole, so their masses are only needed through the prefix sums, which are the enclosed masses at the edges (and
    #the ring holding that radius, for the edge fluxes). A translated edge's distance is at most |u'| less than the pixel's
    nr  = edges.size - 1
    rho = np.empty(nr)
    for i in range(nr): rho[i] = _tan_small(np.sqrt(edges[i] * edges[i + 1]) if edges[i] > 0 else 0.5 * edges[i + 1])

    rneed = 1e300
    for j in range(np_h):
        for e in range(4): rneed = min(rneed, max(rg[j, 0], rg[j, 1]) - np.hypot(DX[j, e], DY[j, e]))
    ilo   = max(np.searchsorted(rho, rneed, side = 'right') - 1, 0) if np_h > 0 else nr
    cum_m = np.zeros((nr + 1, 4))
    mr    = np.zeros((nr, 4))
    nx    = cum.shape[3]

    for i in range(ilo, nr + 1):   #the enclosed masses of the 4 tables (linear in log x; as x^2 inside the first node)
        xx = edges[i] * xr

        if xx < x0:
            for k in range(4): cum_m[i, k] = _node_value(cum, k, 0, wM, wz) * (xx / x0)**2 * R2
        else:
            t  = min(max((np.log(xx) - lnx0) / dlx, 0.0), nx - 1 - 1e-9)
            i0 = np.int64(t)
            i1 = min(i0 + 1, nx - 1)
            for k in range(4): cum_m[i, k] = (_node_value(cum, k, i0, wM, wz) * (1 - (t - i0)) + _node_value(cum, k, i1, wM, wz) * (t - i0)) * R2

    for i in range(ilo, nr):
        for k in range(4): mr[i, k] = cum_m[i + 1, k] - cum_m[i, k]

    #The edge fluxes only need the rings holding the one-halo mass (it is truncated within a few R200c): those up to where the
    #remaining |mass| of table 3 is below 1e-7 of its total; their edges' radii in the gnomonic plane
    n3, tail, tot3 = nr, 0.0, abs(cum_m[nr, 3]) if nr > 0 else 0.0
    for i in range(ilo, nr): tot3 = max(tot3, abs(cum_m[i + 1, 3]))

    while n3 > ilo and tail + abs(mr[n3 - 1, 3]) < 1e-7 * tot3:
        tail += abs(mr[n3 - 1, 3])
        n3   -= 1

    rb = np.empty(n3 + 1)
    for i in range(n3 + 1): rb[i] = np.tan(edges[i])

    for j in range(np_h):
        _ring_sums(rho, mr, cum_m, psn[j], ddn[j], iv, rg[j, 0], rg[j, 1], rg[j, 2], 0, 4, n3, res)
        for k in range(4): out[k, j] += res[k]

        for e in range(4):
            if DX[j, e] != 0.0 or DY[j, e] != 0.0: flux[j, e] = _edge_flux(PX[j], PY[j], e, DX[j, e], DY[j, e], rb, mr, n3)


@njit(nogil = True, cache = True)
def _edge_flux(px, py, e, dx, dy, rb, mr, n3):
    """
    The mass of table 3 crossing the edge e of the convex quadrilateral (px, py) outward (negative: inward) when the matter at
    the edge moves by d = (dx, dy): (n_e . d) times the line integral of the surface density along the edge shifted by -d/2
    (the middle of the strip that crosses it; second order in d). The density is each ring's mean (mass mr[i, 3] over its area,
    rings i < n3 between the gnomonic radii rb[i], rb[i + 1]), and the line integral is exact for it: each ring times the
    edge's length inside it.
    """

    un = _edge_shift(px, py, e, dx, dy)
    if un == 0.0: return 0.0

    ax, ay = px[e] - 0.5 * dx, py[e] - 0.5 * dy
    bx, by = px[(e + 1) % 4] - 0.5 * dx, py[(e + 1) % 4] - 0.5 * dy
    L      = max(np.hypot(bx - ax, by - ay), 1e-300)
    tx, ty = (bx - ax) / L, (by - ay) / L
    s0     = tx * ax + ty * ay                                             #the edge's ends along it, from the foot of the
    s1     = s0 + L                                                        #perpendicular from the halo centre
    d2     = max(ax * ax + ay * ay - s0 * s0, 0.0)                         #squared distance of the edge's line

    rmin = np.sqrt(d2 + (0.0 if s0 <= 0.0 <= s1 else min(s0 * s0, s1 * s1)))
    rmax = np.sqrt(max(ax * ax + ay * ay, bx * bx + by * by))
    i0   = max(np.searchsorted(rb, rmin, side = 'right') - 1, 0)
    i1   = min(np.searchsorted(rb, rmax, side = 'left'), n3)
    I    = 0.0

    for i in range(i0, i1):
        ra2, rb2 = rb[i] * rb[i], rb[i + 1] * rb[i + 1]
        if rb2 <= d2: continue
        sa, sb = np.sqrt(max(ra2 - d2, 0.0)), np.sqrt(rb2 - d2)            #the ring along the line: |s| in [sa, sb]
        ln     = max(min(s1, sb) - max(s0, sa), 0.0) + max(min(s1, -sa) - max(s0, -sb), 0.0)
        I     += mr[i, 3] * ln / (np.pi * (rb2 - ra2))

    return un * I


@njit(nogil = True, cache = True, inline = 'always')
def _node_value(cum, k, ix, wM, wz):
    """Table k of cum at radius node ix, bilinear in the (mass, second coordinate) nodes with weights wM, wz (lower node, upper
    node, fraction)."""

    iM, iM1, fM = wM
    iz, iz1, fz = wz
    return (1 - fM) * ((1 - fz) * cum[k, iM, iz, ix] + fz * cum[k, iM, iz1, ix]) + fM * ((1 - fz) * cum[k, iM1, iz, ix] + fz * cum[k, iM1, iz1, ix])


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
def _arc_fraction(rho, psi, d, iv):
    """
    Fraction of the circle of radius rho about the origin inside the convex quadrilateral of edge normals (psi, d): the full
    circle less the union of the arcs outside each edge's line (centred on its normal, half-width arccos(d / rho)). iv is a
    work array (8, 2).
    """

    n  = 0
    TP = 2 * np.pi

    for e in range(4):
        de = d[e]
        if de >= rho:  continue
        if de <= -rho: return 0.0

        a = _acos_c(de / rho)
        s = psi[e] - a
        if s < 0:   s += TP                                                     #psi in [-pi, pi], a in [0, pi]
        if s >= TP: s -= TP
        t = s + 2*a

        if t > TP:
            iv[n, 0] = s;   iv[n, 1] = TP;     n += 1
            iv[n, 0] = 0.0; iv[n, 1] = t - TP; n += 1
        else:
            iv[n, 0] = s; iv[n, 1] = t; n += 1

    if n == 0: return 1.0
    if n == 1: return max(1.0 - (iv[0, 1] - iv[0, 0]) / TP, 0.0)

    for i in range(1, n):                                                       #insertion sort of the arcs by start
        j = i

        while j > 0 and iv[j - 1, 0] > iv[j, 0]:
            a0, a1       = iv[j - 1, 0], iv[j - 1, 1]
            iv[j - 1, 0] = iv[j, 0]; iv[j - 1, 1] = iv[j, 1]
            iv[j, 0]     = a0;       iv[j, 1]     = a1
            j           -= 1

    tot, cs, ce = 0.0, iv[0, 0], iv[0, 1]

    for i in range(1, n):
        if iv[i, 0] <= ce:
            if iv[i, 1] > ce: ce = iv[i, 1]
        else:
            tot += ce - cs; cs, ce = iv[i, 0], iv[i, 1]

    return max(1.0 - (tot + ce - cs) / TP, 0.0)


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
        psi[e] = _atan2_c(ny, nx)
        d[e]   = nx * x0 + ny * y0


@njit(nogil = True, cache = True)
def _poly_range(px, py, d):
    """Radial range of the quadrilateral (px, py) about the origin, with d its edge distances (_poly_normals): the distance
    to it (0 if the origin is inside), the radius of the largest circle about the origin inside it (0 if outside), and the
    farthest corner."""

    inside = d[0] > 0 and d[1] > 0 and d[2] > 0 and d[3] > 0
    dmax2  = 0.0
    for e in range(4): dmax2 = max(dmax2, px[e]*px[e] + py[e]*py[e])           #squared distances, one root each

    if inside: return 0.0, min(min(d[0], d[1]), min(d[2], d[3])), np.sqrt(dmax2)
    dmin2 = 1e300

    for e in range(4):
        x0, y0 = px[e], py[e]
        dx, dy = px[(e + 1) % 4] - x0, py[(e + 1) % 4] - y0
        t      = min(max(-(x0*dx + y0*dy) / max(dx*dx + dy*dy, 1e-300), 0.0), 1.0)
        qx, qy = x0 + t*dx, y0 + t*dy
        dmin2  = min(dmin2, qx*qx + qy*qy)

    return np.sqrt(dmin2), 0.0, np.sqrt(dmax2)


@njit(nogil = True, cache = True)
def _edge_shift(px, py, e, dx, dy):
    """n_e . (dx, dy) for the outward unit normal n_e of edge e of the convex quadrilateral (px, py) (as _poly_normals)."""

    sgn    = 1.0 if ((px[1] - px[0]) * (py[2] - py[0]) - (py[1] - py[0]) * (px[2] - px[0])) > 0 else -1.0
    ex, ey = px[(e + 1) % 4] - px[e], py[(e + 1) % 4] - py[e]
    L      = max(np.sqrt(ex*ex + ey*ey), 1e-300)
    return sgn * (ey * dx - ex * dy) / L


@njit(nogil = True, cache = True)
def _seg_find(pix, a, b, q):
    """Index of pixel q in the sorted pix[a:b], or -1."""

    lo, hi = a, b

    while lo < hi:
        mid = (lo + hi) >> 1

        if pix[mid] < q: lo = mid + 1
        else:            hi = mid

    return lo if (lo < b and pix[lo] == q) else -1


@njit(nogil = True, cache = True)
def _deposit_weights(nside, pix, x, y, z, off, rt0, rt1, rt2, rt3, cp, cw, cubic = False):
    """Deposit of the pixel pix (centre x, y, z) displaced by the unit-vector offset off: its 4 pixels and bilinear weights, or with
    `cubic` its 16 pixels and cubic weights (`hp_interp_cubic`; cp, cw of size 16); a pixel with no offset stays in place (weights
    1, 0, ...), as in the map's transport."""

    if off[0] == 0.0 and off[1] == 0.0 and off[2] == 0.0:
        for k in range(16 if cubic else 4):
            cp[k] = pix; cw[k] = 0.0
        cw[0] = 1.0
        return

    if cubic: hp_interp_cubic(nside, x + off[0], y + off[1], z + off[2], rt0, rt1, rt2, rt3, cp, cw)
    else:     hp_interp_tab(nside, x + off[0], y + off[1], z + off[2], rt0, rt1, rt2, rt3, cp, cw, True)


@njit(nogil = True, cache = True)
def _map_weights_cubic(nside, pix, offsets, rt0, rt1, rt2, rt3, c_pix, c_w):
    """The map's transport with the cubic deposit: the 16 pixels and weights (c_pix, c_w of shape (n, 16)) of the moved pixels pix,
    each at its centre displaced by offsets[pix]."""

    for j in range(pix.size):
        p       = pix[j]
        x, y, z = hp_pix2vec(nside, p)
        hp_interp_cubic(nside, x + offsets[p, 0], y + offsets[p, 1], z + offsets[p, 2], rt0, rt1, rt2, rt3, c_pix[j], c_w[j])


@njit(nogil = True, cache = True)
def _chunk_corners(nside, pix):
    """The corners (hp_corners, inline sin and cos) of the distinct pixels among pix, and the index of each pixel's corners."""

    upix, uid = _unique_pixels(pix)
    ucrn      = np.empty((upix.size, 4, 3))
    for q in range(upix.size): hp_corners(nside, upix[q], ucrn[q], True)
    return ucrn, uid


@njit(nogil = True, cache = True)
def _unique_pixels(pix):
    """The distinct pixels among pix (in order of first appearance) and the index of each pixel among them: an
    open-addressing hash (pairs of neighbouring halos share pixels)."""

    size = 1
    while size < 2 * pix.size: size *= 2
    keys = np.full(size, -1, dtype = np.int64)
    slot = np.empty(size, dtype = np.int64)
    uid  = np.empty(pix.size, dtype = np.int64)
    upix = np.empty(pix.size, dtype = np.int64)
    nu   = 0

    for j in range(pix.size):
        p = pix[j]
        k = (p * 0x9E3779B1) & (size - 1)
        while keys[k] != -1 and keys[k] != p: k = (k + 1) & (size - 1)

        if keys[k] == -1:
            keys[k] = p; slot[k] = nu; upix[nu] = p; nu += 1
        uid[j] = slot[k]

    return upix[:nu], uid


@njit(nogil = True, cache = True)
def _axis_weight(g, x):
    """Lower node and weight of x on the regular grid g, clamped."""

    step = g[1] - g[0]
    t    = 0.0 if step == 0 else min(max((x - g[0]) / step, 0.0), g.size - 1 - 1e-9)
    i    = np.int64(t)
    return i, min(i + 1, g.size - 1), t - i


#=======================================================================================================================
#HEALPix (RING) geometry: ports of healpix_cxx's T_Healpix_Base
#=======================================================================================================================


@njit(nogil = True, cache = True)
def hp_pix2vec(nside, pix):
    """Unit vector of the centre of RING pixel pix (healpy.pix2vec)."""

    npix          = 12 * nside * nside
    ncap          = 2 * nside * (nside - 1)
    fact2         = 4.0 / npix
    fact1         = (nside << 1) * fact2
    sth, have_sth = 0.0, False

    if pix < ncap:
        iring = (1 + _isqrt(1 + 2 * pix)) >> 1
        iphi  = (pix + 1) - 2 * iring * (iring - 1)
        tmp   = (iring * iring) * fact2
        z     = 1.0 - tmp

        if z > 0.99: sth = np.sqrt(tmp * (2.0 - tmp)); have_sth = True
        phi = (iphi - 0.5) * (0.5 * np.pi) / iring
    elif pix < npix - ncap:
        nl4   = 4 * nside
        ip    = pix - ncap
        tmp   = ip // nl4
        iring = tmp + nside
        iphi  = ip - nl4 * tmp + 1
        fodd  = 1.0 if ((iring + nside) & 1) else 0.5
        z     = (2 * nside - iring) * fact1
        phi   = (iphi - fodd) * np.pi * 0.75 * fact1
    else:
        ip    = npix - pix
        iring = (1 + _isqrt(2 * ip - 1)) >> 1
        iphi  = 4 * iring + 1 - (ip - 2 * iring * (iring - 1))
        tmp   = (iring * iring) * fact2
        z     = tmp - 1.0

        if z < -0.99: sth = np.sqrt(tmp * (2.0 - tmp)); have_sth = True
        phi = (iphi - 0.5) * (0.5 * np.pi) / iring

    if not have_sth: sth = np.sqrt((1.0 - z) * (1.0 + z))
    return sth * np.cos(phi), sth * np.sin(phi), z


@njit(nogil = True, cache = True)
def hp_neighbours(nside, pix, out):
    """The 8 neighbours of RING pixel pix (healpy.get_all_neighbours order: SW, W, NW, N, NE, E, SE, S; -1 if none) into out."""

    ix, iy, face = _ring2xyf(nside, pix)
    nsm1         = nside - 1

    if ix > 0 and ix < nsm1 and iy > 0 and iy < nsm1:
        for m in range(8): out[m] = _xyf2ring(nside, ix + _NB_X[m], iy + _NB_Y[m], face)
        return

    for i in range(8):
        x, y  = ix + _NB_X[i], iy + _NB_Y[i]
        nbnum = 4

        if x < 0:
            x += nside; nbnum -= 1
        elif x >= nside:
            x -= nside; nbnum += 1

        if y < 0:
            y += nside; nbnum -= 3
        elif y >= nside:
            y -= nside; nbnum += 3

        f = _NB_FACE[nbnum, face]

        if f >= 0:
            bits = _NB_SWAP[nbnum, face >> 2]
            if bits & 1: x = nside - x - 1
            if bits & 2: y = nside - y - 1
            if bits & 4: x, y = y, x
            out[i] = _xyf2ring(nside, x, y, f)
        else:
            out[i] = -1


@njit(nogil = True, cache = True)
def hp_corners(nside, pix, out, fast = False):
    """The 4 corners of RING pixel pix (healpy.boundaries with step = 1: N, W, S, E) into out[k, 0:3]; with `fast`, with the
    inline sin and cos (within ~1 ulp of healpy's)."""

    ix, iy, face = _ring2xyf(nside, pix)
    dc           = 0.5 / nside
    xc           = (ix + 0.5) / nside
    yc           = (iy + 0.5) / nside
    out[0, 0], out[0, 1], out[0, 2] = _xyf2vec(xc + dc, yc + dc, face, fast)
    out[1, 0], out[1, 1], out[1, 2] = _xyf2vec(xc - dc, yc + dc, face, fast)
    out[2, 0], out[2, 1], out[2, 2] = _xyf2vec(xc - dc, yc - dc, face, fast)
    out[3, 0], out[3, 1], out[3, 2] = _xyf2vec(xc + dc, yc - dc, face, fast)


@njit(nogil = True, cache = True)
def hp_interp_tab(nside, x, y, z, rstart, rnpix, rtheta, rshift, pix, wgt, fast = False):
    """The 4 pixels and bilinear weights of HEALPix interpolation at the direction (x, y, z) (healpy.get_interp_weights, RING),
    into pix and wgt, with the rings' start pixel, size, colatitude and shift from tables (hp_ring_tables); with `fast`, with
    the inline atan2 (within ~1 ulp of healpy's)."""

    npix = 12 * nside * nside
    r    = np.sqrt(x*x + y*y + z*z)
    cz   = z / r

    if fast: theta, phi = _atan2_c(np.sqrt(x*x + y*y), z), _atan2_c(y, x)
    else:    theta, phi = np.arctan2(np.sqrt(x*x + y*y), z), np.arctan2(y, x)
    if phi < 0: phi += 2 * np.pi
    az = abs(cz)

    if az <= 2.0 / 3.0:
        ir1 = np.int64(nside * (2 - 1.5 * cz))
    else:
        ir1 = np.int64(nside * np.sqrt(3 * (1 - az)))
        if cz <= 0: ir1 = 4 * nside - ir1 - 1

    ir2            = ir1 + 1
    theta1, theta2 = 0.0, 0.0

    if ir1 > 0:
        sp, nr, theta1, shift = rstart[ir1], rnpix[ir1], rtheta[ir1], rshift[ir1]
        dphi = 2 * np.pi / nr
        tmp  = phi / dphi - 0.5 * shift
        i1   = np.int64(tmp) - 1 if tmp < 0 else np.int64(tmp)
        w1   = (phi - (i1 + 0.5 * shift) * dphi) / dphi
        i2   = i1 + 1

        if i1 < 0:   i1 += nr
        if i2 >= nr: i2 -= nr
        pix[0] = sp + i1; pix[1] = sp + i2
        wgt[0] = 1 - w1;  wgt[1] = w1

    if ir2 < 4 * nside:
        sp, nr, theta2, shift = rstart[ir2], rnpix[ir2], rtheta[ir2], rshift[ir2]
        dphi = 2 * np.pi / nr
        tmp  = phi / dphi - 0.5 * shift
        i1   = np.int64(tmp) - 1 if tmp < 0 else np.int64(tmp)
        w1   = (phi - (i1 + 0.5 * shift) * dphi) / dphi
        i2   = i1 + 1

        if i1 < 0:   i1 += nr
        if i2 >= nr: i2 -= nr
        pix[2] = sp + i1; pix[3] = sp + i2
        wgt[2] = 1 - w1;  wgt[3] = w1

    if ir1 == 0:
        wtheta  = theta / theta2
        wgt[2] *= wtheta; wgt[3] *= wtheta
        fac     = (1 - wtheta) * 0.25
        wgt[0]  = fac; wgt[1] = fac; wgt[2] += fac; wgt[3] += fac

        pix[0] = (pix[2] + 2) & 3
        pix[1] = (pix[3] + 2) & 3
    elif ir2 == 4 * nside:
        wtheta  = (theta - theta1) / (np.pi - theta1)
        wgt[0] *= (1 - wtheta); wgt[1] *= (1 - wtheta)
        fac     = wtheta * 0.25
        wgt[0] += fac; wgt[1] += fac; wgt[2] = fac; wgt[3] = fac

        pix[2] = ((pix[0] + 2) & 3) + npix - 4
        pix[3] = ((pix[1] + 2) & 3) + npix - 4
    else:
        wtheta  = (theta - theta1) / (theta2 - theta1)
        wgt[0] *= (1 - wtheta); wgt[1] *= (1 - wtheta)
        wgt[2] *= wtheta;       wgt[3] *= wtheta


@njit(nogil = True, cache = True)
def hp_interp_cubic(nside, x, y, z, rstart, rnpix, rtheta, rshift, pix, wgt):
    """
    The 16 pixels and cubic (Catmull-Rom) weights at the direction (x, y, z) (RING), into pix and wgt: the 4 rings around it (the two
    bracketing rings of the bilinear weights, `hp_interp_tab`, and one more on each side), with weights in its fractional position
    between the bracketing rings, and on each ring the 4 pixels around its longitude, with weights in its fractional position along
    the ring. The weights sum to 1. Near the poles (a ring of the stencil missing, or with fewer than 8 pixels), the bilinear weights,
    padded with zero weights.
    """

    r     = np.sqrt(x*x + y*y + z*z)
    cz    = z / r
    theta = _atan2_c(np.sqrt(x*x + y*y), z)
    phi   = _atan2_c(y, x)
    if phi < 0: phi += 2 * np.pi
    az    = abs(cz)

    if az <= 2.0 / 3.0:
        ir1 = np.int64(nside * (2 - 1.5 * cz))
    else:
        ir1 = np.int64(nside * np.sqrt(3 * (1 - az)))
        if cz <= 0: ir1 = 4 * nside - ir1 - 1

    if (ir1 < 2) or (ir1 + 2 > 4 * nside - 1) or (rnpix[ir1 - 1] < 8) or (rnpix[ir1 + 2] < 8):
        hp_interp_tab(nside, x, y, z, rstart, rnpix, rtheta, rshift, pix, wgt, True)
        for k in range(4, 16):
            pix[k] = pix[0]; wgt[k] = 0.0
        return

    #Catmull-Rom weights of the rings ir1 - 1 .. ir1 + 2
    t  = (theta - rtheta[ir1]) / (rtheta[ir1 + 1] - rtheta[ir1])
    t2 = t * t; t3 = t2 * t
    a0, a1 = 0.5 * (-t + 2.0 * t2 - t3), 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3)
    a2, a3 = 0.5 * (t + 4.0 * t2 - 3.0 * t3), 0.5 * (-t2 + t3)

    for q in range(4):
        aq   = a0 if q == 0 else (a1 if q == 1 else (a2 if q == 2 else a3))
        ir   = ir1 - 1 + q
        sp, nr, sh = rstart[ir], rnpix[ir], rshift[ir]
        dphi = 2 * np.pi / nr
        tmp  = phi / dphi - 0.5 * sh
        i1   = np.int64(tmp) - 1 if tmp < 0 else np.int64(tmp)
        s    = tmp - i1
        s2   = s * s; s3 = s2 * s

        for e in range(4):
            i = i1 - 1 + e
            if i < 0:     i += nr
            elif i >= nr: i -= nr
            b = 0.5 * (-s + 2.0 * s2 - s3) if e == 0 else (0.5 * (2.0 - 5.0 * s2 + 3.0 * s3) if e == 1 else
                (0.5 * (s + 4.0 * s2 - 3.0 * s3) if e == 2 else 0.5 * (-s2 + s3)))
            pix[4*q + e] = sp + i
            wgt[4*q + e] = aq * b


def hp_ring_tables(nside):
    """Start pixel, number of pixels, colatitude and shift of every ring 0..4 nside (for hp_interp_tab; rings 1..4 nside - 1)."""

    n     = 4 * nside + 1
    start = np.zeros(n, dtype = np.int64)
    npr   = np.zeros(n, dtype = np.int64)
    theta = np.zeros(n)
    shift = np.zeros(n, dtype = np.int64)

    for r in range(1, 4 * nside):
        start[r], npr[r], theta[r], s = _ring_info(nside, r)
        shift[r] = 1 if s else 0
    return start, npr, theta, shift


@njit(nogil = True, error_model = 'numpy', cache = True) #numpy semantics: 1/0 = inf at the poles, as healpix_cxx
def hp_query_disc(nside, vx, vy, vz, radius, out, write):
    """
    The RING pixels whose centres are within `radius` of the direction (vx, vy, vz), in increasing order (healpy.query_disc with
    inclusive = False; healpix_cxx query_disc_internal). Written to out if `write`; returns their number.
    """

    npix  = 12 * nside * nside
    n     = 0
    theta = np.arctan2(np.sqrt(vx*vx + vy*vy), vz)
    phi   = np.arctan2(vy, vx)
    if phi < 0: phi += 2 * np.pi

    if radius >= np.pi:
        if write:
            for p in range(npix): out[p] = p
        return npix

    cosr  = np.cos(radius)
    z0    = np.cos(theta)
    xa    = 1.0 / np.sqrt((1 - z0) * (1 + z0))
    rlat1 = theta - radius
    irmin = _ring_above(nside, np.cos(rlat1)) + 1

    if rlat1 <= 0 and irmin > 1:   #north pole in the disc
        sp, rp, sh = _ring_small(nside, irmin - 1)

        if write:
            for p in range(sp + rp): out[n + p] = p
        n += sp + rp

    rlat2 = theta + radius
    irmax = _ring_above(nside, np.cos(rlat2))

    for iz in range(irmin, irmax + 1):
        z    = _ring_z(nside, iz)
        x    = (cosr - z * z0) * xa
        ysq  = 1 - z * z - x * x
        dphi = 0.0 if ysq <= 0 else np.arctan2(np.sqrt(ysq), x)

        if dphi > 0:
            ipix1, nr, shifted = _ring_small(nside, iz)
            shift              = 0.5 if shifted else 0.0
            ipix2              = ipix1 + nr - 1
            ip_lo              = np.int64(np.floor(nr * (0.5 / np.pi) * (phi - dphi) - shift)) + 1
            ip_hi              = np.int64(np.floor(nr * (0.5 / np.pi) * (phi + dphi) - shift))

            if ip_lo <= ip_hi:
                if ip_hi >= nr: ip_lo -= nr; ip_hi -= nr

                if ip_lo < 0:
                    if write:
                        for p in range(ipix1, ipix1 + ip_hi + 1): out[n] = p; n += 1
                        for p in range(ipix1 + ip_lo + nr, ipix2 + 1): out[n] = p; n += 1
                    else:
                        n += (ip_hi + 1) + (ipix2 + 1 - (ipix1 + ip_lo + nr))
                else:
                    if write:
                        for p in range(ipix1 + ip_lo, ipix1 + ip_hi + 1): out[n] = p; n += 1
                    else:
                        n += ip_hi - ip_lo + 1

    if rlat2 >= np.pi and irmax + 1 < 4 * nside:   #south pole in the disc
        sp, rp, sh = _ring_small(nside, irmax + 1)

        if write:
            for p in range(sp, npix): out[n] = p; n += 1
        else:
            n += npix - sp

    return n


@njit(nogil = True, cache = True)
def _isqrt(v):
    """Integer square root of v (healpix_cxx isqrt)."""

    return np.int64(np.sqrt(v + 0.5))


@njit(nogil = True, cache = True)
def _ring2xyf(nside, pix):
    """The (ix, iy, face) of RING pixel pix (healpix_cxx ring2xyf)."""

    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    nl2  = 2 * nside

    if pix < ncap:
        iring  = (1 + _isqrt(1 + 2 * pix)) >> 1
        iphi   = (pix + 1) - 2 * iring * (iring - 1)
        kshift = 0
        nr     = iring
        face   = (iphi - 1) // nr
    elif pix < npix - ncap:
        ip     = pix - ncap
        tmp    = ip // (4 * nside)
        iring  = tmp + nside
        iphi   = ip - tmp * 4 * nside + 1
        kshift = (iring + nside) & 1
        nr     = nside
        ire    = tmp + 1

        irm  = nl2 + 1 - tmp
        ifm  = (iphi - (ire >> 1) + nside - 1) // nside
        ifp  = (iphi - (irm >> 1) + nside - 1) // nside
        face = (ifp | 4) if ifp == ifm else (ifp if ifp < ifm else ifm + 8)
    else:
        ip     = npix - pix
        iring  = (1 + _isqrt(2 * ip - 1)) >> 1
        iphi   = 4 * iring + 1 - (ip - 2 * iring * (iring - 1))
        kshift = 0
        nr     = iring
        iring  = 2 * nl2 - iring
        face   = (iphi - 1) // nr + 8

    irt = iring - ((2 + (face >> 2)) * nside) + 1
    ipt = 2 * iphi - _JPLL[face] * nr - kshift - 1
    if ipt >= nl2: ipt -= 8 * nside
    return (ipt - irt) >> 1, (-ipt - irt) >> 1, face


@njit(nogil = True, cache = True)
def _xyf2ring(nside, ix, iy, face):
    """The RING pixel of (ix, iy, face) (healpix_cxx xyf2ring)."""

    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    nl4  = 4 * nside
    jr   = (_JRLL[face] * nside) - ix - iy - 1

    if jr < nside:
        shifted = True; nr = 4 * jr; n_before = 2 * jr * (jr - 1)
    elif jr < 3 * nside:
        shifted = ((jr - nside) & 1) == 0; nr = 4 * nside; n_before = ncap + (jr - nside) * nr
    else:
        shifted = True; m = 4 * nside - jr; nr = 4 * m; n_before = npix - 2 * m * (m + 1)

    nr   >>= 2
    kshift = 0 if shifted else 1
    jp     = (_JPLL[face] * nr + ix - iy + 1 + kshift) // 2

    if jp < 1: jp += nl4
    return n_before + jp - 1


@njit(nogil = True, cache = True)
def _xyf2vec(x, y, face, fast):
    """Unit vector of the point (x, y) (continuous coordinates) of face `face` (healpix_cxx xyf2loc, loc2vec); fast: the inline
    sin / cos (`_sincos_c`) instead of libm's."""

    jr            = _JRLL[face] - x - y
    sth, have_sth = 0.0, False

    if jr < 1:
        nr  = jr
        tmp = nr * nr / 3.0
        z   = 1.0 - tmp
        if z > 0.99: sth = np.sqrt(tmp * (2.0 - tmp)); have_sth = True
    elif jr > 3:
        nr  = 4.0 - jr
        tmp = nr * nr / 3.0
        z   = tmp - 1.0
        if z < -0.99: sth = np.sqrt(tmp * (2.0 - tmp)); have_sth = True
    else:
        nr = 1.0
        z  = (2.0 - jr) * 2.0 / 3.0

    tmp = _JPLL[face] * nr + x - y
    if tmp < 0:  tmp += 8
    if tmp >= 8: tmp -= 8

    phi = 0.0 if nr < 1e-15 else (0.25 * np.pi * tmp) / nr
    if not have_sth: sth = np.sqrt((1.0 - z) * (1.0 + z))

    if fast: sp, cp = _sincos_c(phi)
    else:    sp, cp = np.sin(phi), np.cos(phi)
    return sth * cp, sth * sp, z


@njit(nogil = True, cache = True)
def _ring_info(nside, ring):
    """Start pixel, number of pixels, colatitude and shift of ring `ring` (healpix get_ring_info2)."""

    npix  = 12 * nside * nside
    ncap  = 2 * nside * (nside - 1)
    fact2 = 4.0 / npix
    fact1 = (nside << 1) * fact2
    north = 4 * nside - ring if ring > 2 * nside else ring

    if north < nside:
        tmp   = north * north * fact2
        theta = np.arctan2(np.sqrt(tmp * (2 - tmp)), 1 - tmp)
        nr    = 4 * north
        shift = True
        start = 2 * north * (north - 1)
    else:
        theta = np.arccos((2 * nside - north) * fact1)
        nr    = 4 * nside
        shift = ((north - nside) & 1) == 0
        start = ncap + (north - nside) * nr

    if north != ring:
        theta = np.pi - theta
        start = npix - start - nr
    return start, nr, theta, shift


@njit(nogil = True, cache = True)
def _ring_z(nside, ring):
    """z = cos(theta) of the centres of ring `ring` (healpix_cxx ring2z)."""

    fact2 = 4.0 / (12 * nside * nside)
    fact1 = (nside << 1) * fact2
    if ring < nside: return 1 - ring * ring * fact2

    if ring <= 3 * nside: return (2 * nside - ring) * fact1
    ring = 4 * nside - ring
    return ring * ring * fact2 - 1


@njit(nogil = True, cache = True)
def _ring_above(nside, z):
    """The ring just north of z = cos(theta) (healpix_cxx ring_above)."""

    az = abs(z)
    if az <= 2.0 / 3.0: return np.int64(nside * (2 - 1.5 * z))
    iring = np.int64(nside * np.sqrt(3 * (1 - az)))
    return iring if z > 0 else 4 * nside - iring - 1


@njit(nogil = True, cache = True)
def _ring_small(nside, ring):
    """Start pixel, number of pixels and shift of ring `ring` (healpix get_ring_info_small)."""

    if ring < nside: return 2 * ring * (ring - 1), 4 * ring, True
    if ring < 3 * nside: return 2 * nside * (nside - 1) + (ring - nside) * 4 * nside, 4 * nside, ((ring - nside) & 1) == 0
    m = 4 * nside - ring
    return 12 * nside * nside - 2 * m * (m + 1), 4 * m, True


#=======================================================================================================================
#Elementary functions inlined in the correction's kernels (Cephes' approximations, within ~1 ulp of libm's): their calls are a
#large part of the per-pair cost. Not used where results must equal healpy's (pixel centres, query_disc, whole pixels)
#=======================================================================================================================


@njit(nogil = True, cache = True, inline = 'always')
def _asin_c(x):
    """arcsin (Cephes asin)."""

    a = abs(x)

    if a > 0.625:
        zz = 1.0 - a
        p  = zz * ((((2.967721961301243206100E-3 * zz - 5.634242780008963776856E-1) * zz + 6.968710824104713396794E0) * zz
                    - 2.556901049652824852289E1) * zz + 2.853665548261061424989E1)

        q  = ((((zz - 2.194779531642920639778E1) * zz + 1.470656354026814941758E2) * zz - 3.838770957603691357202E2) * zz
              + 3.424398657913078477438E2)
        p  = p / q
        zz = np.sqrt(zz + zz)
        z  = _PIO4 - zz
        zz = zz * p - _MOREBITS
        z  = z - zz
        z  = z + _PIO4
    else:
        if a < 1.0e-8: return x
        zz = a * a
        p  = (((((4.253011369004428248960E-3 * zz - 6.019598008014123785661E-1) * zz + 5.444622390564711410273E0) * zz
                 - 1.626247967210700244449E1) * zz + 1.956261983317594739197E1) * zz - 8.198089802484824371615E0)

        q  = (((((zz - 1.474091372988853791896E1) * zz + 7.049610280856842141659E1) * zz - 1.471791292232726029859E2) * zz
               + 1.395105614657485689735E2) * zz - 4.918853881490881290097E1)
        z = a * (zz * p / q) + a

    return -z if x < 0 else z


@njit(nogil = True, cache = True, inline = 'always')
def _acos_c(x):
    """arccos (Cephes acos, from `_asin_c`)."""

    if x > 0.5: return 2.0 * _asin_c(np.sqrt(0.5 - 0.5 * x))
    z = _PIO4 - _asin_c(x)
    z = z + _MOREBITS
    return z + _PIO4


@njit(nogil = True, cache = True, inline = 'always')
def _atan_c(x):
    """arctan (Cephes atan)."""

    a = abs(x)

    if a > 2.41421356237309504880:
        y, f, t = 1.57079632679489661923, 1, -1.0 / a
    elif a <= 0.66:
        y, f, t = 0.0, 0, a
    else:
        y, f, t = _PIO4, 2, (a - 1.0) / (a + 1.0)

    z = t * t
    p = ((((-8.750608600031904122785E-1 * z - 1.615753718733365076637E1) * z - 7.500855792314704667340E1) * z
          - 1.228866684490136173410E2) * z - 6.485021904942025371773E1)

    q = (((((z + 2.485846490142306297962E1) * z + 1.650270098316988542046E2) * z + 4.328810604912902668951E2) * z
          + 4.853903996359136964868E2) * z + 1.945506571482613964425E2)
    z = z * p / q
    z = t * z + t

    if f == 2:   z += 0.5 * _MOREBITS
    elif f == 1: z += _MOREBITS
    y = y + z
    return -y if x < 0 else y


@njit(nogil = True, cache = True, inline = 'always')
def _atan2_c(y, x):
    """atan2(y, x), from `_atan_c`."""

    if x == 0.0:
        if y > 0: return 1.57079632679489661923
        if y < 0: return -1.57079632679489661923
        return 0.0

    z = _atan_c(y / x)
    if x < 0: z += 3.14159265358979323846 if y >= 0 else -3.14159265358979323846
    return z


@njit(nogil = True, cache = True, inline = 'always')
def _sincos_c(x):
    """(sin x, cos x) for moderate |x| (one range reduction to an octant)."""

    sgn = 1.0
    if x < 0: x = -x; sgn = -1.0
    y = np.floor(x / _PIO4)
    j = np.int64(y)

    if j & 1: j += 1; y += 1.0
    j  = j & 7
    z  = ((x - y * 7.85398125648498535156E-1) - y * 3.77489470793079817668E-8) - y * 2.69515142907905952645E-15
    zz = z * z
    sp = z + z * zz * (((((1.58962301576546568060E-10 * zz - 2.50507477628578072866E-8) * zz + 2.75573136213857245213E-6) * zz
                         - 1.98412698295895385996E-4) * zz + 8.33333333332211858878E-3) * zz - 1.66666666666666307295E-1)

    cp = 1.0 - 0.5 * zz + zz * zz * (((((-1.13585365213876817300E-11 * zz + 2.08757008419747316778E-9) * zz - 2.75573141792967388112E-7) * zz
                                       + 2.48015872888517045348E-5) * zz - 1.38888888888730564116E-3) * zz + 4.16666666666665929218E-2)

    if j == 0:   s, c = sp, cp
    elif j == 2: s, c = cp, -sp
    elif j == 4: s, c = -sp, -cp
    else:        s, c = -cp, sp

    return sgn * s, c


@njit(nogil = True, cache = True, inline = 'always')
def _tan_small(x):
    """tan x: its series to x^9 for |x| < 0.05 (error < 1e-17 relative), else np.tan."""

    if abs(x) >= 0.05: return np.tan(x)
    z = x * x
    return x * (1.0 + z * (1.0 / 3 + z * (2.0 / 15 + z * (17.0 / 315 + z * (62.0 / 2835)))))


def _precompile():
    """
    Compiles (or loads from numba's cache) the runners' kernels at import, for the argument types the runners call them
    with, so that no run pays for it: the transport kernels (both array orders of regrid_pixels_hpix), and the model
    correction's kernels.
    """

    from numba import types as T
    f, i8, b            = T.float64, T.int64, T.boolean
    f1, f2, f3, f4, f2F = T.float64[::1], T.float64[:, ::1], T.float64[:, :, ::1], T.float64[:, :, :, ::1], T.float64[::1, :]

    i1, i2, i2F = T.int64[::1], T.int64[:, ::1], T.int64[::1, :]
    b1          = T.boolean[::1]
    sigs = [(_pair_geometry,     (f1, f1, f1, i1, f2, f1, b)),
            (_unit_vector_shift, (f1, f1, f1, i1, f2, f1, f1, f1)),
            (_split_moved,       (i1, f2, f1)),
            (regrid_pixels_hpix, (f1, f1, i2, f2)),
            (regrid_pixels_hpix, (f1, f1, i2F, f2F)),
            (_table_at_centres,  (f3, f1, f1, f1, f2F, f1, f1, f1, f1, i1, f1, f1, f1, f1)),
            (_table_at_centres,  (f3, f1, f1, f1, f2, f1, f1, f1, f1, i1, f1, f1, f1, f1)),
            (_ring_info,         (i8, i8)),
            (_discs,             (i8, f2, f1, i1, i8, i1, i1, f1, i1)),
            (_pair_vectors,      (i8, i1, i1, f2, f1, f1, f1, f1)),
            (_pix_vectors,       (i8, i1, f1, f1, f1)),
            (_map_weights_cubic, (i8, i1, f2, i1, i1, f1, i1, i2, f2)),
            (_moved_pixels,      (f2,)),
            (_table_at_x,        (f3, f1, f1, f1, f1, f1, f, f1)),
            (_cell_neighbours,   (f2, f1, i1, i1, i2, i1, i8, i8, b, i1, i1)),
            (_correction_pairs,  (i8, i1, i1, f2, f1, f1, f1, f1, f1, f1, f1, b1, b1, f2, f2, f4, f1, f1, f1, f, f, f, f,
                                  i1, i1, f1, i1, f1, f1, f1, f1, i1, f1, f1, i1, f2, i1, i1, b))]

    for fn, s in sigs:
        try: fn.compile(s)
        except Exception: pass #compiled lazily at the first call instead


_precompile()
