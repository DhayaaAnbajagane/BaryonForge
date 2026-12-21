"""
Helpers shared by the HEALPix and grid runners (and `_zeros` by the snapshot runner): halos are processed in chunks (one model call per chunk, or
one per halo for models without a batched readout), optionally in threads, and their contributions are added
to the output in catalog order, so the result does not depend on the chunking or on the number of threads.
"""

import numpy as np
import joblib
from numba import njit
from collections import deque
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

from ..utils.misc import _batch_method


_SUM_BLOCKS = 64 #`_sum` adds the sums of this many blocks, whatever the number of threads, so its result does not depend on it


@njit(nogil = True, cache = True)
def _add_at(target, index, values):
    """`target[index[i]] += values[i]` for every i, in order. `target` is modified in place."""

    for i in range(index.size):
        target[index[i]] += values[i]
    return target


@njit(nogil = True, cache = True)
def _add_rows_at(target, index, values):
    """`target[index[i], :] += values[i, :]` for every i, in order. `target` is modified in place."""

    for i in range(index.size):
        for k in range(values.shape[1]):
            target[index[i], k] += values[i, k]
    return target


@njit(nogil = True, cache = True)
def _add_at_slice(target, index, values, a, b):
    """`_add_at` for the entries a..b - 1."""

    for i in range(a, b): target[index[i]] += values[i]
    return target


@njit(nogil = True, cache = True)
def _add_rows_at_slice(target, index, values, a, b):
    """`_add_rows_at` for the entries a..b - 1."""

    for i in range(a, b):
        for k in range(values.shape[1]): target[index[i], k] += values[i, k]
    return target


@njit(nogil = True, cache = True, inline = 'always')
def _bucket_of(j, bounds, n_buckets, inv):
    """The bucket b with bounds[b] <= j < bounds[b + 1]: the uniform guess (inv = n_buckets / size of the target), then moved to
    the neighbouring bucket if needed."""

    b = min(max(np.int64(j * inv), 0), n_buckets - 1)
    while b > 0 and j < bounds[b]:                  b -= 1
    while b < n_buckets - 1 and j >= bounds[b + 1]: b += 1
    return b


@njit(nogil = True, cache = True)
def _bucket_bounds(n_buckets, size):
    """The bounds of the `n_buckets` ranges of a target of `size` entries (bucket b: bounds[b] <= index < bounds[b + 1]), as
    `np.linspace(0, size, n_buckets + 1)`."""

    bounds = np.empty(n_buckets + 1, dtype = np.int64)
    for b in range(n_buckets): bounds[b] = np.int64(b * (size / n_buckets))
    bounds[n_buckets] = size
    return bounds


@njit(nogil = True, cache = True)
def _scatter_entries(index, values, n, bounds, count, size):
    """
    The first `n` (index, value) entries (values: 1D, or rows of a 2D array) sorted stably into the ranges of `bounds`
    (`_bucket_bounds` of a target of `size` entries), with count[b + 1] the number of entries in range b (count[0] = 0; eg.
    counted by the kernel that wrote them). Returns the sorted entries and the range starts (count, made cumulative).
    """

    n_buckets = bounds.size - 1
    inv       = n_buckets / size
    for b in range(n_buckets): count[b + 1] += count[b]

    order = np.empty(n, dtype = np.int64)
    fill  = count[:n_buckets].copy()

    for i in range(n):
        b = _bucket_of(index[i], bounds, n_buckets, inv); order[fill[b]] = i; fill[b] += 1
    return index[order], values[order], count


@njit(nogil = True, cache = True)
def _bucket_entries(index, values, n_buckets, size):
    """The (index, value) entries (values: 1D, or rows of a 2D array) sorted stably into `n_buckets` ranges of the target
    (`_bucket_bounds`). Returns the sorted entries and the bucket starts."""

    bounds = _bucket_bounds(n_buckets, size)
    count  = np.zeros(n_buckets + 1, dtype = np.int64)
    inv    = n_buckets / size

    for i in range(index.size): count[_bucket_of(index[i], bounds, n_buckets, inv) + 1] += 1
    return _scatter_entries(index, values, index.size, bounds, count, size)


@contextmanager
def _range_adder(n_threads, add_slice):
    """
    Yields `add(target, index, values, starts)`: the target split into `n_threads` ranges, each accumulated by its own thread
    in the order of the calls (`add_slice` for the entries starts[t]..starts[t + 1] - 1, already sorted into range t by
    `_bucket_entries` or `_scatter_entries`), so every entry receives its contributions in the original order whatever the
    threads' timing. `add` returns without waiting (the main thread goes on with the next chunk; at most 2 n_threads calls
    pending), and the context waits for all of them at its end.
    """

    queues  = [ThreadPoolExecutor(max_workers = 1) for t in range(n_threads)]
    pending = deque()

    def add(target, index, values, starts):
        #each range's entries to its own queue
        pending.append([queues[t].submit(add_slice, target, index, values, starts[t], starts[t + 1])
                        for t in range(n_threads) if starts[t + 1] > starts[t]])

        while len(pending) > 2 * n_threads:
            for f in pending.popleft(): f.result()

    try:
        yield add

        for futures in pending:
            for f in futures: f.result()
    finally:
        for q in queues: q.shutdown(wait = True)


@contextmanager
def _adder(n_threads):
    """
    Yields `add(target, index, values, starts)`, the same as `_add_at` (1D target); with `n_threads > 1`, the target is
    accumulated in `n_threads` ranges by separate threads (`_range_adder`; `starts` of the entries sorted into the ranges,
    ignored with one thread), and is complete at the end of the context. Every entry receives its contributions in the
    original order.
    """

    if n_threads == 1:
        yield lambda target, index, values, starts: _add_at(target, index, values)
        return

    with _range_adder(n_threads, _add_at_slice) as add:
        yield add


@contextmanager
def _row_adder(n_threads):
    """`_adder` for the rows of a 2D target (`_add_rows_at`)."""

    if n_threads == 1:
        yield lambda target, index, values, starts: _add_rows_at(target, index, values)
        return

    with _range_adder(n_threads, _add_rows_at_slice) as add:
        yield add


def _in_blocks(function, size, n_threads):
    """`[function(t, lo, hi)]` for the `n_threads` blocks t (bounds lo, hi of `np.linspace(0, size, n_threads + 1)`) of a
    target of `size` entries, run at once in threads if `n_threads > 1`."""

    bounds = np.linspace(0, size, n_threads + 1).astype(np.int64)
    if n_threads == 1: return [function(0, 0, size)]

    with ThreadPoolExecutor(max_workers = n_threads) as pool:
        return list(pool.map(lambda t: function(t, bounds[t], bounds[t + 1]), range(n_threads)))


@njit(nogil = True, cache = True)
def _fill_zeros(flat, lo, hi):
    """`flat[lo:hi] = 0`."""

    for i in range(lo, hi): flat[i] = 0.0
    return flat


def _zeros(shape, n_threads):
    """
    `np.zeros(shape)`, with the memory written by `n_threads` threads at once if `n_threads > 1`. Freshly
    allocated pages are otherwise mapped when first written, one page fault at a time, which for map-sized
    arrays filled pixel by pixel in the (serial) accumulation took a large part of the threaded runs.
    """

    if n_threads == 1: return np.zeros(shape)
    out  = np.empty(shape)
    flat = out.reshape(-1)
    _in_blocks(lambda t, lo, hi: _fill_zeros(flat, lo, hi), flat.size, n_threads)
    return out


@njit(nogil = True, cache = True)
def _all_close_to_zero(values):
    """`np.allclose(values, 0)` for a 1D array (|v| <= 1e-8 for all v, NaN counting as not close), stopping at
    the first value that is not, instead of building map-sized temporaries."""

    for v in values:
        if not (abs(v) <= 1e-8): return False
    return True


@njit(nogil = True, cache = True)
def _count_nonzero(values, lo, hi):
    """The number of non-zero values[lo:hi]."""

    n = 0

    for i in range(lo, hi):
        if values[i] != 0: n += 1
    return n


@njit(nogil = True, cache = True)
def _fill_nonzero(values, lo, hi, out, start):
    """The indices of the non-zero values[lo:hi], written to out from position start."""

    for i in range(lo, hi):
        if values[i] != 0:
            out[start] = i
            start     += 1

    return out


def _nonzero(values, n_threads):
    """`np.flatnonzero(values)` for a 1D array, counted and filled in `n_threads` blocks at once (same result)."""

    counts = _in_blocks(lambda t, lo, hi: _count_nonzero(values, lo, hi), values.size, n_threads)
    start  = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    out    = np.empty(int(sum(counts)), dtype = np.int64)

    _in_blocks(lambda t, lo, hi: _fill_nonzero(values, lo, hi, out, start[t]), values.size, n_threads)
    return out


def _sum(values, n_threads):
    """`np.sum(values)`, as the sum (in order) of the sums of `_SUM_BLOCKS` fixed blocks, computed by `n_threads` threads at
    once: the result does not depend on `n_threads` (it can differ from `np.sum` in the last bits)."""

    blocks = np.array_split(values.ravel(), _SUM_BLOCKS)
    if n_threads == 1: return sum(map(np.sum, blocks))

    with ThreadPoolExecutor(max_workers = n_threads) as pool:
        return sum(pool.map(np.sum, blocks))


@njit(nogil = True, cache = True)
def _max_norm_rows(values, lo, hi):
    """The largest Euclidean norm of the rows values[lo:hi]."""

    m2 = 0.0

    for i in range(lo, hi):
        s = 0.0
        for k in range(values.shape[1]): s += values[i, k] * values[i, k]
        if s > m2: m2 = s
    return np.sqrt(m2)


def _max_row_norm(values, n_threads):
    """The largest Euclidean norm of the rows of a 2D array, in `n_threads` blocks at once."""

    return max(_in_blocks(lambda t, lo, hi: _max_norm_rows(values, lo, hi), values.shape[0], n_threads))


def _n_threads(n_jobs):
    """Number of threads for `n_jobs`, following the joblib convention for negative values (-1 = all cores)."""

    n = 1 if n_jobs in (None, 0) else int(n_jobs)
    return max(1, joblib.cpu_count() + 1 + n) if n < 0 else n


def _chunk_bounds(work, max_work, n_threads):
    """
    Splits consecutive items with estimated costs `work` into chunks of at most ~`max_work` each, and (with
    several threads) into at least 8 chunks per thread for load balancing. Returns a list of index arrays.
    """

    N     = work.size
    size  = max(1, int(np.ceil(N / (8 * n_threads)))) if n_threads > 1 else max(N, 1)
    chunk = np.maximum(np.cumsum(work) // max_work, np.arange(N) // size).astype(int)
    chunk = np.maximum.accumulate(chunk)
    return np.split(np.arange(N), np.flatnonzero(np.diff(chunk)) + 1)


def _run_chunks(function, chunks, n_threads, verbose = False, desc = None):
    """
    Yields `function(chunk)` for every chunk, in chunk order, running up to `n_threads` chunks at once.
    At most two results per thread are held at any time. A progress bar is shown if `verbose` and `desc`.
    """

    with tqdm(total = sum(c.size for c in chunks), desc = desc, disable = (not verbose) or (desc is None)) as pbar:
        if n_threads == 1:
            for c in chunks:
                yield function(c)
                pbar.update(c.size)
            return

        with ThreadPoolExecutor(max_workers = n_threads) as executor:
            pending = [executor.submit(function, c) for c in chunks[:2*n_threads]]

            for i in range(len(chunks)):
                result = pending[i].result()
                if i + 2*n_threads < len(chunks): pending.append(executor.submit(function, chunks[i + 2*n_threads]))
                pending[i] = None

                yield result
                pbar.update(chunks[i].size)


def _evaluate_pairs(model, method, cosmo, r, hid, M, a, other):
    """
    `model.<method>` (`'displacement'`, `'projected'` or `'real'`) for many (halo, radius) pairs, where `r` are
    the comoving radii, `hid` the index of each pair's halo into `M`, `a` and the arrays in `other` (the extra
    tabulated properties), and the pairs of a halo are contiguous. Uses the model's batched readout if its class
    defines one (eg. `Baryonification2D`, `TabulatedProfile`), and otherwise calls the model once per halo.
    """

    batch = _batch_method(model, f'_{method}_batch', method, f'_{method}', '_readout')

    if batch is not None:
        return np.asarray(batch(r, hid, M, a, **other), dtype = float)
    out    = np.zeros(r.size)
    bounds = np.searchsorted(hid, np.arange(M.size + 1))

    for i in range(M.size):
        s, e = bounds[i], bounds[i + 1]
        if e == s: continue
        o_i = {k : v[i] for k, v in other.items()} #Other properties

        if method == 'displacement': out[s:e] = model.displacement(r[s:e], M[i], a[i], **o_i)
        else:                        out[s:e] = getattr(model, method)(cosmo, r[s:e], M[i], a[i], **o_i)

    return out


def _precompile():
    """Compiles (or loads from numba's cache) the chunk kernels for the argument types the runners use, at import. Returns
    the (kernel, signature) pairs that failed to compile (tests check there are none)."""

    from numba import types as T
    f1, i1, f2, i8 = T.float64[::1], T.int64[::1], T.float64[:, ::1], T.int64
    sigs = [(_add_at,             (f1, i1, f1)),
            (_add_rows_at,        (f2, i1, f2)),
            (_add_at_slice,       (f1, i1, f1, i8, i8)),
            (_add_rows_at_slice,  (f2, i1, f2, i8, i8)),
            (_bucket_bounds,      (i8, i8)),
            (_scatter_entries,    (i1, f1, i8, i1, i1, i8)),
            (_bucket_entries,     (i1, f1, i8, i8)),
            (_bucket_entries,     (i1, f2, i8, i8)),
            (_fill_zeros,         (f1, i8, i8)),
            (_all_close_to_zero,  (f1,)),
            (_count_nonzero,      (f1, i8, i8)),
            (_fill_nonzero,       (f1, i8, i8, i1, i8)),
            (_max_norm_rows,      (f2, i8, i8))]
    failed = []

    for f, s in sigs:
        try: f.compile(s)
        except Exception: failed.append((f.__name__, s)) #compiled lazily at the first call instead
    return failed


_precompile()
