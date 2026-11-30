"""MuJoCo Warp's launches on a GPU, on Warp's CPU device run by Metal: resized, or replaced by kernels of their own.

MuJoCo Warp sizes some launches for the device: on CUDA, for its multiprocessors; on the CPU, one thread per contact
the buffers can hold (`naconmax`), each doing one contact. On Metal (Warp's CPU device), that CPU sizing launches tens of
millions of threads that mostly return at once: `_update_gradient_JTCJ_dense` took 89% of a step's GPU time with 1024
environments (29 ms a launch, over 54 million threads). `size_for_gpu` makes the backend resize those launches: about
`THREADS` threads, each looping over its share of the contacts, as the kernels' `nblocks_perblock` and `dim_block`
arguments allow (their CUDA sizing).

It also replaces the launches of the Newton solver's per-world kernels that ran slowly on Metal with the kernels of
`mujoco_warp_kernels`, which compute the same (within the order of their sums; `tests/test_gpu_kernels` compares
them with MuJoCo Warp's): the Hessian's friction cones (`_update_gradient_JTCJ_dense`: the contacts in their cone,
4096 of 86,000 with 1024 Go2s, listed by world first), J^T D J + M (`_update_gradient_JTDAJ_dense_tiled`) and the
Cholesky solve (`_update_gradient_cholesky`), each by a SIMD group per world that holds the matrix's rows in
registers, rather than the port's tiles in device memory. A model with more than `SIMD_ROWS` degrees of freedom keeps
MuJoCo Warp's kernels.
"""

import ctypes
import functools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp
import warp._src.types as wpt

from warp_on_metal import backend, mujoco_warp_kernels

# The threads of a resized launch. Measured with 1024 environments (an M5's GPU, the Go2 and its box): 2^16 and 2^18
# threads took 0.66 ms a launch, 2^20 0.96 ms, 2^22 2.35 ms; below 2^18 the contacts' work, not the threads, bounds it.
THREADS = 1 << 18

# The rows of a matrix that a SIMD group's kernels (`mujoco_warp_kernels`) take, one per lane: a model with more degrees of
# freedom keeps MuJoCo Warp's kernels.
SIMD_ROWS = 32

# The kernels whose launch has the shape (dim_block, pairs), and whose arguments include nblocks_perblock and dim_block.
KERNELS = ("_update_gradient_JTCJ_dense", "_update_gradient_JTCJ_sparse")


def _gpu_sized(kernel: Any, params: Sequence[Any]) -> list[Any]:
    """A launch's parameters (its bounds, then its arguments) resized for a GPU."""
    bounds = params[0]
    contacts, pairs = bounds.shape[0], bounds.shape[1]
    dim_block = max(1, min(contacts, math.ceil(THREADS / max(1, pairs))))
    names = [arg.label for arg in kernel.adj.args]
    resized = list(params)
    resized[0] = wpt.launch_bounds_t((dim_block, pairs))
    resized[1 + names.index("nblocks_perblock")] = type(params[1 + names.index("nblocks_perblock")])(
        math.ceil(contacts / dim_block)
    )
    resized[1 + names.index("dim_block")] = type(params[1 + names.index("dim_block")])(dim_block)
    return resized


# The buffers of `_jtcj_over_cones`, by the numbers of worlds and contacts: the counts of the contacts in their friction
# cone by world, then of the others, and the contacts by world, then the others.
_cones: dict[tuple[int, int], tuple[wp.array, wp.array, wp.array]] = {}

# The contacts in their friction cone beyond the lists by world that `jtcj_dense_cone` takes at a time: rare, but its
# launch runs at each solver iteration (with 262,144 threads, it took 33 us empty).
OVERFLOW_SLOTS = 128

# Per pair of the Hessian's row and column arrays that `_update_gradient_JTCJ_dense` adds to (by `backend.array_key`):
# its degrees of freedom and whether that's h's upper triangle, or None if it isn't a triangle.
_triangles: dict[tuple, tuple[int, bool] | None] = {}


def _triangle(rows: Any, cols: Any) -> tuple[int, bool] | None:
    """The degrees of freedom of a triangle's elements (rows, cols), and whether it's the upper one, or None."""
    key = (backend.array_key(rows), backend.array_key(cols))
    if key not in _triangles:
        r, c = _int_array(rows), _int_array(cols)
        nv = round((math.sqrt(8 * len(r) + 1) - 1) / 2)
        pairs = set(zip(r.tolist(), c.tolist(), strict=True))
        upper = {(i, k) for i in range(nv) for k in range(i, nv)}
        lower = {(k, i) for i, k in upper}
        _triangles[key] = (nv, pairs == upper) if pairs in (upper, lower) else None
    return _triangles[key]


def _jtcj_over_cones(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """`_update_gradient_JTCJ_dense`'s launch as four: zero the counts, list the contacts in their friction cone by
    world (most contacts aren't: 4096 of 86,000 with 1024 Go2s), add their Hessians by a SIMD group per world
    (`jtcj_simd`), and those of the contacts beyond the lists by world, `LANES` threads per contact."""
    args = backend.kernel_args(kernel, params)
    triangle = _triangle(args["dof_tri_row"], args["dof_tri_col"])
    if triangle is None or triangle[0] > SIMD_ROWS:
        return [(kernel, list(params))]
    naconmax = args["naconmax_in"].value
    nworld = args["ctx_done_in"].shape[0]
    k = mujoco_warp_kernels
    if (nworld, naconmax) not in _cones:
        _cones[nworld, naconmax] = (
            wp.zeros(nworld + 1, dtype=int, device="cpu"),
            wp.zeros((nworld, k.WORLD_CONES), dtype=int, device="cpu"),
            wp.zeros(naconmax, dtype=int, device="cpu"),
        )
    counts, world_cones, cones = _cones[nworld, naconmax]
    lists = {"world_cone_count": counts[:nworld].__ctype__(), "cone_count": counts[nworld:].__ctype__()}
    slots = OVERFLOW_SLOTS

    def launch(kernel: Any, shape: tuple[int, ...], **extra: Any) -> tuple[Any, list[Any]]:
        values = {**args, **lists, **extra}
        return kernel, [wpt.launch_bounds_t(shape), *(values[arg.label] for arg in kernel.adj.args)]

    return [
        launch(k.zero_counts, (nworld + 1,), counts=counts.__ctype__()),
        launch(k.cone_contacts, (naconmax,), world_cone_out=world_cones.__ctype__(), cone_out=cones.__ctype__()),
        launch(k.jtcj_simd(*triangle), (nworld, 32), world_cone_in=world_cones.__ctype__()),
        launch(k.jtcj_dense_cone, (slots, k.LANES), cone_in=cones.__ctype__(), slots=ctypes.c_int32(slots)),
    ]


def _closure(kernel: Any, name: str) -> Any:
    """A free variable of a kernel's function (a constant of the factory that made it)."""
    code = kernel.func.__code__
    return kernel.func.__closure__[code.co_freevars.index(name)].cell_contents


def _cholesky_by_simd_groups(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """`_update_gradient_cholesky`'s launch as `cholesky_solve`'s, a SIMD group per world (with 1024 Go2s, the port's
    launch took 185 us, 23 a step)."""
    args = backend.kernel_args(kernel, params)
    nv, skip_noflip = _closure(kernel, "tile_size"), _closure(kernel, "SKIP_NOFLIP")
    if nv > SIMD_ROWS:
        return [(kernel, list(params))]
    solve = mujoco_warp_kernels.cholesky_solve(nv, skip_noflip)
    bounds = wpt.launch_bounds_t((args["ctx_done_in"].shape[0], 32))
    return [(solve, [bounds, *(args[arg.label] for arg in solve.adj.args)])]


# The dense index maps of `_jtdaj_by_simd_groups` (by `backend.array_key` of M's CSR arrays): the entry at each
# element of h.
_m_indices: dict[tuple, wp.array] = {}


_int_array = backend.host_ints


@functools.cache
def _no_counts() -> wp.array:
    """The unused count arguments of `cholesky2_solve` for `_update_gradient_cholesky_blocked` (which has none)."""
    return wp.zeros(1, dtype=int, device="cpu")


def _cholesky2_handles(nv: int) -> bool:
    """Whether `cholesky2_solve` replaces MuJoCo Warp's blocked Cholesky of `nv` dofs (two rows per lane)."""
    return SIMD_ROWS < nv <= 2 * SIMD_ROWS


def _cholesky2_by_simd_groups(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """The blocked Cholesky solves' launches above 32 degrees of freedom (`_update_gradient_cholesky_blocked` and its
    `skip_unchanged` variant) as `cholesky2_solve`'s, a SIMD group per world, two rows per lane (with 1024 G1s, 35
    degrees of freedom, the port's blocked tiles took 0.13 to 0.55 ms a launch)."""
    args = backend.kernel_args(kernel, params)
    nv = _closure(kernel, "vector_size")
    if not _cholesky2_handles(nv):
        return [(kernel, list(params))]
    skip_unchanged = "quad_changed_count_in" in args
    skip_noflip = bool(_closure(kernel, "SKIP_NOFLIP")) if skip_unchanged else False
    if not skip_unchanged:
        none = _no_counts().__ctype__()
        args = {**args, "quad_changed_count_in": none, "state_changed_count_in": none}
    solve = mujoco_warp_kernels.cholesky2_solve(nv, skip_unchanged, skip_noflip)
    bounds = wpt.launch_bounds_t((args["ctx_done_in"].shape[0], 32))
    return [(solve, [bounds, *(args[arg.label] for arg in solve.adj.args)])]


def _mfactor2_by_simd_groups(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """`_tile_cholesky_factorize_solve_block`'s launch (M's dense blocks: x = M^-1 y, twice a physics step) for a
    block of up to 64 dofs as `mfactor_solve`'s (a row per lane) or `mfactor2_solve`'s (33 to 64 dofs, two rows per
    lane), a SIMD group per world and block (with 1024 G1s, one block of 35 dofs, the port's tiles took 0.55 ms a
    launch; with 1024 ANYmal Cs, 18 dofs, 0.17 ms)."""
    n = _closure(kernel, "block_size")
    if not 0 < n <= 2 * SIMD_ROWS:
        return [(kernel, list(params))]
    args = backend.kernel_args(kernel, params)
    worlds, blocks = params[0].shape[0], params[0].shape[1]
    solve = (mujoco_warp_kernels.mfactor_solve if n <= SIMD_ROWS else mujoco_warp_kernels.mfactor2_solve)(n)
    bounds = wpt.launch_bounds_t((worlds, blocks * 32))
    return [(solve, [bounds, *(args[arg.label] for arg in solve.adj.args)])]


# Per tree kernel (by key), the levels its launches deferred so far (their arrays' keys, see `_tree_in_one_launch`);
# per level, its bodies; per sequence of levels, their bodies in order (a device array).
_tree_levels: dict[str, list[tuple]] = {}
_level_bodies: dict[tuple, np.ndarray] = {}
_tree_orders: dict[tuple, Any] = {}


def _tree_in_one_launch(tree_kernel: Any):
    """MuJoCo Warp's accumulation up the bodies' tree, a launch per level from the deepest to the root's (with 1024
    G1s, 12 levels: 12 dispatches, 3 kernels, each physics step), as `tree_kernel`'s one launch: the levels' launches
    are deferred, and the root's (body 0's) launches them all, a thread per world. The values add in the same order
    per world (atomics across a level's bodies, before)."""

    def replace(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
        bounds, parentid, values_in, body_tree, values_out = params
        level = backend.array_key(body_tree)
        if level not in _level_bodies:
            _level_bodies[level] = backend.host_ints(body_tree)
        levels = _tree_levels.setdefault(kernel.key, [])
        levels.append(level)
        if 0 not in _level_bodies[level]:
            return []  # deferred to the root's launch
        _tree_levels[kernel.key] = []
        key = tuple(levels)
        order = _tree_orders.get(key)
        if order is None:
            bodies = np.concatenate([_level_bodies[lv] for lv in levels]).astype(np.int32)
            order = _tree_orders[key] = wp.array(bodies, dtype=int, device="cpu")
        worlds = bounds.shape[0]
        return [(tree_kernel, [wpt.launch_bounds_t((worlds,)), parentid, values_in, order.__ctype__(), values_out])]

    return replace


def _no_padding_for_simd_groups(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """`_padding_h`'s launch (the Hessian's padded diagonal set to 1, for the blocked tile Cholesky that follows it)
    dropped where `cholesky2_solve` replaces that Cholesky (33 to 64 dofs), which reads only the first nv rows (with
    1024 G1s, 45 launches a control step)."""
    args = backend.kernel_args(kernel, params)
    nv = int(args["nv"].value)
    return [] if _cholesky2_handles(nv) else [(kernel, list(params))]


def _jtdaj_by_simd_groups(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """`_update_gradient_JTDAJ_dense_tiled`'s launch as `jtdaj_simd`'s, a SIMD group per world (with 1024 Go2s, the
    port's took 185 us, 23 a step)."""
    args = backend.kernel_args(kernel, params)
    nv_pad = _closure(kernel, "nv_pad")
    if nv_pad > SIMD_ROWS:
        return [(kernel, list(params))]
    key = (backend.array_key(args["M_colind"]), backend.array_key(args["M_hinit_i"]), nv_pad)
    if key not in _m_indices:
        # The tiled kernel adds entry e of M at (M_colind[e], M_hinit_i[e]) (the upper triangle).
        at = _int_array(args["M_colind"]) * nv_pad + _int_array(args["M_hinit_i"])
        if len(np.unique(at)) < len(at):
            return [(kernel, list(params))]  # Entries added at one element: the tiled kernel's sum.
        index = np.full(nv_pad * nv_pad, -1, dtype=np.int32)
        index[at] = np.arange(len(at))
        _m_indices[key] = wp.array(index, dtype=int, device="cpu")
    k = mujoco_warp_kernels.jtdaj_simd(nv_pad)
    values = {**args, "m_index": _m_indices[key].__ctype__()}
    bounds = wpt.launch_bounds_t((args["ctx_done_in"].shape[0], 32))
    return [(k, [bounds, *(values[arg.label] for arg in k.adj.args)])]


def size_for_gpu() -> None:
    """Make the backend size MuJoCo Warp's contact launches for a GPU (see the module's docstring)."""
    for key in KERNELS:
        backend.resize_launches(key, _gpu_sized)
    backend.replace_launches("_update_gradient_JTCJ_dense", _jtcj_over_cones)
    backend.replace_launches("_update_gradient_cholesky__locals__kernel", _cholesky_by_simd_groups)
    for key in (
        "_update_gradient_cholesky_blocked__locals__kernel",
        "_update_gradient_cholesky_blocked_skip_unchanged__locals__kernel",
    ):
        backend.replace_launches(key, _cholesky2_by_simd_groups)
    backend.replace_launches("_tile_cholesky_factorize_solve_block__locals__kernel", _mfactor2_by_simd_groups)
    backend.replace_launches("_padding_h", _no_padding_for_simd_groups)
    backend.replace_launches("_update_gradient_JTDAJ_dense_tiled__locals__kernel", _jtdaj_by_simd_groups)
    for key, tree_kernel in (
        ("_crb_accumulate", mujoco_warp_kernels.crb_accumulate_tree),
        ("_cfrc_backward", mujoco_warp_kernels.cfrc_backward_tree),
        ("_subtree_com_acc", mujoco_warp_kernels.subtree_com_acc_tree),
    ):
        backend.replace_launches(key, _tree_in_one_launch(tree_kernel))
