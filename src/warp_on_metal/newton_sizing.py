"""Newton's narrow-phase launch sizes for a GPU, on Warp's CPU device run by Metal.

Newton's narrow-phase kernels loop over the candidate pairs in a grid-stride loop, `total_num_threads` threads (an
argument) each taking every `total_num_threads`-th pair. On the CPU, Newton launches 256 of them: on Metal, a launch took
4-5 ms with 256 environments of Go2 (about 20,000 contacts), half of a step's GPU time. `size_for_gpu` makes the backend
launch them with `THREADS` threads, and pass that count as their `total_num_threads`.
"""

import ctypes
from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp
import warp._src.types as wpt

from warp_on_metal import backend, newton_kernels

# The threads of a resized launch. Measured with 1024 environments of Go2 (an M5's GPU), their pairs sorted (see
# `_sorted_pairs`), the GJK/MPR and the primitive launches took 11.1 and 7.1 ms with 2^8 threads, 3.1 and 2.0 with 2^10,
# 2.2 and 1.7 with 2^11, 2.8 and 2.2 with 2^12, 3.2 and 2.3 with 2^13, 3.2 and 2.6 with 2^15. With 1024 G1s (an M5 Pro),
# the primitive launch took 1.33 ms with 2^11, 0.94 with 2^12, 1.00 with 2^13, 1.03 with 2^14 (the GJK/MPR one 50 us).
THREADS = 1 << 12

# The narrow-phase kernels (by their key) that loop over their pairs with a `total_num_threads` argument.
KERNELS = (
    "create_narrow_phase_primitive_kernel__locals__narrow_phase_primitive_kernel",
    "create_narrow_phase_kernel_gjk_mpr__locals__narrow_phase_kernel_gjk_mpr",
)


def _gpu_sized(kernel: Any, params: Sequence[Any]) -> list[Any]:
    """A launch's parameters (its bounds, then its arguments) resized for a GPU."""
    index = 1 + [arg.label for arg in kernel.adj.args].index("total_num_threads")
    resized = list(params)
    resized[0] = wpt.launch_bounds_t((THREADS,))
    resized[index] = type(params[index])(THREADS)
    return resized


# The buffers of `_sorted_pairs`, by the candidate pairs' capacity: the buckets' counts and cursors, and the sorted pairs.
_sorts: dict[int, tuple[wp.array, wp.array, wp.array]] = {}


def _sorted_pairs(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """The primitive narrow phase's launch on its candidate pairs sorted by their shapes' types: the broad phase's
    order mixes the types in a SIMD group, which takes every type's branch (with 1024 Go2s, the launch took 5.5 ms
    unsorted, 2.5 sorted, and the GJK/MPR one after it 4.2 and 3.3)."""
    args = backend.kernel_args(kernel, params)
    capacity = args["candidate_pair"].shape[0]
    if capacity not in _sorts:
        _sorts[capacity] = (
            wp.zeros(newton_kernels.BUCKETS, dtype=int, device="cpu"),
            wp.zeros(newton_kernels.BUCKETS, dtype=int, device="cpu"),
            wp.zeros(capacity, dtype=wp.vec2i, device="cpu"),
        )
    counts, cursors, pairs = (a.__ctype__() for a in _sorts[capacity])
    threads = ctypes.c_int32(THREADS)

    def launch(kernel: Any, shape: tuple[int, ...], **extra: Any) -> tuple[Any, list[Any]]:
        values = {**args, **extra}
        return kernel, [wpt.launch_bounds_t(shape), *(values[arg.label] for arg in kernel.adj.args)]

    sort = {"total_num_threads": threads, "bucket_count": counts, "bucket_cursor": cursors, "sorted_pair": pairs}
    k = newton_kernels
    narrow = list(params)
    narrow[1 + list(args).index("candidate_pair")] = pairs
    return [
        launch(k.zero_buckets, (k.BUCKETS,), **sort),
        launch(k.count_buckets, (THREADS,), **sort),
        launch(k.bucket_offsets, (1,), **sort),
        launch(k.scatter_pairs, (THREADS,), **sort),
        (kernel, narrow),
    ]


# Per excluded pairs' list (its address and count) and shape count, the list's first entry per shape (see
# `_sap_reordered`).
_filter_starts: dict[tuple, Any] = {}


def _sap_reordered(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """Newton's sweep and prune as `newton_kernels.sap_broadphase`'s launch: each pair's bounding boxes checked before
    the excluded pairs, searched within the first shape's range of their sorted list (its offsets built once on the
    host: a model array, in memory the host shares)."""
    args = backend.kernel_args(kernel, params)
    filters, count = args["filter_pairs"], int(args["num_filter_pairs"].value)
    shapes = args["shape_world"].shape[0]
    key = (backend.array_key(filters), count, shapes)
    start = _filter_starts.get(key)
    if start is None:
        if count > 0:
            pairs = backend.host_ints(filters, 2 * count).reshape(count, 2)
            first = pairs[:, 0]
            assert (np.diff(first) >= 0).all(), "the excluded pairs are sorted by their first shape"
            offsets = np.searchsorted(first, np.arange(shapes + 1), side="left").astype(np.int32)
        else:
            offsets = np.zeros(0, np.int32)
        start = _filter_starts[key] = wp.array(offsets, dtype=int, device="cpu")
    replacement = newton_kernels.sap_broadphase
    values = {**args, "filter_start": start.__ctype__()}
    return [(replacement, [params[0], *(values[arg.label] for arg in replacement.adj.args)])]


# Per model (its joints' parent array, child array and count), the joints' tree depths and the deepest (see
# `_fk_by_lanes`), or None where an articulation has over 32 joints.
_fk_depths: dict[tuple, Any] = {}


def _fk_by_lanes(kernel: Any, params: Sequence[Any]) -> list[tuple[Any, list[Any]]]:
    """Newton's forward kinematics as `newton_kernels.articulation_fk_by_lanes`'s launch, a SIMD group per
    articulation (a lane per joint, the bodies composed a tree depth at a time), for articulations of up to 32
    joints: else Newton's own launch."""
    args = backend.kernel_args(kernel, params)
    key = (
        backend.array_key(args["joint_parent"]),
        backend.array_key(args["joint_child"]),
        backend.array_key(args["articulation_start"]),
        backend.array_key(args["articulation_end"]),
    )
    found = _fk_depths.get(key, False)
    if found is False:
        start, end = backend.host_ints(args["articulation_start"]), backend.host_ints(args["articulation_end"])
        parent, child = backend.host_ints(args["joint_parent"]), backend.host_ints(args["joint_child"])
        found = None
        if len(end) and int((end - start[: len(end)]).max()) <= 32:
            depth_of_body = {}
            depth = np.zeros(len(parent), np.int32)
            for j in range(len(parent)):  # parents before children, as Newton's loop takes them
                if parent[j] < 0:
                    depth[j] = 0
                elif int(parent[j]) in depth_of_body:
                    depth[j] = depth_of_body[int(parent[j])] + 1
                else:  # its parent's joint comes after it: Newton's loop reads a stale pose there, keep its kernel
                    depth[j] = -1
                    break
                depth_of_body[int(child[j])] = int(depth[j])
            if (depth >= 0).all():
                found = (wp.array(depth, dtype=int, device="cpu"), int(depth.max()) if len(depth) else 0)
        _fk_depths[key] = found
    if found is None:
        return [(kernel, list(params))]
    depths, max_depth = found
    replacement = newton_kernels.articulation_fk_by_lanes
    values = {**args, "joint_depth": depths.__ctype__(), "max_depth": ctypes.c_int32(max_depth)}
    bounds = wpt.launch_bounds_t((params[0].size * 32,))
    return [(replacement, [bounds, *(values[arg.label] for arg in replacement.adj.args)])]


def size_for_gpu() -> None:
    """Make the backend size Newton's narrow-phase launches for a GPU (see the module's docstring), the primitive one
    on its pairs sorted by their shapes' types."""
    for key in KERNELS:
        backend.resize_launches(key, _gpu_sized)
    backend.replace_launches(KERNELS[0], _sorted_pairs)
    # The sweep and prune's sweep: a thread per shape, each sweeping its neighbours (with 1024 G1s, 341 us a launch on
    # 65,536 threads, 313 on a thread per shape).
    backend.launch_all_threads("sap_broadphase")
    backend.replace_launches("_sap_broadphase_kernel", _sap_reordered)
    backend.replace_launches("eval_articulation_fk", _fk_by_lanes)
