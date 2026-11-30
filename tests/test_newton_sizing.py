"""Newton's CPU-sized narrow-phase launches, resized for a GPU."""

import ctypes
from types import SimpleNamespace

import warp._src.types as wpt

from warp_on_metal import newton_sizing


def test_narrow_phase_launches_get_threads_and_a_matching_stride():
    # The kernel's arguments, as Warp packs them: the bounds, then one ctypes value per argument.
    names = ["candidate_pair", "writer_data", "total_num_threads", "gjk_candidate_pairs"]
    kernel = SimpleNamespace(adj=SimpleNamespace(args=[SimpleNamespace(label=n) for n in names]))
    params = [wpt.launch_bounds_t((256,)), ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int32(256), ctypes.c_int(0)]
    resized = newton_sizing._gpu_sized(kernel, params)
    # Thread t does the pairs t, t + total_num_threads, ...: every pair once, if the stride is the threads launched.
    assert resized[0].size == newton_sizing.THREADS
    assert resized[3].value == newton_sizing.THREADS
    assert all(resized[i] is params[i] for i in (1, 2, 4))
