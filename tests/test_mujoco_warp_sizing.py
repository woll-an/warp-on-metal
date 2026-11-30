"""MuJoCo Warp's CPU-sized contact launches, resized for a GPU."""

import ctypes
from types import SimpleNamespace

import warp._src.types as wpt

from warp_on_metal import mujoco_warp_sizing


def test_contact_launches_are_resized_and_cover_every_contact():
    # The kernel's arguments, as Warp packs them: the bounds, then one ctypes value per argument.
    names = ["opt_impratio_invsqrt", "nblocks_perblock", "dim_block", "ctx_h_out"]
    kernel = SimpleNamespace(adj=SimpleNamespace(args=[SimpleNamespace(label=n) for n in names]))
    contacts, pairs = 180_224, 300  # 1024 environments' contact buffers, the dof pairs of the Go2 and its box
    params = [
        wpt.launch_bounds_t((contacts, pairs)),
        ctypes.c_int(0),
        ctypes.c_int32(1),
        ctypes.c_int32(contacts),
        ctypes.c_int(0),
    ]
    resized = mujoco_warp_sizing._gpu_sized(kernel, params)
    dim_block, blocks = resized[3].value, resized[2].value
    assert resized[0].size == dim_block * pairs
    assert dim_block * pairs <= mujoco_warp_sizing.THREADS + pairs
    # Thread `start` does contacts start, start + dim_block, ...: all of them.
    assert dim_block * blocks >= contacts
    assert resized[1] is params[1] and resized[4] is params[4]
