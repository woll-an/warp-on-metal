"""`mujoco_warp_kernels.cholesky2_solve` alone, on Metal: its GPU time a launch in a batch (as a control step runs it),
with 1024 worlds of a random SPD Hessian of 35 dofs, factoring (as after a constraint's state changed) or only
solving with the factor stored before.

    uv run probes/cholesky2_time.py
"""

import numpy as np


def main() -> None:
    from warp_on_metal import backend, mujoco_warp_kernels

    assert backend.install(), "Metal declined"
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    nv, worlds, launches = 35, 1024, 200
    rng = np.random.default_rng(0)
    b = rng.standard_normal((worlds, nv, nv)).astype(np.float32)
    h = wp.array(b @ b.transpose(0, 2, 1) + nv * np.eye(nv, dtype=np.float32), dtype=float)
    grad = wp.array(rng.standard_normal((worlds, nv, 1)).astype(np.float32), dtype=float)
    hfactor = wp.zeros((worlds, nv, nv), dtype=float)
    done = wp.zeros(worlds, dtype=bool)
    state = wp.ones(worlds, dtype=int)
    search, search_dot, decrement = wp.zeros((worlds, nv, 1), dtype=float), wp.zeros(worlds), wp.zeros(worlds)
    kernel = mujoco_warp_kernels.cholesky2_solve(nv, True, False)
    lib = backend._lib
    for label, changed in (("factor and solve", 1), ("solve only", 0)):
        quad = wp.full(worlds, changed, dtype=int)
        args = [done, grad, h, quad, state, hfactor, search, search_dot, decrement]
        wp.launch(kernel, dim=(worlds, 32), inputs=args)
        backend.flush()
        with backend.batch():
            g0 = lib.wm_total_gpu_seconds()
            for _ in range(launches):
                wp.launch(kernel, dim=(worlds, 32), inputs=args)
        backend.flush()
        print(f"{label}: {(lib.wm_total_gpu_seconds() - g0) / launches * 1e6:.1f} us a launch ({worlds} worlds)")


if __name__ == "__main__":
    main()
