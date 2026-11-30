"""`mujoco_warp_kernels.mfactor2_solve` alone, on Metal: a random symmetric positive definite block of N dofs as a
CSR row with a dense index map, solved and factored, against NumPy (x, and the factor U = L^T as MuJoCo's tiles store
it, zeros below).

    uv run probes/mfactor2.py --n 36
"""

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=36)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=0, help="then time this many launches (wall clock, flushed)")
    parser.add_argument("--as-mujoco", action="store_true", help="launch MuJoCo Warp's kernel, which the backend replaces")
    args = parser.parse_args()
    from warp_on_metal import backend

    assert backend.install(), "Metal declined"
    import warp as wp
    import warp._src.types as wpt

    from warp_on_metal import mujoco_warp_kernels

    wp.config.log_level = wp.LOG_WARNING
    n, worlds = args.n, args.worlds
    rng = np.random.default_rng(0)
    b = rng.standard_normal((worlds, n, n))
    a = (b @ b.transpose(0, 2, 1) + n * np.eye(n)).astype(np.float32)
    y = rng.standard_normal((worlds, n)).astype(np.float32)
    kernel = (mujoco_warp_kernels.mfactor_solve if n <= 32 else mujoco_warp_kernels.mfactor2_solve)(n)
    m_in = wp.array(a.reshape(worlds, n * n), dtype=float)
    elemid = wp.array(np.arange(n * n, dtype=np.int32), dtype=int)
    block_dof = wp.array([0], dtype=int)
    qld_adr = wp.zeros(n, dtype=int)
    x = wp.zeros((worlds, n), dtype=float)
    l_out = wp.full((worlds, n * n), 7.0, dtype=float)
    if args.as_mujoco:
        # As MuJoCo Warp launches it (wp.launch_tiled of its own kernel), which the backend replaces.
        from mujoco_warp._src import smooth, types

        from warp_on_metal import mujoco_warp_sizing

        mujoco_warp_sizing.size_for_gpu()
        tile = types.TileSet(adr=block_dof, size=n, elemid=elemid)
        wp.launch_tiled(smooth._tile_cholesky_factorize_solve_block(tile), dim=(worlds, 1),
                        inputs=[qld_adr, m_in, elemid, block_dof, wp.array(y)], outputs=[x, l_out], block_dim=32)
    else:
        wp.launch(kernel, dim=(worlds, 32), inputs=[qld_adr, m_in, elemid, block_dof, wp.array(y), x, l_out])
    backend.flush()
    ref_x = np.linalg.solve(a.astype(np.float64), y.astype(np.float64)[..., None])[..., 0]
    ref_u = np.linalg.cholesky(a.astype(np.float64)).transpose(0, 2, 1)
    got_x, got_u = x.numpy(), l_out.numpy().reshape(worlds, n, n)
    print(f"n={n}: |x - numpy| max {np.abs(got_x - ref_x).max():.2e} (|x| max {np.abs(ref_x).max():.1e}); "
          f"|U - numpy's| max {np.abs(got_u - ref_u).max():.2e}; NaN in x: {int(np.isnan(got_x).sum())}")
    print("x[0, :6]", got_x[0, :6].round(4), "numpy", ref_x[0, :6].round(4))
    print("U[0, :3, :3]\n", got_u[0, :3, :3].round(3), "\nnumpy\n", ref_u[0, :3, :3].round(3))
    if args.repeat:
        import time

        y_in = wp.array(y)
        if backend._profile:
            backend._profile.clear()
        start = time.perf_counter()
        for _ in range(args.repeat):
            wp.launch(kernel, dim=(worlds, 32), inputs=[qld_adr, m_in, elemid, block_dof, y_in, x, l_out])
        backend.flush()
        gpu = sum(v[1] for v in (backend._profile or {}).values()) / args.repeat * 1e6 if backend._profile else float("nan")
        print(f"{(time.perf_counter() - start) / args.repeat * 1e6:.1f} us a launch wall, {gpu:.1f} us GPU (with "
              f"WARP_METAL_PROFILE=1) ({worlds} worlds, {args.repeat} launches)")
    del wpt


if __name__ == "__main__":
    main()
