"""Warp's `wp.eig3` (the eigen-decomposition Newton uses to turn a body's inertia tensor into MuJoCo's principal
moments and axes) on random symmetric matrices: how well V diag(d) V^T gives each matrix back, on the device chosen.

    uv run probes/eig3.py --device cpu
    uv run probes/eig3.py --device metal
"""

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "metal"], default="metal")
    args = parser.parse_args()
    if args.device == "metal":
        from warp_on_metal import backend

        assert backend.install(), "Metal declined"
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    rng = np.random.default_rng(0)
    n = 256
    B = rng.standard_normal((n, 3, 3))
    A = (B @ B.transpose(0, 2, 1)).astype(np.float32) * 0.01  # inertia-like magnitudes
    A[:8] = np.diag([0.02, 0.05, 0.06]).astype(np.float32)  # diagonal ones, as many links' are

    @wp.kernel
    def decompose(a: wp.array[wp.mat33], vecs: wp.array[wp.mat33], vals: wp.array[wp.vec3]):
        i = wp.tid()
        v, d = wp.eig3(a[i])
        vecs[i] = v
        vals[i] = d

    vecs, vals = wp.zeros(n, dtype=wp.mat33), wp.zeros(n, dtype=wp.vec3)
    wp.launch(decompose, dim=n, inputs=[wp.array(A, dtype=wp.mat33)], outputs=[vecs, vals])
    if args.device == "metal":
        backend.flush()
    wp.synchronize()
    V, d = vecs.numpy().astype(np.float64), vals.numpy().astype(np.float64)
    back = V @ (d[:, :, None] * V.transpose(0, 2, 1))
    err = np.abs(back - A).max(axis=(1, 2))
    ref = np.sort(np.linalg.eigvalsh(A.astype(np.float64)), axis=1)
    val_err = np.abs(np.sort(d, axis=1) - ref).max(axis=1)
    print(f"{args.device}: |V diag(d) V^T - A| max {err.max():.2e} (|A| max {np.abs(A).max():.1e}); "
          f"eigenvalues vs numpy max {val_err.max():.2e}; matrices off by over 1e-5: {int((err > 1e-5).sum())} of {n}")
    if (err > 1e-5).any():
        i = int(np.argmax(err))
        print(f"  worst, matrix {i}:\n{A[i]}\n  eigenvalues {d[i]} (numpy {ref[i]})")


if __name__ == "__main__":
    main()
