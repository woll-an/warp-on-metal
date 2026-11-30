"""Compare the joint states two runs of robots.py saved (`--save`), e.g. on Metal and on the CPU, from the same targets.

    uv run examples/robots.py --device cpu --worlds 64 --samples 50 --warmup 0 --save cpu.npz
    uv run examples/robots.py --device metal --worlds 64 --samples 50 --warmup 0 --save metal.npz
    uv run examples/compare.py cpu.npz metal.npz

The two runs draw the same targets. They don't step bit for bit alike (the GPU sums in another order, and contacts
amplify such differences over steps): compare the statistics, not single values.
"""

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    args = parser.parse_args()
    a, b = np.load(args.a), np.load(args.b)
    for key in ("joint_q", "joint_qd"):
        x, y = a[key], b[key]
        finite = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
        diff = np.abs(x[finite] - y[finite])
        print(f"{key}: {int((~finite).sum())} worlds not finite; |difference| median {np.median(diff):.2e}, "
              f"95th percentile {np.percentile(diff, 95):.2e}, max {diff.max():.2e}")
    height = {name: run["joint_q"][:, 2] for name, run in ((args.a, a), (args.b, b))}
    for name, h in height.items():
        print(f"base height in {name}: mean {h.mean():.3f} m, min {h.min():.3f} m")


if __name__ == "__main__":
    main()
