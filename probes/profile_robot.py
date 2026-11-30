"""The GPU time of each kernel in a control step of examples/robots.py, on this package's Metal (WARP_METAL_PROFILE:
each launch timed on its own, not recorded, so the total runs higher than a recorded step).

    WARP_METAL_PROFILE=1 uv run probes/profile_robot.py --robot g1 --worlds 1024
"""

import argparse
import os
import pathlib
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="g1")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=10, help="control steps profiled, after 3 of warmup")
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    if not os.environ.get("WARP_METAL_PROFILE"):
        raise SystemExit("set WARP_METAL_PROFILE=1")
    from warp_on_metal import backend, mujoco_warp_sizing, newton_sizing

    if not backend.install():
        raise SystemExit("Metal declined")
    mujoco_warp_sizing.size_for_gpu()
    newton_sizing.size_for_gpu()
    for kernel in ("narrow_phase", "compute_shape_aabbs"):
        backend.allow_unused_host_objects(kernel, "only primitive shapes collide")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "examples"))
    import newton
    import newton.utils
    import warp as wp

    import robots

    robots._random_targets, robots._next_step = robots._make_kernels()
    wp.config.log_level = wp.LOG_WARNING
    newton.use_coord_layout_targets = True
    sim = robots.RobotWorlds(robots.ROBOTS[args.robot], args.worlds, "metal", newton=newton)
    for _ in range(3):
        sim._control_step()
    backend.flush()
    backend._profile.clear()
    for _ in range(args.steps):
        sim._control_step()
    backend.flush()
    rows = sorted(backend._profile.items(), key=lambda kv: -kv[1][1])
    total = sum(v[1] for v in backend._profile.values())
    print(f"{args.robot}, {args.worlds} worlds: GPU {total / args.steps * 1e3:.2f} ms per control step "
          f"({len(rows)} kernels)")
    for key, (n, seconds, threads) in rows[: args.top]:
        print(f"{seconds / args.steps * 1e3:8.3f} ms {n / args.steps:6.1f}x {seconds / n * 1e6:9.1f} us/launch "
              f"{threads:8d} threads  {key[:90]}")


if __name__ == "__main__":
    main()
