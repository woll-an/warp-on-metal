"""Where a replayed control step's wall time goes, on this package's Metal: the GPU's busy time (summed over the
command buffers) and the host's waits for the GPU (syncs: at each check of a loop's condition, capture_while's).

    WARP_METAL_ARENA_GB=16 uv run probes/step_time.py --robot g1 --worlds 1024
"""

import argparse
import pathlib
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="g1")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    from warp_on_metal import backend, mujoco_warp_sizing, newton_sizing

    if not backend.install():
        raise SystemExit("Metal declined")
    mujoco_warp_sizing.size_for_gpu()
    newton_sizing.size_for_gpu()
    for kernel in ("narrow_phase", "compute_shape_aabbs"):
        backend.allow_unused_host_objects(kernel, "only primitive shapes collide")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "examples"))
    import newton
    import warp as wp

    import robots

    robots._random_targets, robots._next_step = robots._make_kernels()
    wp.config.log_level = wp.LOG_WARNING
    newton.use_coord_layout_targets = True
    sim = robots.RobotWorlds(robots.ROBOTS[args.robot], args.worlds, "metal", newton=newton)
    sim.run(20)
    lib = backend._lib
    gpu0, syncs0, t0 = lib.wm_total_gpu_seconds(), lib.wm_syncs(), time.perf_counter()
    sim.run(args.steps)
    wall = (time.perf_counter() - t0) / args.steps
    gpu = (lib.wm_total_gpu_seconds() - gpu0) / args.steps
    syncs = (lib.wm_syncs() - syncs0) / args.steps
    print(f"{args.robot}, {args.worlds} worlds: a control step {wall * 1e3:.2f} ms wall, GPU busy {gpu * 1e3:.2f} ms "
          f"({gpu / wall:.0%}), {syncs:.1f} syncs, {(wall - gpu) / max(syncs, 1) * 1e6:.0f} us idle a sync; "
          f"{args.worlds / wall:,.0f} samples/s")


if __name__ == "__main__":
    main()
