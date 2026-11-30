"""One physics step of robots.py's Go2 worlds from the same state, its intermediate results saved: the contacts, the
constraints, the solver's iterations, the smooth and constrained accelerations. Two such files (CPU, Metal) are
compared with `--compare A B`.

    uv run probes/one_step.py --device cpu --save /tmp/one_cpu.npz
    uv run probes/one_step.py --device metal --save /tmp/one_metal.npz
    uv run probes/one_step.py --compare /tmp/one_cpu.npz /tmp/one_metal.npz
"""

import argparse
import pathlib
import sys

import numpy as np


def run(device: str, worlds: int, steps: int, path: str) -> None:
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "examples"))
    if device == "metal":
        from warp_on_metal import backend, mujoco_warp_sizing, newton_sizing

        assert backend.install(), "Metal declined"
        mujoco_warp_sizing.size_for_gpu()
        newton_sizing.size_for_gpu()
        for kernel in ("narrow_phase", "compute_shape_aabbs"):
            backend.allow_unused_host_objects(kernel, "only primitive shapes collide")
    import newton
    import warp as wp
    import newton.utils

    import robots

    robots._random_targets, robots._next_step = robots._make_kernels()
    wp.config.log_level = wp.LOG_WARNING
    newton.use_coord_layout_targets = True
    sim = robots.RobotWorlds(robots.ROBOTS["go2"], worlds, device, newton=newton)
    sim.set_targets()  # launched one by one, no recording: the probe reads the state after each physics step
    out = {"targets": sim.control.joint_target_q.numpy().copy()}
    mm = sim.solver.mjw_model
    for name in ("body_iquat", "body_inertia", "body_ipos", "body_mass", "body_quat", "body_pos", "dof_armature"):
        out["model_" + name] = getattr(mm, name).numpy().copy()
    for step in range(steps):
        sim.physics_step()
        if device == "metal":
            from warp_on_metal import backend

            backend.flush()
        wp.synchronize()
        d = sim.solver.mjw_data
        prefix = f"s{step}_"
        out[prefix + "niter"] = d.solver_niter.numpy().copy()
        out[prefix + "nefc"] = d.nefc.numpy() if d.nefc.shape else np.array([d.nefc.numpy()])
        out[prefix + "nacon"] = d.nacon.numpy()
        out[prefix + "qacc_smooth"] = d.qacc_smooth.numpy()
        for name in ("qfrc_actuator", "qfrc_bias", "qfrc_passive", "qfrc_smooth", "qM", "actuator_force", "ctrl", "qpos", "M", "qLD", "xpos", "xquat", "xipos", "ximat", "cinert", "cdof", "crb", "subtree_com"):
            if name in type(d).__dataclass_fields__ and getattr(d, name) is not None:
                out[prefix + name] = getattr(d, name).numpy().copy()
        out[prefix + "qacc"] = d.qacc.numpy()
        out[prefix + "qvel"] = d.qvel.numpy()
        out[prefix + "contact_count"] = sim.contacts.rigid_contact_count.numpy()
    np.savez(path, **out)
    print(f"{device}: {steps} physics steps of {worlds} worlds saved to {path}")


def solve_check(name: str, run) -> None:
    """From the run's factor qLD (upper U, A = U^T U): how well A qacc_smooth = qfrc_smooth holds, and A itself."""
    f, qacc = run["s0_qfrc_smooth"].astype(np.float64), run["s0_qacc_smooth"].astype(np.float64)
    nv = f.shape[-1]
    U = np.triu(run["s0_qLD"].reshape(len(f), nv, nv).astype(np.float64))
    A = U.transpose(0, 2, 1) @ U
    residual = np.abs((A @ qacc[..., None])[..., 0] - f).max()
    print(f"{name}: |U^T U qacc_smooth - qfrc_smooth| max {residual:.2e} (|qfrc_smooth| max {np.abs(f).max():.1e})")
    return A


def compare(a_path: str, b_path: str) -> None:
    a, b = np.load(a_path), np.load(b_path)
    if "s0_M" in a.files and "s0_M" in b.files:
        Aa, Ab = solve_check(a_path, a), solve_check(b_path, b)
        print(f"U^T U: max |difference| {np.abs(Aa - Ab).max():.2e}, largest |value| {np.abs(Aa).max():.2e}")
    for key in sorted(a.files, key=lambda k: (int(k[1 : k.index("_")]) if k.startswith("s") and k[1].isdigit() else -1, k)):
        x, y = a[key], b[key]
        if x.shape != y.shape:
            print(f"{key}: shapes {x.shape} and {y.shape}")
            continue
        if x.dtype.kind in "iu":
            same = np.array_equal(x, y)
            note = "same" if same else f"differ in {int((x != y).sum())} of {x.size} (e.g. {x.ravel()[:6]} / {y.ravel()[:6]})"
            print(f"{key}: {note}")
        else:
            diff = np.abs(x - y)
            scale = np.abs(x).max() or 1.0
            print(f"{key}: max |difference| {diff.max():.2e} (median {np.median(diff):.2e}), largest |value| {scale:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cpu", "metal", "cuda"], default="cpu")
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--save")
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args.device, args.worlds, args.steps, args.save)


if __name__ == "__main__":
    main()
