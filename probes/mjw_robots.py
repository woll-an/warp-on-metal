"""MuJoCo Warp alone (no Newton) on a robot in many worlds, on one of three backends, for comparing Metal backends of
Warp on the same work (Newton's collision pipeline doesn't run on every backend): the samples per second, and the joint
positions after a run, saved.

    uv run probes/mjw_robots.py --backend ours --worlds 1024      # warp_on_metal: Warp's CPU device on the GPU
    uv run probes/mjw_robots.py --backend innate --worlds 1024    # innate-inc/warp-metal's metal:0 device
    uv run probes/mjw_robots.py --backend cpu --worlds 64         # Warp's CPU device
    uv run probes/mjw_robots.py --robot g1 --backend ours         # the G1

A sample is a world stepped by one control step: new joint position targets (the standing pose plus a uniform offset of
up to 0.25 rad, drawn on the device), then the robot's MuJoCo Warp steps (its own collision detection). The models'
motors become position actuators, with examples/robots.py's gains and steps: the Go2 (MuJoCo Menagerie's) 2 steps of
5 ms, stiffness 20, damping 0.5; the G1 (newton-assets' 29-joint MJCF, its collision meshes as they are) 6 steps of
1/360 s, stiffness 500, damping 10. The innate backend needs its warp-metal wheel and its patched MuJoCo Warp
(innate-inc/warp-metal's README); the others, this repository's.
"""

import argparse
import os
import time

import numpy as np

SCALE = 0.25
# Per robot: stiffness, damping, physics step (s), physics steps per sample, contacts and constraints per world.
ROBOTS = {"go2": (20.0, 0.5, 0.005, 2, 160, 256), "g1": (500.0, 10.0, 1.0 / 360.0, 6, 160, 512)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["ours", "innate", "cpu"], required=True)
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="go2")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=None, help="control steps to time (default: about 10 s)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--save")
    parser.add_argument("--debug", action="store_true", help="Warp's debug mode: array bounds checked (CPU)")
    parser.add_argument("--hunt", help="ours: step until a kernel fails; save the state before the failing step here")
    parser.add_argument("--group", type=int, default=1, help="--hunt: control steps per batch, between host waits")
    parser.add_argument("--from-state", help="start from a state --hunt saved, run one control step, and stop")
    parser.add_argument("--probe-graph", action="store_true",
                        help="pad the mesh graph with 64 slots for a patched MuJoCo Warp to write into; print them")
    parser.add_argument("--no-record", action="store_true", help="launch every control step, no recording or capture")
    args = parser.parse_args()
    if args.backend == "ours":
        from warp_on_metal import backend, mujoco_warp_sizing

        if not backend.install():
            raise SystemExit("Metal declined (see the warning above)")
        mujoco_warp_sizing.size_for_gpu()
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    if args.debug:
        wp.config.mode = "debug"
    device = wp.get_device("metal:0" if args.backend == "innate" else "cpu")
    STIFFNESS, DAMPING, DT, STEPS_PER_SAMPLE, NCONMAX, NJMAX = ROBOTS[args.robot]

    if args.robot == "go2":
        from robot_descriptions import go2_mj_description

        spec = mujoco.MjSpec.from_file(os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml"))
    else:
        import newton.utils

        spec = mujoco.MjSpec.from_file(str(newton.utils.download_asset("unitree_g1") / "mjcf" / "g1_29dof.xml"))
    spec.option.timestep = DT
    if args.robot == "g1":
        # Implicit in the actuators' damping (MuJoCo's choice for stiff position actuators): with Euler, the G1's
        # stiffness of 500 turned worlds non-finite, on the CPU too.
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # MuJoCo Warp's convex collisions take no margin (Menagerie's Go2 has 1 mm on some geoms).
    for geom in spec.geoms:
        geom.margin = 0.0
    for actuator in spec.actuators:
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.gainprm[0] = STIFFNESS
        actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        actuator.biasprm[:3] = [0.0, -STIFFNESS, -DAMPING]
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    if mjm.nkey:
        mujoco.mj_resetDataKeyframe(mjm, mjd, mjm.key("home").id)
    mujoco.mj_forward(mjm, mjd)
    joint_qpos = mjm.jnt_qposadr[mjm.actuator_trnid[:, 0]]
    home = np.tile(mjd.qpos[joint_qpos].astype(np.float32), args.worlds)

    @wp.kernel
    def targets(home: wp.array[wp.float32], step: wp.array[wp.int32], nu: int, scale: float,
                ctrl: wp.array2d[wp.float32]):
        i = wp.tid()
        state = wp.rand_init(12345 + step[0], i)
        ctrl[i // nu, i % nu] = home[i] + scale * (2.0 * wp.randf(state) - 1.0)

    @wp.kernel
    def next_step(step: wp.array[wp.int32]):
        step[0] = step[0] + 1

    with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nworld=args.worlds, naconmax=NCONMAX * args.worlds, njmax=NJMAX)
        home_wp = wp.array(home, dtype=wp.float32)
        if args.probe_graph:
            graph = m.mesh_graph.numpy()
            m.mesh_graph = wp.array(np.concatenate([graph, np.zeros(64, graph.dtype)]), dtype=wp.int32)
            graph_size = len(graph)
        step = wp.zeros(1, dtype=wp.int32)

    def control_step() -> None:
        wp.launch(targets, dim=args.worlds * mjm.nu, inputs=[home_wp, step, mjm.nu, SCALE, d.ctrl], device=device)
        wp.launch(next_step, dim=1, inputs=[step], device=device)
        for _ in range(STEPS_PER_SAMPLE):
            mjw.step(m, d)

    state_fields = ("qpos", "qvel", "act", "qacc_warmstart", "time")
    if args.from_state:
        saved = np.load(args.from_state)
        for name in state_fields:
            getattr(d, name).assign(saved[name])
        step.assign(saved["step"])
        start = time.perf_counter()
        make_runner(args.backend, device, control_step, record=False)(args.group)
        print(f"{args.group} control steps from {args.from_state} on {args.backend} in {time.perf_counter() - start:.2f} s; "
              f"finite: {bool(np.isfinite(d.qpos.numpy()).all())}")
        return
    if args.hunt:
        run_one = make_runner(args.backend, device, control_step, record=False)
        for n in range(0, args.samples or 5000, args.group):
            snapshot = {name: getattr(d, name).numpy().copy() for name in state_fields} | {"step": step.numpy().copy()}
            try:
                run_one(args.group)
            except RuntimeError as error:
                np.savez(args.hunt, **snapshot)
                print(f"control steps {n} to {n + args.group - 1} failed ({str(error)[:90]}): the state before them "
                      f"saved to {args.hunt}")
                return
        print(f"no failure in {n + args.group} control steps, {args.group} per batch")
        return

    replay_ = make_runner("cpu" if args.no_record and args.backend != "ours" else args.backend, device, control_step,
                          record=not args.no_record)

    def replay(n: int) -> None:
        try:
            replay_(n)
        except RuntimeError:
            if args.probe_graph:
                print("probe after the failure: graph size", graph_size, "slots",
                      m.mesh_graph.numpy()[graph_size:].tolist())
            raise
    replay(args.warmup)
    if args.samples is None:
        start = time.perf_counter()
        replay(10)
        samples = max(10, int(10.0 / ((time.perf_counter() - start) / 10)))
    else:
        samples = args.samples
    start = time.perf_counter()
    replay(samples)
    elapsed = time.perf_counter() - start
    if args.probe_graph:
        tail = m.mesh_graph.numpy()[graph_size:]
        names = ["count", "graphadr", "numvert", "start_imax", "imax", "prev", "i", "subidx", "vertadr", "vertnum",
                 "index", "edge_localid", "slot0"]
        print("probe:", dict(zip(names, tail[:13].tolist())), "edges around i:", tail[14:22].tolist(),
              "edge starts of prev, prev+1:", tail[24:26].tolist())
    print(f"{args.robot} on {args.backend}: {args.worlds} worlds, {samples} samples each in {elapsed:.2f} s: "
          f"{samples * args.worlds / elapsed:,.0f} samples/s")
    if args.save:
        np.savez(args.save, joint_q=d.qpos.numpy(), joint_qd=d.qvel.numpy())
        print(f"saved the joint states to {args.save}")


def make_runner(backend_name: str, device, control_step, record: bool = True):
    """A function that runs n control steps and waits for them: the first launched, the next recorded (a CUDA-like
    graph: Warp's capture on metal:0, warp_on_metal's recording on its device), the others replayed."""
    import warp as wp

    state = {"steps": 0, "graph": None}

    def run(n: int) -> None:
        if backend_name == "cpu":
            for _ in range(n):
                control_step()
        elif backend_name == "innate":
            for _ in range(n):
                if state["graph"] is not None:
                    wp.capture_launch(state["graph"])
                elif state["steps"] > 0:
                    with wp.ScopedCapture(device=device) as capture:
                        control_step()
                    state["graph"] = capture.graph
                    wp.capture_launch(state["graph"])
                else:
                    control_step()
                state["steps"] += 1
        else:
            from warp_on_metal import backend

            with backend.batch():
                for _ in range(n):
                    if state["graph"] is not None:
                        state["graph"].replay()
                    elif state["steps"] > 0 and record:
                        recording = backend.record(control_step)
                        if isinstance(recording, str):
                            raise RuntimeError(f"can't record the control step: {recording}")
                        state["graph"] = recording
                    else:
                        control_step()
                    state["steps"] += 1
            backend.flush()
        wp.synchronize_device(device)

    return run


if __name__ == "__main__":
    main()
