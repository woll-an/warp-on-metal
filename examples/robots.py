"""Simulate a robot in many worlds with Newton and its MuJoCo Warp solver, on Apple's GPU (Metal: Warp's CPU device,
its kernels on the GPU), on the CPU, or on an NVIDIA GPU (CUDA), and report the samples per second.

A sample is one world stepped by one control step: new joint position targets (the standing pose plus a uniform offset
of up to 0.25 rad, drawn on the device), then the robot's physics steps (Newton's collision pipeline, then the
solver), its joints held by PD control, on a flat ground. The robots (`ROBOTS`):

- go2: MuJoCo Menagerie's Unitree Go2 (18 DoFs), 2 physics steps of 5 ms, stiffness 20, damping 0.5.
- anymal_c: newton-assets' ANYbotics ANYmal C (18 DoFs, its URDF), 4 physics steps of 5 ms (a 50 Hz frame),
  stiffness 150, damping 5: as Newton's own ANYmal C example. (Newton's ANYmal D is USD only, which needs usd-core.)
- g1: newton-assets' Unitree G1, 29 joints (35 DoFs, its MJCF), its collision meshes as bounding boxes, 6 physics steps
  of 1/360 s (a 60 Hz frame), stiffness 500, damping 10: as Newton's own G1 example.

    uv run examples/robots.py --worlds 1024                       # the Go2 on Apple's GPU
    uv run examples/robots.py --robot g1 --worlds 1024            # the G1
    uv run examples/robots.py --worlds 64 --device cpu            # on the CPU
    uv run examples/robots.py --worlds 1024 --device cuda         # on an NVIDIA GPU (Linux), as a CUDA graph
    uv run examples/robots.py --worlds 64 --save metal.npz        # save the joint states, see compare.py
    uv run examples/robots.py --device metal:0                    # a Warp with its own Metal device
"""

import argparse
import dataclasses
import pathlib
import time
from collections.abc import Callable

import numpy as np

ACTION_SCALE = 0.25


@dataclasses.dataclass(frozen=True)
class Robot:
    """A robot of the benchmark: its model, its PD gains and its control step."""

    load: Callable
    """Adds the robot to a ModelBuilder (newton, builder) and sets its standing pose."""

    stiffness: float
    damping: float
    dt: float
    """The physics step, s."""

    physics_steps: int
    """Physics steps per control step (a sample)."""

    nconmax: int = 160
    """Contacts per world."""

    njmax: int = 256
    """Constraints per world."""


def _load_go2(newton, builder) -> None:
    import mujoco
    from robot_descriptions import go2_mj_description

    mjcf = go2_mj_description.MJCF_PATH
    builder.add_mjcf(mjcf, enable_self_collisions=False, parse_visuals=False, parse_meshes=False)
    home = mujoco.MjModel.from_xml_path(mjcf).key("home").qpos  # MuJoCo's free joint: pos, quat (w, x, y, z)
    builder.joint_q[:3] = home[:3].tolist()
    builder.joint_q[3:7] = [home[4], home[5], home[6], home[3]]  # Newton's quaternion: (x, y, z, w)
    builder.joint_q[7:] = home[7:].tolist()


def _load_g1(newton, builder) -> None:
    path = newton.utils.download_asset("unitree_g1")
    # Its own floor left out: the benchmark adds one ground for all the worlds.
    builder.add_mjcf(str(path / "mjcf" / "g1_29dof.xml"), enable_self_collisions=False, parse_visuals=False,
                     ignore_names=["floor"])
    # Its standing pose: the model's (no keyframe), the pelvis 0.793 m above the ground. Its collision meshes as
    # bounding boxes, as Newton's G1 example: every collision is then between primitives.
    builder.approximate_meshes("bounding_box")


def _load_anymal_c(newton, builder) -> None:
    import warp as wp

    # As Newton's ANYmal C example (example_robot_anymal_c_walk): its URDF (boxes and cylinders), its armature, its
    # standing pose 0.62 m above the ground.
    # Its visuals left out: their Collada meshes would need pycollada.
    import re
    import tempfile

    urdf = (newton.utils.download_asset("anybotics_anymal_c") / "urdf" / "anymal.urdf").read_text()
    collisions_only = pathlib.Path(tempfile.mkdtemp()) / "anymal.urdf"
    collisions_only.write_text(re.sub(r"<visual\b.*?</visual>", "", urdf, flags=re.DOTALL))
    builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(armature=0.06, limit_ke=1.0e3, limit_kd=1.0e1)
    builder.add_urdf(
        str(collisions_only),
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.62), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.pi * 0.5)),
        floating=True, enable_self_collisions=False, collapse_fixed_joints=True, ignore_inertial_definitions=False,
    )
    pose = {"HAA": 0.0, "HFE": 0.4, "KFE": -0.8}  # the front legs; the hind legs bend the other way
    for i, label in enumerate(builder.joint_label):
        leg, _, joint = label.rsplit("/", 1)[-1].partition("_")
        if joint in pose:
            builder.joint_q[i + 6] = pose[joint] * (1.0 if leg.endswith("F") else -1.0)


ROBOTS = {
    "anymal_c": Robot(load=_load_anymal_c, stiffness=150.0, damping=5.0, dt=0.005, physics_steps=4),
    "go2": Robot(load=_load_go2, stiffness=20.0, damping=0.5, dt=0.005, physics_steps=2),
    "g1": Robot(load=_load_g1, stiffness=500.0, damping=10.0, dt=1.0 / 360.0, physics_steps=6, njmax=512),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=sorted(ROBOTS), default="go2")
    parser.add_argument("--device", choices=["metal", "cpu", "cuda", "metal:0"], default="metal",
                        help="metal: this package; metal:0: a Warp with a Metal device (e.g. innate-inc/warp-metal's)")
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=None, help="control steps to time (default: about 10 s)")
    parser.add_argument("--warmup", type=int, default=20, help="control steps before timing")
    parser.add_argument("--save", help="save the joint states after the run to this .npz file")
    args = parser.parse_args()

    # Before Warp allocates anything: Warp's CPU device's memory becomes memory Metal shares with the CPU.
    if args.device == "metal":
        from warp_on_metal import backend, mujoco_warp_sizing, newton_sizing

        if not backend.install():
            raise SystemExit("Metal isn't available (see the warning above)")
        # MuJoCo Warp and Newton size some launches for a CPU on Warp's CPU device: for a GPU here.
        mujoco_warp_sizing.size_for_gpu()
        newton_sizing.size_for_gpu()
        # Newton's narrow phase and shape bounds read meshes, host memory, for mesh-like shapes only: the robots have
        # none (the G1's are bounding boxes).
        for kernel in ("narrow_phase", "compute_shape_aabbs"):
            backend.allow_unused_host_objects(kernel, "only primitive shapes collide")

    import newton
    import newton.utils
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    newton.use_coord_layout_targets = True  # joint targets by coordinate, as Newton 1.5 recommends
    sim = RobotWorlds(ROBOTS[args.robot], args.worlds, args.device, newton=newton)
    sim.run(args.warmup)
    if args.samples is None:
        sim.run(10)  # compiled: time 10 samples to size a run of about 10 s
    samples = args.samples or sim.samples_in(seconds=10.0)
    start = time.perf_counter()
    sim.run(samples)
    elapsed = time.perf_counter() - start
    print(f"{args.robot} on {args.device}: {args.worlds} worlds, {samples} samples each in {elapsed:.2f} s: "
          f"{samples * args.worlds / elapsed:,.0f} samples/s")
    if args.save:
        sim.save(args.save)


class RobotWorlds:
    """The robot in `worlds` worlds, its control steps run as Newton's examples run on CUDA: recorded once and
    replayed, as a CUDA graph on `cuda`, as Metal command buffers on `metal`; on `cpu`, launched one by one."""

    def __init__(self, robot_cfg: Robot, worlds: int, device: str, newton):
        import warp as wp

        self._wp = wp
        self.cfg = robot_cfg
        self._metal = device == "metal"
        # CUDA, or a Warp device of Metal's own (metal:0): its step is captured as a graph, as on CUDA.
        self._cuda = device in ("cuda", "metal:0")
        # This package's Metal runs Warp's CPU device's kernels: the arrays are the CPU device's.
        self._device = wp.get_device({"cuda": "cuda:0", "metal:0": "metal:0"}.get(device, "cpu"))
        self.worlds = worlds
        robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverMuJoCo.register_custom_attributes(robot)
        robot_cfg.load(newton, robot)
        for dof in range(6, robot.joint_dof_count):
            robot.joint_target_ke[dof] = robot_cfg.stiffness
            robot.joint_target_kd[dof] = robot_cfg.damping
            robot.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(robot, worlds)
        builder.add_ground_plane()
        self.model = builder.finalize(device=self._device)
        nconmax, njmax = robot_cfg.nconmax, robot_cfg.njmax
        self.solver = newton.solvers.SolverMuJoCo(self.model, njmax=njmax, nconmax=nconmax, use_mujoco_contacts=False)
        self.pipeline = newton.CollisionPipeline(
            self.model, broad_phase="sap", rigid_contact_max=nconmax * worlds, include_static_kinematic_pairs=False
        )
        if self._metal:
            # The same sweep and prune, its sort with tiles on the GPU: Warp's segmented sort runs on the host on
            # Warp's CPU device.
            self.pipeline.broad_phase = newton.geometry.BroadPhaseSAP(
                self.model.shape_world, shape_flags=self.model.shape_flags, sort_type="tile", device="cpu"
            )
        self.contacts = self.pipeline.contacts()
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        # The standing pose's joint positions, per world, and a counter that seeds each control step's targets.
        dofs, self._coords = robot.joint_dof_count, robot.joint_coord_count
        home_q = np.tile(np.asarray(robot.joint_q[7:], np.float32), worlds)
        self._home = wp.array(home_q, dtype=wp.float32, device=self._device)
        self._step = wp.zeros(1, dtype=wp.int32, device=self._device)
        self._dofs, self._actuated = dofs, dofs - 6
        self._recording = None
        self._graph = None
        self._steps_run = 0
        self._seconds_per_sample: float | None = None

    def set_targets(self) -> None:
        """The control step's joint targets: the standing pose plus random offsets."""
        wp = self._wp
        wp.launch(
            _random_targets,
            dim=self.worlds * self._actuated,
            inputs=[self._home, self._step, self._actuated, self._coords, ACTION_SCALE, self.control.joint_target_q],
            device=self._device,
        )
        wp.launch(_next_step, dim=1, inputs=[self._step], device=self._device)

    def physics_step(self) -> None:
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.cfg.dt)
        self.state_0.assign(self.state_1)

    def _control_step(self) -> None:
        self.set_targets()
        for _ in range(self.cfg.physics_steps):
            self.physics_step()

    def run(self, samples: int) -> None:
        """Steps all the worlds `samples` control steps, and waits for them."""
        wp = self._wp
        start = time.perf_counter()
        if self._cuda:
            for _ in range(samples):
                if self._graph is not None:
                    wp.capture_launch(self._graph)
                elif self._steps_run > 0:
                    # The first step compiled the kernels and allocated the buffers: capture the next one.
                    with wp.ScopedCapture(device=self._device) as capture:
                        self._control_step()
                    self._graph = capture.graph
                    wp.capture_launch(self._graph)
                else:
                    self._control_step()
                self._steps_run += 1
        elif not self._metal:
            for _ in range(samples):
                self._control_step()
        else:
            from warp_on_metal import backend

            with backend.batch():
                for _ in range(samples):
                    if self._recording is not None:
                        self._recording.replay()
                    elif self._steps_run > 0:
                        # The first step compiled the kernels and allocated the buffers: record the next one.
                        recording = backend.record(self._control_step)
                        if isinstance(recording, str):
                            raise RuntimeError(f"can't record the control step: {recording}")
                        self._recording = recording
                    else:
                        self._control_step()
                    self._steps_run += 1
            backend.flush()
        wp.synchronize()
        self._seconds_per_sample = (time.perf_counter() - start) / max(samples, 1)

    def samples_in(self, seconds: float) -> int:
        """The control steps that take about `seconds`, from the last run's speed."""
        assert self._seconds_per_sample is not None
        return max(10, int(seconds / self._seconds_per_sample))

    def save(self, path: str) -> None:
        np.savez(
            path,
            joint_q=self.state_0.joint_q.numpy().reshape(self.worlds, -1),
            joint_qd=self.state_0.joint_qd.numpy().reshape(self.worlds, -1),
        )
        print(f"saved the joint states to {path}")


def _make_kernels():
    import warp as wp

    @wp.kernel
    def random_targets(
        home: wp.array[wp.float32],
        step: wp.array[wp.int32],
        actuated: int,
        coords: int,
        scale: float,
        targets: wp.array[wp.float32],
    ):
        # The standing pose plus scale times a uniform offset in [-1, 1], from a seed that changes each control step.
        i = wp.tid()
        world, joint = i // actuated, i % actuated
        state = wp.rand_init(12345 + step[0], i)
        targets[world * coords + 7 + joint] = home[i] + scale * (2.0 * wp.randf(state) - 1.0)

    @wp.kernel
    def next_step(step: wp.array[wp.int32]):
        step[0] = step[0] + 1

    return random_targets, next_step


_random_targets = _next_step = None

if __name__ == "__main__":
    _random_targets, _next_step = _make_kernels()
    main()
