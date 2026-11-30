# warp-on-metal

**A vibe-coded weekend project, made fast by an autoresearch loop:
[Running Newton physics on a Mac's GPU](https://woll-an.github.io/writing/newton-on-metal/)** tells how.

Run [NVIDIA Warp](https://github.com/NVIDIA/warp)'s kernels on Apple's GPU through Metal, so that
[Newton](https://github.com/newton-physics/newton) and its [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
solver simulate on a Mac's GPU rather than on one CPU core. Newton and MuJoCo Warp run unchanged: the same Python code
runs the same kernels. On a Mac mini with an Apple M5 Pro, Newton's Unitree G1 simulates 44 times faster than on its
CPU at 1,024 worlds, at about half an NVIDIA L4's speed; the Go2 reaches 81% of the L4's speed there, and 99% at 4,096
worlds.

This is research code: it works for the scenes below and has been tested on an Apple M5 Pro; expect gaps elsewhere.

## How it works

![Newton's Python kernel becomes C++ that Warp generates; Warp compiles it for NVIDIA GPUs or the CPU, and the backend
rewrites it to Metal for the Apple GPU](docs/three-paths.svg)

`warp_on_metal.backend.install()` turns Warp's CPU device into one whose kernels run on the GPU:

- **Memory:** the CPU device's memory becomes one Metal buffer that the CPU and the GPU share (Apple silicon's memory is
  unified), so a Warp array is both a host and a GPU array, and NumPy and torch views of it keep working.
- **Kernels:** Warp generates C++ for each kernel's CPU launch. The backend rewrites that C++ into the Metal Shading
  Language (`port.py`), with a prelude for Warp's builtins (`metal_crt.h`), and dispatches it on the GPU. A launch has
  at most 65,536 threads, each running several of its indices.
- **Launches:** `batch()` encodes launches into one command buffer, flushed before any host access. `record()` records
  a step's launches once and `Recording.replay()` encodes them again from C, as a CUDA graph replays a step. A solver
  loop whose condition the host checks runs ahead as many iterations as it took the last time.
- **Fallbacks:** a launch that Metal can't run (a backward pass, a kernel that reads a mesh's host memory or takes
  float64 values, a module that doesn't compile) runs on the CPU, on the same memory.
- **Sizing and replacements:** `mujoco_warp_sizing.size_for_gpu()` and `newton_sizing.size_for_gpu()` give MuJoCo
  Warp's and Newton's launches a GPU's sizes (Warp's CPU device gets a CPU's), and replace some of their kernels with
  ones that compute the same for a GPU (`mujoco_warp_kernels.py`, `newton_kernels.py`): the solver's per-world
  Cholesky factors and solves, J^T D J and the mass matrix's factor by a SIMD group per world in registers; the narrow
  phase's pairs sorted by shape types; the forward kinematics by a SIMD group per articulation; the accumulations up
  the bodies' tree in one launch. Each computes what the kernel it replaces does: the tests compare the solver's with
  MuJoCo Warp's own.

![Without recording, Python launches every kernel of a step, about 1,200 of them; recorded once, a step's launches are
replayed from C](docs/record-replay.svg)

Guards against hanging the GPU, which would freeze the whole machine: every loop of a ported kernel has a limit
(`WARP_METAL_LOOP_LIMIT`, 65,536 iterations), past which the kernel stops and the launch raises, naming the loop; a
replayed batch that runs over 10 s ends the process; and `install()` declines (kernels stay on the CPU, with a warning)
when the GPU is over 50% busy, less than 30% of the memory is free, or another process runs kernels with it.

## Requirements

An Apple silicon Mac, macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/). The Xcode Command Line Tools
(`xcode-select --install`): the backend compiles its small Objective-C++ runtime with `xcrun clang++` the first time it
loads, into `~/Library/Caches/warp_metal`.

## Run the example

```bash
uv sync --extra newton
uv run examples/robots.py --worlds 1024                                  # the Go2 on the GPU
WARP_METAL_ARENA_GB=16 uv run examples/robots.py --robot g1 --worlds 1024  # the G1
uv run examples/robots.py --robot anymal_c --worlds 1024                 # the ANYmal C
uv run examples/robots.py --worlds 64 --device cpu                       # on the CPU, for comparison
```

The example simulates a robot in many worlds on a flat ground (Newton's collision pipeline, MuJoCo Warp's solver),
with random joint position targets around its standing pose, and prints the samples per second: a sample is one world
advanced by one control step. The robots:

| `--robot` | Model | DoFs | Control step |
| --- | --- | ---: | --- |
| `go2` | MuJoCo Menagerie's Unitree Go2 | 18 | 2 physics steps of 5 ms |
| `g1` | newton-assets' Unitree G1 (its collision meshes as boxes) | 35 | 6 physics steps of 1/360 s |
| `anymal_c` | newton-assets' ANYbotics ANYmal C (its URDF) | 18 | 4 physics steps of 5 ms |

The first run compiles the kernels for a minute or two; they are cached. To check that the GPU simulates what the CPU
does, run both from the same targets and compare their joint states:

```bash
uv run examples/robots.py --device cpu --worlds 64 --samples 50 --warmup 0 --save cpu.npz
uv run examples/robots.py --device metal --worlds 64 --samples 50 --warmup 0 --save metal.npz
uv run examples/compare.py cpu.npz metal.npz
```

## Results

`examples/robots.py` on a Mac mini with an Apple M5 Pro (20 GPU cores, 64 GB, macOS 27.2), one run of about 10 s each
(1,024 worlds: the mean of two, within 0.2%); and `examples/robots.py --device cuda` on an NVIDIA L4 (Google Cloud
g2-standard-16, driver 580), the mean of two runs that agreed within 2%. warp-lang 1.16.0, newton 1.5.2, mujoco-warp
3.11.0 on both. In samples per second.

![Samples per second by number of worlds, M5 Pro GPU against an NVIDIA L4, for the G1, the Go2 and the ANYmal C, with
the M5 Pro's share of the L4's speed](docs/speed-vs-l4.svg)

The Go2:

| Worlds | M5 Pro CPU | M5 Pro GPU (Metal) | L4 (CUDA) | M5 Pro GPU / L4 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 242 | 14,600 | 22,620 | 65% |
| 256 | 279 | 47,839 | 61,674 | 78% |
| 1,024 | 262 | 91,487 | 112,552 | 81% |
| 4,096 | | 127,823 | 129,188 | 99% |

The G1 (on the M5 Pro with `WARP_METAL_ARENA_GB=16`):

| Worlds | M5 Pro CPU | M5 Pro GPU (Metal) | L4 (CUDA) | M5 Pro GPU / L4 |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 679 | 6,740 | 10,299 | 65% |
| 256 | 736 | 18,195 | 29,372 | 62% |
| 1,024 | 746 | 32,789 | 62,388 | 53% |
| 4,096 | | 43,471 | 77,995 | 56% |

The ANYmal C:

| Worlds | M5 Pro GPU (Metal) | L4 (CUDA) | M5 Pro GPU / L4 |
| ---: | ---: | ---: | ---: |
| 64 | 12,547 | 23,967 | 52% |
| 256 | 43,889 | 71,418 | 61% |
| 1,024 | 88,460 | 143,681 | 62% |
| 4,096 | 125,802 | 176,137 | 71% |

On the CPU, Warp runs a launch's threads one after the other on one core, so more worlds don't help. The M5 Pro's GPU
numbers vary between runs (a few percent; more under sustained load). On CUDA, the example replays each control step as
a CUDA graph, as Newton's own examples do, without this package.

From the same targets (64 worlds, 50 control steps), both GPUs simulate what the CPU does, to float32's rounding:
no world turns non-finite, and the Go2's joint positions differ by 2.4e-7 rad (median) on both, and at most by 3.6e-6
rad on the M5 Pro and 2.4e-6 rad on the L4. The G1, which falls under random targets without a balance controller,
agrees with the CPU until it falls, on both GPUs; then the contacts of its falls amplify float32's rounding, and single
worlds part, as much on CUDA as on Metal:

| G1 against the CPU, joint positions | after 5 control steps: median, max | after 50: median, max |
| --- | ---: | ---: |
| M5 Pro GPU (Metal) | 2.8e-7, 6.0e-5 rad | 1.8e-4, 1.0 rad |
| L4 (CUDA) | 3.1e-7, 1.4e-3 rad | 5.8e-5, 0.75 rad |

The shared buffer that holds Warp's CPU memory defaults to 2 GB: MuJoCo Warp at 4,096 worlds, or the G1 at 1,024,
need more (`WARP_METAL_ARENA_GB`).

## Probes

`probes/` holds the scripts that found where a GPU's results part from the CPU's, and where its time goes:

| Probe | What it does |
| --- | --- |
| `one_step.py` | Saves a physics step's intermediate results (contacts, constraints, inertias, mass matrix, accelerations) on two devices and compares them. |
| `eig3.py` | Checks Warp's `wp.eig3` against NumPy (it found a port bug that made Metal's wrong). |
| `mjw_robots.py` | Runs MuJoCo Warp alone (its own collisions) on the Go2 or the G1, to compare Metal backends of Warp on the same work; `--probe-graph` prints what a diagnostic writes after the mesh graph when a run fails. |
| `hillclimb.py` | Runs MuJoCo Warp's mesh support function alone, on Metal against the CPU. |
| `profile_robot.py` | Times each kernel of a control step (`WARP_METAL_PROFILE=1`: each launch on its own). |
| `step_time.py` | Splits a replayed control step's wall time into the GPU's busy time and the host's waits. |
| `cholesky2_time.py`, `mfactor2.py`, `mfactor2_sim.py` | Time and check the SIMD-group Cholesky kernels, alone and in MuJoCo Warp's forward pass. |

## Tests

```bash
uv run pytest
```

The tests of `test_backend.py` and `test_gpu_kernels.py` run kernels on the GPU, and are skipped where the backend
declines.

## Settings

Environment variables, for debugging mostly:

| Variable | Effect |
| --- | --- |
| `WARP_METAL_ARENA_GB` | The size of the shared buffer that holds Warp's CPU memory (2 GB). |
| `WARP_METAL_SCRATCH_MB` | The scratch memory of the tile operations (256 MB). |
| `WARP_METAL_MAX_THREADS` | The threads of a launch, at most (65,536); each runs several indices. |
| `WARP_METAL_CPU_MODULES` | Modules (parts of their names, comma-separated) whose kernels stay on the CPU. |
| `WARP_METAL_LOOP_LIMIT` | The iterations after which a ported loop stops its kernel (65,536). |
| `WARP_METAL_GPU_TIMEOUT_S` | How long a replayed batch may run on the GPU (10 s) before the process exits to stop it. |
| `WARP_METAL_NO_COOP` | Kernels (parts of their names, comma-separated) whose tiles don't run cooperatively, a SIMD group per tile block. |
| `WARP_METAL_PROFILE` | Time each kernel (launches not batched: slower). |
| `WARP_METAL_TRACE` | Print each launch before it runs, alone (to find one that hangs). |
| `WARP_METAL_VERBOSE` | Say which kernels run on the CPU, and why. |
| `WARP_METAL_CACHE` | Where the compiled runtime and the ported kernels go. |

## License

Apache License 2.0: see `LICENSE` and `NOTICE`.
