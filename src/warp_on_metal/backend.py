"""Warp's CPU device, with its kernels run by Apple's GPU through Metal.

`install()` makes the CPU device's memory one shared Metal buffer (the arena: Apple silicon's memory is unified, so a
Warp array is both a host and a GPU array) and runs each CPU launch as a Metal dispatch of the kernel's generated code
ported to Metal Shading Language (`port`). Everything else stays Warp's CPU device: host reads and writes, numpy and
torch views, Warp's host functions (copies, sorts, scans). A launch that Metal can't run (a backward pass, a module that
doesn't compile, an array outside the arena) runs on the CPU, on the same memory.

Each launch completes before `wp.launch` returns, as on the CPU, unless batched (`batch()`): then the GPU work is
flushed before any host access Warp makes (`wp.synchronize`, `numpy()`, copies) and at the end of the block.
"""

import ctypes
import dataclasses
import fcntl
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import types
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
import warp._src.context as wpc
import warp._src.types as wpt

from warp_on_metal import loops, port

_HERE = Path(__file__).parent
_CACHE = Path(os.environ.get("WARP_METAL_CACHE", Path.home() / "Library/Caches/warp_metal"))
_lib: ctypes.CDLL | None = None
_arena = (0, 0)  # host base, size
_cpu_invoke = wpc.invoke
_modules: dict[tuple[int, str, bool], "_MetalModule | None"] = {}
_layouts: dict[tuple, tuple[int, list[int]]] = {}
_batching = 0
# The kernels launched since the last flush (named when a batch fails).
_batch_kernels: set[str] = set()
# Each launch's kernel printed before it runs (e.g. to find one that hangs), and run alone (WARP_METAL_TRACE=1).
_trace = bool(os.environ.get("WARP_METAL_TRACE"))
# Per kernel: launches, GPU seconds, threads of the last launch (with WARP_METAL_PROFILE, launches not batched).
_profile: dict[str, list] | None = {} if os.environ.get("WARP_METAL_PROFILE") else None
stats = {"metal": 0, "coop": 0, "cpu_fallback": 0, "compile_s": 0.0, "port_s": 0.0}
_fallback_reasons: dict[str, str] = {}


def _native() -> ctypes.CDLL:
    src = _HERE / "native" / "warp_metal.mm"
    out = _CACHE / f"libwarp_metal_{hashlib.sha1(src.read_bytes()).hexdigest()[:12]}.dylib"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "xcrun",
            "clang++",
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            str(src),
            "-o",
            str(out),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out))
    sig = {
        "wm_init": ([ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t], ctypes.c_int),
        "wm_last_error": ([], ctypes.c_char_p),
        "wm_arena_base": ([], ctypes.c_void_p),
        "wm_arena_size": ([], ctypes.c_size_t),
        "wm_bytes_used": ([], ctypes.c_size_t),
        "wm_alloc": ([ctypes.c_size_t], ctypes.c_void_p),
        "wm_free": ([ctypes.c_void_p], None),
        "wm_compile": ([ctypes.c_char_p], ctypes.c_void_p),
        "wm_pipeline": ([ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_void_p),
        "wm_launch": (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int],
            ctypes.c_int,
        ),
        "wm_sync": ([], ctypes.c_int),
        "wm_copy": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
        "wm_fill": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t], ctypes.c_int),
        "wm_scan_int": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], ctypes.c_int),
        "wm_record_begin": ([], ctypes.c_int),
        "wm_record_pause": ([ctypes.c_int], None),
        "wm_record_loop_begin": ([ctypes.c_void_p], None),
        "wm_record_loop_end": ([ctypes.c_int], None),
        "wm_record_end": ([], ctypes.c_void_p),
        "wm_record_size": ([ctypes.c_void_p], ctypes.c_size_t),
        "wm_record_free": ([ctypes.c_void_p], None),
        "wm_replay": ([ctypes.c_void_p], ctypes.c_int),
        "wm_pending": ([], ctypes.c_int),
        "wm_last_gpu_seconds": ([], ctypes.c_double),
        "wm_scratch_used": ([], ctypes.c_uint32),
        "wm_scratch_capacity": ([], ctypes.c_size_t),
        "wm_traps": ([], ctypes.c_uint32),
        "wm_scratch_peak": ([], ctypes.c_uint32),
        "wm_trapped_loop": ([], ctypes.c_uint32),
        "wm_total_gpu_seconds": ([], ctypes.c_double),
        "wm_syncs": ([], ctypes.c_long),
        "wm_set_loop_limit": ([ctypes.c_uint32], None),
    }
    for name, (args, res) in sig.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, res
    return lib


def _error() -> str:
    assert _lib is not None
    return (_lib.wm_last_error() or b"").decode()


class _MetalModule:
    """A module's Metal library and its kernels' pipelines."""

    def __init__(self, module: wpc.Module, coop: bool = False):
        """A build of one thread per tile block (as Warp's CPU device), or a cooperative one (`coop`: a block of
        `COOP_BLOCK_DIM` threads, for wp.launch_tiled, see metal_crt.h)."""
        t0 = time.perf_counter()
        block_dim = COOP_BLOCK_DIM if coop else 1
        options = module.resolved_options.get(1) or module.resolve_options(wp.config, block_dim=1)
        options = options | {"output_arch": None, "enable_backward": False, "block_dim": block_dim}
        builder = wpc.ModuleBuilder(module, options, hasher=module.hashers.get(1))
        cuda = builder.codegen("cuda")
        # The generated code, the port's rules and its prelude: a change of either ports again.
        key = hashlib.sha1((cuda + port.VERSION + port.PRELUDE + str(coop)).encode()).hexdigest()
        # Its loops' ids start at its tag (from its key, so that a cached source keeps its ids).
        tag = int(key[:3], 16)
        cached = _CACHE / "ported" / f"{key}.metal"
        cached_loops = cached.with_suffix(".loops.json")
        if cached.exists() and cached_loops.exists():
            source = cached.read_text()
            bounded = [loops.Loop(**loop) for loop in json.loads(cached_loops.read_text())]
        else:
            source, _, bounded = port.metal_source(Path(wp.__file__).parent / "native", cuda, coop=coop, tag=tag)
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(source)
            cached_loops.write_text(json.dumps([dataclasses.asdict(loop) for loop in bounded]))
        for loop in bounded:
            _loops[loop.id] = (module.name, loop)
        stats["port_s"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        assert _lib is not None
        self.library = _lib.wm_compile(source.encode())
        stats["compile_s"] += time.perf_counter() - t1
        if not self.library:
            err = _error()
            (_CACHE / "failed").mkdir(parents=True, exist_ok=True)
            (_CACHE / "failed" / f"{module.name}.metal").write_text(source)
            (_CACHE / "failed" / f"{module.name}.txt").write_text(err)
            errors = [line for line in err.split("\n") if "error:" in line]
            raise RuntimeError(
                f"Metal compile of module {module.name} failed: {len(errors)} errors: " + "; ".join(errors[:3])
            )
        # The kernels that would follow pointers into host memory: they run on the CPU.
        self.host_kernels = port.host_object_kernels(cuda)
        # The kernels with an atomic Metal can't do (a 64-bit one, ...), which would race: they run on the CPU.
        self.atomic_kernels = port.unsupported_atomic_kernels(cuda)
        # The kernels that take float64 values or arrays, whose doubles the port holds in floats: they run on the CPU.
        self.float64_kernels = port.float64_kernels(cuda)
        # The kernels with tile operations (whose wp.launch_tiled launches run on cooperative builds).
        self.tile_kernels = set(port.kernels_using(cuda, port.TILE_OPS))
        # The kernels that take scratch (tiles, fixed arrays): their launches reset it first (a dispatch of its own).
        self.scratch_kernels = set(port.kernels_using(cuda, port.SCRATCH_OPS))
        self.pipelines: dict[str, tuple[int, int]] = {}
        self.coop = coop

    def pipeline(self, name: str) -> tuple[int, int]:
        p = self.pipelines.get(name)
        if p is None:
            assert _lib is not None
            max_threads = ctypes.c_int(0)
            handle = _lib.wm_pipeline(self.library, name.encode(), ctypes.byref(max_threads))
            if not handle:
                raise RuntimeError(f"Metal pipeline {name}: {_error()}")
            p = self.pipelines[name] = (handle, min(256, max_threads.value))
        return p


# Modules that run on the CPU, by a part of their name, and why (WARP_METAL_CPU_MODULES adds names, comma-separated).
CPU_MODULES: dict[str, str] = {}

# Kernels that run on Metal although they use Warp's host objects, by a part of their key, and why: their caller
# guarantees that the paths using them never run (see `allow_unused_host_objects`).
_unused_host_objects: dict[str, str] = {}


def allow_unused_host_objects(kernel_key_part: str, why: str) -> None:
    """Run the kernels whose key contains `kernel_key_part` on Metal, although they use Warp's host objects (a mesh, a
    BVH, ...), whose memory is the host's: the caller guarantees that no launch takes the paths that use them (e.g.
    Newton's narrow phases in a scene where no mesh collides). A launch that did would read host memory on the GPU."""
    _unused_host_objects[kernel_key_part] = why


# A cooperative tile block: one SIMD-group (Warp's tiles compute the same whatever the block's size).
COOP_BLOCK_DIM = 32
# The threads of a launch, at most (a multiple of 32: a SIMD group's lanes stay consecutive indices): more indices run
# on as many threads, each over several (port.kernels_over_indices). Launching a thread costs more than an index.
MAX_THREADS = int(os.environ.get("WARP_METAL_MAX_THREADS", 1 << 16))

# The most blocks a cooperative launch has: beyond, the launch keeps one thread per block. A block per world pays (its
# threads share the world's tiles); a block per ray (MuJoCo Warp's rays: a million blocks with 1024 environments) made
# one launch run past the GPU's timeout.
COOP_MAX_BLOCKS = 1 << 14

# The iterations of a loop, per entry, past which it stops and traps (wp_loop of metal_crt.h): every loop of a kernel,
# Warp's headers' too (loops.py). WARP_METAL_LOOP_LIMIT lowers it, to find a loop that runs long.
LOOP_LIMIT = int(os.environ.get("WARP_METAL_LOOP_LIMIT", 1 << 16))

# The bounded loops of the modules compiled, by id (loops.py): their module's name and the loop.
_loops: dict[int, tuple[str, loops.Loop]] = {}


def _trapped_loop() -> str:
    """The loop that trapped first in the last batch (where it is, its header), or what's known of it."""
    assert _lib is not None
    loop = _lib.wm_trapped_loop()
    if not loop:
        return "a loop"
    found = _loops.get(loop - 1)
    if found is None:
        return f"loop {loop - 1} (unknown)"
    module, bounded = found
    return f"loop {loop - 1} {bounded.code!r} (in {bounded.section} of module {module})"


class _Tiled(threading.local):
    """Whether wp.launch_tiled launches, in this thread (its launch on the CPU device asks for blocks of one thread)."""

    active = False

    ndim = 0
    """The dimensions of the launch's `dim` (without the block's, which launch_tiled appends)."""


_tiled = _Tiled()
# The kernels that ran cooperatively (WARP_METAL_NO_COOP: parts of kernels' names that don't, comma-separated).
coop_kernels: set[str] = set()


def _launch_tiled(*args, **kwargs):
    # Its dim, by keyword or positional (wp.launch_tiled(kernel, dim, ...)).
    dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
    _tiled.ndim = 1 if isinstance(dim, int) else len(dim) if dim is not None else 1
    _tiled.active = True
    try:
        return _warp_launch_tiled(*args, **kwargs)
    finally:
        _tiled.active = False


_warp_launch_tiled = wpc.launch_tiled


def _module(kernel, coop: bool = False) -> "_MetalModule | None":
    module = kernel.module
    extra = [n for n in os.environ.get("WARP_METAL_CPU_MODULES", "").split(",") if n]
    for part, why in [*CPU_MODULES.items(), *((n, "WARP_METAL_CPU_MODULES") for n in extra)]:
        if part in module.name:
            _fallback(f"module {module.name}", why)
            return None
    key = (id(module), module.get_module_hash(1).hex() if module.get_module_hash(1) else "", coop)
    if key not in _modules:
        try:
            _modules[key] = _MetalModule(module, coop)
        except Exception as e:  # Any failure: the module's launches run on the CPU (or not cooperatively).
            _modules[key] = None
            build = "cooperative build of module" if coop else "module"
            _fallback(f"{build} {module.name}", f"{type(e).__name__}: {str(e)[:500]}")
    return _modules[key]


def _fallback(what: str, why: str) -> None:
    if what not in _fallback_reasons:
        _fallback_reasons[what] = why
        if os.environ.get("WARP_METAL_VERBOSE"):
            print(f"[warp_on_metal] {what} runs on the CPU: {why}", file=sys.stderr)


def _in_arena(value) -> bool:
    """Whether a kernel argument's pointers are all in the arena (or null)."""
    base, size = _arena
    if isinstance(value, wpt.array_t):
        return all(p == 0 or base <= p < base + size for p in (value.data, value.grad))
    if isinstance(value, ctypes.Structure):
        if isinstance(value, wpt.indexedarray_t):
            return False
        return all(_in_arena(getattr(value, f[0])) for f in value._fields_)
    return True


def _pack(params) -> ctypes.Array:
    """The kernel's arguments as bytes, laid out as the C struct of its parameters."""
    key = tuple(type(p) for p in params)
    layout = _layouts.get(key)
    if layout is None:
        offsets, off = [], 0
        for p in params:
            a = ctypes.alignment(p)
            off = (off + a - 1) // a * a
            offsets.append(off)
            off += ctypes.sizeof(p)
        layout = _layouts[key] = (max(off, 16), offsets)
    size, offsets = layout
    buf = (ctypes.c_char * size)()
    base = ctypes.addressof(buf)
    for p, off in zip(params, offsets, strict=True):
        ctypes.memmove(base + off, ctypes.addressof(p), ctypes.sizeof(p))
    return buf


# Per kernel (by key), a function of the kernel and its launch's parameters (bounds, then arguments) to the parameters of
# the launch on Metal: e.g. a library's launch sized for a CPU (Warp's CPU device), resized for a GPU.
_resizers: dict[str, Callable[[Any, Sequence[Any]], Sequence[Any]]] = {}


# Kernels launched with a thread per index however many (see MAX_THREADS): their indices' work is heavy and even.
_all_threads: set[str] = set()


def launch_all_threads(kernel_key: str) -> None:
    """Launch a kernel with a thread per index, past MAX_THREADS: for a kernel whose every index works (a broad phase's
    sweep per shape), whose launch gains from more threads."""
    _all_threads.add(kernel_key)


def resize_launches(kernel_key: str, resize: Callable[[Any, Sequence[Any]], Sequence[Any]]) -> None:
    """Resize the Metal launches of a kernel (see `_resizers`): `resize` must keep what the kernel computes."""
    _resizers[kernel_key] = resize


# Per kernel (by key), a function of the kernel and its launch's parameters to the launches that replace it on Metal:
# (kernel, parameters) pairs, launched in their order, e.g. a kernel rewritten for a GPU in several passes.
_replacers: dict[str, Callable[[Any, Sequence[Any]], Sequence[tuple[Any, Sequence[Any]]]]] = {}


def replace_launches(
    kernel_key: str, replace: Callable[[Any, Sequence[Any]], Sequence[tuple[Any, Sequence[Any]]]]
) -> None:
    """Replace the Metal launches of a kernel (see `_replacers`): the launches must compute what the kernel does. They
    may include the kernel itself, which its resizer (`resize_launches`) then resizes."""
    _replacers[kernel_key] = replace


def _hooks(kernel):
    """A kernel's hooks on Warp's CPU device, for a launch that runs there (see `_invoke`)."""
    return kernel.module.load(wp.get_device("cpu")).get_kernel_hooks(kernel)


def _invoke(kernel, hooks, params: Sequence[Any], adjoint: bool, replaced: bool = False):
    # A replacement may launch the kernel it replaces (`replaced`), e.g. on its inputs reordered.
    replace = None if adjoint or replaced else _replacers.get(kernel.key)
    if replace is not None and _lib is not None:
        for k, p in replace(kernel, params):
            # A replacing kernel's launch has the shape its replacement gives it: not a wp.launch_tiled one's
            # (cooperative), which only the replaced kernel, launched again, keeps.
            tiled, _tiled.active = _tiled.active, _tiled.active and k is kernel
            try:
                _invoke(k, _hooks(k), p, False, replaced=True)
            finally:
                _tiled.active = tiled
        return None
    if adjoint:
        _fallback(f"backward of {kernel.key}", "no backward passes on Metal")
        flush()
        return _cpu_invoke(kernel, hooks, params, adjoint)
    module = _module(kernel)
    if module is None:
        stats["cpu_fallback"] += 1
        flush()
        return _cpu_invoke(kernel, hooks, params, adjoint)
    if not all(_in_arena(p) for p in params[1:]):
        _fallback(f"launch of {kernel.key}", "an array outside the arena (e.g. a numpy or torch array's memory)")
        stats["cpu_fallback"] += 1
        flush()
        return _cpu_invoke(kernel, hooks, params, adjoint)
    threads = params[0].size
    if threads == 0:
        return
    name = kernel.get_mangled_name() + "_cuda_kernel_forward"
    if name in module.float64_kernels:
        _fallback(f"kernel {kernel.key}", "takes float64 values or arrays, which Metal's float32 doubles can't hold")
        stats["cpu_fallback"] += 1
        flush()
        return _cpu_invoke(kernel, hooks, params, adjoint)
    if name in module.atomic_kernels:
        _fallback(f"kernel {kernel.key}", f"uses {module.atomic_kernels[name]}, which Metal can't do atomically")
        stats["cpu_fallback"] += 1
        flush()
        return _cpu_invoke(kernel, hooks, params, adjoint)
    if name in module.host_kernels and not any(part in kernel.key for part in _unused_host_objects):
        _fallback(f"kernel {kernel.key}", f"uses {module.host_kernels[name]}, whose memory is the host's")
        stats["cpu_fallback"] += 1
        flush()
        return _cpu_invoke(kernel, hooks, params, adjoint)
    no_coop = [n for n in os.environ.get("WARP_METAL_NO_COOP", "").split(",") if n]
    blocks = params[0].size  # the CPU device's launch: one thread per tile block
    if (
        name in module.tile_kernels
        and _tiled.active
        and blocks <= COOP_MAX_BLOCKS
        and not any(n in kernel.key for n in no_coop)
    ):
        coop = _module(kernel, coop=True)
        if coop is not None:
            # Blocks of COOP_BLOCK_DIM threads. A kernel whose wp.tid() has the block's dimension (launch_tiled's last)
            # gets its lane there; else the block's threads share their coordinates (Warp folds the extra dimension).
            module = coop
            shape = list(params[0].shape[: kernel.adj.kernel_dim])
            if kernel.adj.kernel_dim > _tiled.ndim:
                shape[_tiled.ndim] = COOP_BLOCK_DIM
                bounds = wpt.launch_bounds_t(tuple(shape))
            else:
                bounds = wpt.launch_bounds_t(tuple(shape))
                bounds.coord_mult = COOP_BLOCK_DIM
                bounds.size = bounds.size * COOP_BLOCK_DIM
            params = [bounds, *params[1:]]
            threads = bounds.size
            stats["coop"] += 1
            if kernel.key not in coop_kernels:
                coop_kernels.add(kernel.key)
                if os.environ.get("WARP_METAL_VERBOSE"):
                    print(f"[warp_on_metal] kernel {kernel.key} runs cooperatively", file=sys.stderr)
    pipeline, group = module.pipeline(name)
    if module.coop:
        group = COOP_BLOCK_DIM  # a threadgroup per tile block
    resize = _resizers.get(kernel.key)
    if resize is not None:
        params = resize(kernel, params)
        threads = params[0].size
    if not module.coop and kernel.key not in _all_threads:
        threads = min(threads, MAX_THREADS)  # each thread then runs more indices (port.kernels_over_indices)
    if _trace:
        bounds = params[0]
        print(
            f"[warp_on_metal] launch {kernel.key} ({threads} threads, shape {list(bounds.shape)}, coord_mult "
            f"{bounds.coord_mult}, cooperative {module.coop}, kernel_dim {kernel.adj.kernel_dim}, "
            f"tiled ndim {_tiled.ndim})",
            file=sys.stderr,
            flush=True,
        )
    buf = _pack(params)
    assert _lib is not None
    uses_scratch = name in module.scratch_kernels
    if _lib.wm_launch(pipeline, buf, ctypes.sizeof(buf), threads, group, int(uses_scratch)):
        raise RuntimeError(f"Metal launch of {kernel.key}: {_error()}")
    stats["metal"] += 1
    _batch_kernels.add(kernel.key)
    if not _batching or _trace or _profile is not None:
        flush()
        if _profile is not None:
            entry = _profile.setdefault(kernel.key, [0, 0.0, 0])
            entry[0] += 1
            entry[1] += _lib.wm_last_gpu_seconds()
            entry[2] = threads
        if uses_scratch and _lib.wm_scratch_used() > _lib.wm_scratch_capacity():
            raise RuntimeError(
                f"{kernel.key}: its tiles took {_lib.wm_scratch_used()} bytes of scratch, more than "
                f"WARP_METAL_SCRATCH_MB"
            )


# Whether a replay outside a batch left its dispatches encoded, for the host's calls to wait for (`_Flushing`).
_replayed = False


def flush() -> None:
    """Waits for the GPU work launched so far; raises if a kernel trapped (e.g. a loop past its limit)."""
    global _replayed
    _replayed = False
    if _recorder is not None and not _recorder.checking:
        _recorder.invalidate("the host waited for the GPU")
    if _lib is None or not _lib.wm_pending():
        return
    failed = _lib.wm_sync()
    kernels = ", ".join(sorted(_batch_kernels))
    _batch_kernels.clear()
    if failed:
        raise RuntimeError(f"Metal: {_error()} (kernels: {kernels})")
    peak = _lib.wm_scratch_peak()
    if peak > _lib.wm_scratch_capacity():
        raise RuntimeError(
            f"Metal: tiles took {peak} bytes of scratch, more than WARP_METAL_SCRATCH_MB (in one of: {kernels})"
        )
    traps = _lib.wm_traps()
    if traps & 1:
        raise RuntimeError(
            f"Metal: {_trapped_loop()} ran past {LOOP_LIMIT} iterations and was stopped (a kernel that never ends "
            f"would hang the GPU) in one of: {kernels}; set WARP_METAL_CPU_MODULES to run its module on the CPU"
        )


@contextmanager
def batch() -> Generator[None]:
    """Launches in this block are encoded into one command buffer, run when the block ends (or at a host access)."""
    global _batching
    _batching += 1
    try:
        yield
    finally:
        _batching -= 1
        if not _batching:
            flush()


# Per arena address, the allocations made there: a block reallocated at an address (a new model's array where a freed
# one was) is another array (see `array_key`).
_generations: dict[int, int] = {}


def host_ints(array: Any, count: int | None = None) -> np.ndarray:
    """An int32 array's first `count` elements (all by default), copied: a model's array, read on the host (the CPU
    device's memory is the arena, which the host shares)."""
    n = array.shape[0] if count is None else count
    return np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(array.data)).copy() if n else np.zeros(0, np.int32)


def kernel_args(kernel: Any, params: Sequence[Any]) -> dict[str, Any]:
    """A launch's arguments (its parameters but the bounds) by the kernel's parameter names, for a replacement."""
    return dict(zip([arg.label for arg in kernel.adj.args], params[1:], strict=True))


def array_key(array: Any) -> tuple[int, int, int]:
    """A key for host-side caches of what an array holds (a model's, read by a launch's replacement): its address,
    length and the allocations made at that address, so that an array allocated where a freed one was isn't taken
    for it."""
    return (array.data, array.shape[0], _generations.get(array.data, 0))


def _allocate(self, size_in_bytes):
    assert _lib is not None
    ptr = _lib.wm_alloc(size_in_bytes)
    if ptr:
        _generations[ptr] = _generations.get(ptr, 0) + 1
    if ptr and _recorder is not None:
        _recorder.blocks.add(ptr)
    if not ptr:
        raise RuntimeError(
            f"Failed to allocate {size_in_bytes} bytes on device 'cpu' (Metal arena full: "
            f"{_lib.wm_bytes_used() / 1e9:.1f} GB used; raise WARP_METAL_ARENA_GB)"
        )
    return ptr


def _deallocate(self, ptr, size_in_bytes):
    assert _lib is not None
    base, size = _arena
    if base <= ptr < base + size:
        if _recorder is not None or ptr in _kept_blocks:
            # A recording's (see `record`): freed once no recording replays it.
            if _recorder is not None:
                _recorder.blocks.add(ptr)
            _freed_blocks.add(ptr)
            return
        flush()  # the GPU may still use it
        _lib.wm_free(ptr)
    else:
        assert wpc.runtime is not None
        wpc.runtime.core.wp_free_host(ptr)


# Below this share of free memory (macOS' memory_pressure), install refuses: a Mac short of memory with its GPU busy
# froze twice while this backend was developed.
MIN_FREE_MEMORY_PERCENT = 30
_lock_file = None


def _free_memory_percent() -> int | None:
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r"free percentage: (\d+)%", out)
    return int(found.group(1)) if found else None


# Above this GPU utilization (IOKit's), install refuses: the GPU is busy with other work, or with a kernel whose process
# ended (a kernel that ran past the GPU timeout keeps running after its process exits, until a reboot).
MAX_GPU_UTILIZATION_PERCENT = 50


def _gpu_utilization_percent() -> int | None:
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(found.group(1)) if found else None


def _take_lock() -> bool:
    """One process of the machine runs kernels on Metal at a time (a file lock, released when the process ends)."""
    global _lock_file
    _CACHE.mkdir(parents=True, exist_ok=True)
    f = (_CACHE / "metal.lock").open("w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    _lock_file = f
    return True


def install() -> bool:
    """Runs the CPU device's kernels on the GPU from now on (call it before allocating arrays on the CPU device).

    Returns:
        Whether it did: not when another process runs on Metal (one at a time) or when the machine is short of memory
        (below MIN_FREE_MEMORY_PERCENT free), when the kernels stay on the CPU (with a warning).
    """
    global _lib, _arena
    if _lib is not None:
        return True
    busy = _gpu_utilization_percent()
    if busy is not None and busy > MAX_GPU_UTILIZATION_PERCENT:
        warnings.warn(
            f"warp_on_metal: the GPU is {busy}% busy (> {MAX_GPU_UTILIZATION_PERCENT}%): kernels stay on the CPU",
            stacklevel=2,
        )
        return False
    free = _free_memory_percent()
    if free is not None and free < MIN_FREE_MEMORY_PERCENT:
        warnings.warn(
            f"warp_on_metal: only {free}% of memory is free (< {MIN_FREE_MEMORY_PERCENT}%): kernels stay on the CPU",
            stacklevel=2,
        )
        return False
    if not _take_lock():
        warnings.warn("warp_on_metal: another process runs kernels on Metal: kernels stay on the CPU", stacklevel=2)
        return False
    _lib = _native()
    gb = float(os.environ.get("WARP_METAL_ARENA_GB", "2"))
    scratch = int(os.environ.get("WARP_METAL_SCRATCH_MB", "256")) << 20
    if _lib.wm_init(int(gb * (1 << 30)), scratch, 64 << 20):
        raise RuntimeError(f"Metal: {_error()}")
    _lib.wm_set_loop_limit(LOOP_LIMIT)
    _arena = (_lib.wm_arena_base(), _lib.wm_arena_size())
    wpc.CpuDefaultAllocator.allocate = _allocate
    wpc.CpuDefaultAllocator.deallocate = _deallocate
    # Warp's own, replaced (ty takes a module's function for a constant).
    wpc.invoke = _invoke  # ty: ignore[invalid-assignment]  # See above.
    # Host accesses that Warp makes wait for the batched GPU work: its native library's functions (copies, memsets,
    # sorts, scans run on the host), numpy and torch views, synchronizations.
    wp.init()
    assert wpc.runtime is not None
    wpc.runtime.core = _FlushingLibrary(wpc.runtime.core)
    cpu = wp.get_device("cpu")
    cpu.memset = _BatchedFill(cpu.memset, tile=False)
    cpu.memtile = _BatchedFill(cpu.memtile, tile=True)
    _wrap_flush(wp, "to_torch")
    _wrap_flush(wp, "from_torch")
    _wrap_flush(wp, "capture_if")
    wpc.capture_if = wp.capture_if
    # Warp's own, replaced: their types are Warp's functions' (the replacements take the same arguments).
    wp.capture_while = wpc.capture_while = _capture_while  # ty: ignore[invalid-assignment]  # See above.
    wp.launch_tiled = wpc.launch_tiled = _launch_tiled  # ty: ignore[invalid-assignment]  # See above.
    _wrap_flush(wp, "synchronize")
    _wrap_flush(wp, "synchronize_device")
    _wrap_flush(wpt.array, "numpy")
    _wrap_flush(wpt.array, "list")
    return True


_warp_capture_while = wpc.capture_while


# The loops of capture_while whose body does nothing once their condition is false, by the body's name: MuJoCo Warp's
# solver iteration, whose kernels skip the converged worlds (MuJoCo Warp runs it a fixed number of times without
# graph conditionals). Each check of a condition waits for the GPU: such a loop runs about as many iterations as it took
# the last time before it checks.
_RUN_AHEAD_BODIES = frozenset({"_solver_iteration"})
# Per such body, the iterations its last loop ran.
_last_iterations: dict[str, int] = {}


def _capture_while(condition, while_body, stream=None, **kwargs):
    """capture_while on the CPU device reads its condition from memory: after the batched GPU work."""
    assert wpc.runtime is not None
    if not condition.device.is_cpu or wpc.runtime.captures:
        return _warp_capture_while(condition, while_body, stream=stream, **kwargs)
    name = while_body.__name__ if isinstance(while_body, types.FunctionType) else ""
    if _recorder is not None and _lib is not None:
        if name not in _RUN_AHEAD_BODIES:
            _recorder.invalidate(f"capture_while of {name or while_body!r}, whose body might not be run once more")
        else:
            # The body recorded once (it does nothing if the condition is already false), then run unrecorded until
            # the condition is false; a replay checks the condition on the host.
            _lib.wm_record_loop_begin(condition.ptr)
            while_body(**kwargs)
            iterations = 1
            _lib.wm_record_pause(1)
            _recorder.checking = True
            try:
                while True:
                    flush()
                    if not ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)).contents.value:
                        break
                    while_body(**kwargs)
                    iterations += 1
            finally:
                _recorder.checking = False
                _lib.wm_record_pause(0)
            _lib.wm_record_loop_end(max(0, iterations - 1))
            _last_iterations[name] = iterations
            return
    if name in _RUN_AHEAD_BODIES:
        # One fewer than the last time: the count follows a loop that ends sooner.
        ahead = max(0, _last_iterations.get(name, 0) - 1)
        for _ in range(ahead):
            while_body(**kwargs)
        iterations = ahead
        while True:
            flush()
            if not ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)).contents.value:
                _last_iterations[name] = iterations
                return
            while_body(**kwargs)
            iterations += 1
    while True:
        flush()
        if not ctypes.cast(condition.ptr, ctypes.POINTER(ctypes.c_int32)).contents.value:
            return
        if callable(while_body):
            while_body(**kwargs)
        else:
            wp.capture_launch(while_body, stream=stream)


class _Flushing:
    """A function of Warp's native library, which waits for the batched GPU work before it runs (on the host)."""

    def __init__(self, target: Any):
        self._target = target
        # Read by Warp in places, as a ctypes function's.
        self.argtypes = target.argtypes
        self.restype = target.restype

    def __call__(self, *args: Any) -> Any:
        # In a batch, or after a replay outside one (Recording.replay encodes its dispatches, which wait for a flush).
        if _batching or _replayed:
            flush()
        return self._target(*args)


def _in_arena_range(ptr: int | None, n: int) -> bool:
    """Whether `n` bytes at `ptr` are in the arena (none are: an empty array's pointer is None)."""
    base, size = _arena
    return ptr is not None and base <= ptr and ptr + n <= base + size


class _BatchedCopy(_Flushing):
    """Warp's host copy (wp_memcpy_h2h), batched as a GPU copy when both sides are in the arena."""

    def __call__(self, *args: Any) -> Any:
        dst, src, n = args
        if _batching and _lib is not None and _in_arena_range(dst, n) and _in_arena_range(src, n):
            if _lib.wm_copy(dst, src, n):
                raise RuntimeError(f"Metal copy: {_error()}")
            return True
        return super().__call__(*args)


class _BatchedScan(_Flushing):
    """Warp's host prefix sum of 32-bit integers (wp_array_scan_int_host), batched as a GPU scan when both arrays are
    contiguous and in the arena."""

    def __call__(self, *args: Any) -> Any:
        src, dst, n, in_stride, out_stride, type_len, inclusive = args
        if (
            _batching
            and _lib is not None
            and (in_stride, out_stride, type_len) == (4, 4, 1)
            and _in_arena_range(src, 4 * n)
            and _in_arena_range(dst, 4 * n)
        ):
            if _lib.wm_scan_int(src, dst, n, int(inclusive)):
                raise RuntimeError(f"Metal scan: {_error()}")
            return None
        return super().__call__(*args)


# Warp's native functions run as GPU work in the batch, by name.
_BATCHED = {"wp_memcpy_h2h": _BatchedCopy, "wp_array_scan_int_host": _BatchedScan}


class _BatchedFill:
    """The CPU device's memset or memtile (its arrays' zero_ and fill_), batched as a GPU fill when the bytes are in the
    arena, else run on the host after the batched GPU work. Warp binds them when it makes the device, before `install`
    wraps its native library."""

    def __init__(self, host: Callable[..., Any], tile: bool):
        self._host = host
        self._tile = tile

    def __call__(self, *args: Any) -> Any:
        if self._tile:
            dst, src, size, count = args
            n = size * count
            address = src if isinstance(src, int) else ctypes.cast(src, ctypes.c_void_p).value
            value = ctypes.string_at(address, size) if address is not None and size <= 64 else None
        else:
            dst, byte, n = args
            value = bytes([byte & 0xFF])
        if n == 0:
            return True
        if _batching and _lib is not None and value is not None and _in_arena_range(dst, n):
            if _lib.wm_fill(dst, value, len(value), n):
                raise RuntimeError(f"Metal fill: {_error()}")
            return True
        flush()
        return self._host(*args)


@dataclasses.dataclass
class _Recorder:
    """A recording in progress (see `record`)."""

    blocks: set[int] = dataclasses.field(default_factory=set)
    """The arena's blocks allocated or freed while recording, which the recording keeps."""

    invalid: str | None = None
    """Why the recording can't be replayed, if it can't."""

    checking: bool = False
    """Whether the host waits for the GPU to check a recorded loop's condition."""

    def invalidate(self, why: str) -> None:
        if self.invalid is None:
            # The innermost frames outside the backend and Warp: who waited.
            frames = [
                f
                for f in traceback.extract_stack()[:-2]
                if f.filename != __file__ and f"{os.sep}warp{os.sep}" not in f.filename
            ][-3:]
            where = " < ".join(f"{Path(f.filename).name}:{f.lineno} ({f.name})" for f in reversed(frames))
            self.invalid = f"{why}, in {where}"


_recorder: _Recorder | None = None
# The arena's blocks that recordings replay (with the recordings that do), and those of them that Warp freed: freed
# once no recording replays them.
_kept_blocks: dict[int, int] = {}
_freed_blocks: set[int] = set()


class Recording:
    """Metal launches recorded by `record`, which `replay` encodes again from C, without Python, as a CUDA graph."""

    def __init__(self, handle: int, blocks: set[int]):
        self._handle: int | None = handle
        self._blocks = blocks
        for b in blocks:
            _kept_blocks[b] = _kept_blocks.get(b, 0) + 1

    @property
    def launches(self) -> int:
        """The launches it replays (outside its loops), and its loops."""
        assert _lib is not None and self._handle is not None
        return _lib.wm_record_size(self._handle)

    def replay(self) -> None:
        """Encodes the recorded launches into the open batch, waiting for the GPU at its loops' checks."""
        assert _lib is not None and self._handle is not None
        global _replayed
        if _lib.wm_replay(self._handle):
            raise RuntimeError(f"Metal replay: {_error()}")
        _replayed = not _batching

    def close(self) -> None:
        """Frees it, and the blocks it kept that Warp freed."""
        if self._handle is None or _lib is None:
            return
        flush()
        _lib.wm_record_free(self._handle)
        self._handle = None
        _release(self._blocks)

    def __del__(self):
        self.close()


def _release(blocks: set[int]) -> None:
    """Releases blocks a recording kept: frees those Warp freed that no other recording keeps."""
    assert _lib is not None
    for b in blocks:
        left = _kept_blocks.pop(b, 1) - 1
        if left > 0:
            _kept_blocks[b] = left
        elif b in _freed_blocks:
            _freed_blocks.discard(b)
            _lib.wm_free(b)


def record(step: Callable[[], None]) -> Recording | str:
    """Runs `step` (in a batch) while recording its Metal launches: a `Recording` to replay them, or why they can't be
    replayed.

    As a CUDA graph's, the launches are replayed with the same arguments: the arrays they use must stay the same (the
    blocks allocated or freed while recording are kept), and so must the sizes and values passed. What the host does
    besides launching (a kernel run on the CPU, a read of an array, a host copy) isn't replayed: a recording in which
    the host waits for the GPU can't be replayed, but at a loop's check (capture_while, of MuJoCo Warp's solver).
    """
    global _recorder, _batching
    if _lib is None:
        return "Metal isn't installed"
    if _recorder is not None:
        return "a recording is on"
    if _trace or _profile is not None:
        return "the launches are traced or profiled, one by one"
    flush()
    if _lib.wm_record_begin():
        return _error()
    recorder = _recorder = _Recorder()
    # In a batch, which runs once the recording has ended.
    _batching += 1
    try:
        step()
    finally:
        _recorder = None
        handle = _lib.wm_record_end()
        _batching -= 1
        if not _batching:
            flush()
    if handle and recorder.invalid is None:
        return Recording(handle, recorder.blocks)
    if handle:
        _lib.wm_record_free(handle)
    flush()
    for b in recorder.blocks & _freed_blocks:
        if b not in _kept_blocks:
            _freed_blocks.discard(b)
            _lib.wm_free(b)
    return recorder.invalid or _error()


# Warp's native functions that read or write no memory of the arena (values, CUDA's state): they don't wait for the
# batched GPU work.
_NO_MEMORY_PREFIXES = ("wp_builtin_", "wp_cuda_")


class _FlushingLibrary:
    """Warp's native library, whose functions wait for the batched GPU work before they run (on the host)."""

    def __init__(self, lib: Any):
        self._lib = lib
        self._wrapped: dict[str, _Flushing] = {}

    def __getattr__(self, name: str) -> Any:
        f = self._wrapped.get(name)
        if f is None:
            # A proxy of a library (ctypes): its attributes are unknown by design.
            target = getattr(self._lib, name)
            if not callable(target) or name.startswith(_NO_MEMORY_PREFIXES):
                return target
            f = self._wrapped[name] = _BATCHED.get(name, _Flushing)(target)
        return f


def _wrap_flush(owner, name: str) -> None:
    f = owner.__dict__[name] if isinstance(owner, type) else owner.__dict__.get(name)
    if f is None:
        return

    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        flush()
        return f(*args, **kwargs)

    setattr(owner, name, wrapped)


def installed() -> bool:
    """Whether the CPU device's kernels run on Metal (`install`)."""
    return _lib is not None


def fallbacks() -> dict[str, str]:
    """What ran on the CPU and why."""
    return dict(_fallback_reasons)


def profile(top: int = 20) -> str:
    """The kernels that took the most GPU time (WARP_METAL_PROFILE=1)."""
    if not _profile:
        return "no profile (set WARP_METAL_PROFILE=1)"
    rows = sorted(_profile.items(), key=lambda kv: -kv[1][1])[:top]
    total = sum(v[1] for v in _profile.values())
    return "\n".join(
        [f"GPU total {total * 1e3:.1f} ms"]
        + [
            f"{v[1] * 1e3:9.2f} ms {v[0]:6d}x {v[1] / v[0] * 1e6:9.1f} us/launch {v[2]:8d} threads  {k}"
            for k, v in rows
        ]
    )
