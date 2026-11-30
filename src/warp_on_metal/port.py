"""Ports Warp's native headers and its generated (CUDA-flavored) module source to Metal Shading Language.

The port is mechanical: Warp's headers are rewritten by rules (address spaces, Metal's missing types), and a module's
kernels get a Metal prologue that reads their arguments from one struct. The kernels keep Warp's CPU semantics
(`block_dim` 1, see `tile.h`), as the Metal device is Warp's CPU device whose kernels run on the GPU.
"""

import re
from collections.abc import Callable
from pathlib import Path

from warp_on_metal import loops

PRELUDE = (Path(__file__).parent / "metal_crt.h").read_text()
# Part of the ported sources' cache key: bump it with the rules.
VERSION = "40"

# Headers the generated code never needs on Metal, and that Metal can't compile: replaced by their stubs.
STUBBED = {
    "nanovdb/PNanoVDB.h": "",
    "fabric.h": "",
    "tile_fft.h": "",
    "cuda_crt.h": "",
    "crt.h": "",
    # Volumes (NanoVDB), textures and the deprecated mlp: not used by Newton's and MuJoCo Warp's kernels.
    "volume.h": "",
    "texture.h": "",
    "matnn.h": "",
}


class Stats(dict):
    def add(self, key: str, n: int = 1) -> None:
        self[key] = self.get(key, 0) + n


stats = Stats()


def sub(pattern: str, repl: str | Callable[[re.Match], str], text: str, key: str, flags: int = re.M) -> str:
    text, n = re.subn(pattern, repl, text, flags=flags)
    stats.add(key, n)
    return text


def drop_decls(text: str, word: str, key: str) -> str:
    """Removes each namespace-scope declaration (struct or function, with its template line) that mentions word."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if word in line and not line.startswith((" ", "\t", "//", "#", "typedef", "using", "}")):
            if out and out[-1].startswith("template"):
                out.pop()
            depth, opened = 0, False
            while i < len(lines):
                depth += lines[i].count("{") - lines[i].count("}")
                opened = opened or "{" in lines[i]
                i += 1
                if (opened and depth <= 0) or (not opened and lines[i - 1].rstrip().endswith(";")):
                    break
            stats.add(key)
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def scalar_atomics(text: str) -> str:
    """Gives the generic scalar atomic_add a Metal body: CUDA's branch is atomicAdd, the host's a plain +=."""
    generic = re.compile(
        r"template <typename T> inline CUDA_CALLABLE T atomic_add\(T\* buf, T value\)\n\{\n#if !defined\(__CUDA_ARCH__\)"
    )
    metal = """template <typename T> struct metal_atomic { };
template <> struct metal_atomic<float> { using type = metal::atomic_float; };
template <> struct metal_atomic<int> { using type = metal::atomic_int; };
template <> struct metal_atomic<uint> { using type = metal::atomic_uint; };
template <typename T> inline CUDA_CALLABLE T atomic_add(T* buf, T value)
{
#if WP_METAL
    return metal::atomic_fetch_add_explicit((device typename metal_atomic<T> :: type *)buf, value, metal::memory_order_relaxed);
#elif !defined(__CUDA_ARCH__)"""
    text, n = generic.subn(metal, text)
    stats.add("metal atomic_add bodies", n)
    return text


# A parameter's type: no comma, paren, brace or semicolon, but commas inside (up to two levels of) template brackets.
_ONE_TYPE = r"(?:[^();{},<>]|<(?:[^<>]|<[^<>]*>)*>)*?"


def address_spaces(text: str, by_value: bool = True) -> str:
    """Names the address space of every pointer and reference (Warp's style is `T& name` / `T* name`)."""
    text = sub(r"([\w>])([&*]) (?=[\w(])", r"\1 thread\2 ", text, "thread &/*")
    text = sub(r"([\w>])([&*])\)", r"\1 thread\2)", text, "thread &/* unnamed")
    text = sub(r"([\w>])([&*]),", r"\1 thread\2,", text, "thread &/* unnamed")
    text = sub(r"([\w>])([&*])>", r"\1 thread\2>", text, "thread &/* in casts")
    text = sub(r"([\w>])(&&?)\.\.\.", r"\1 thread\2...", text, "thread & packs")
    text = sub(r"([\w>])&&(?=[ ),])", r"\1 thread&&", text, "thread && forwarding")
    text = sub(r"(\w) \(&(\w+)\)\[", r"\1 thread (&\2)[", text, "thread & array refs")
    text = sub(r"\b(?!return\b|case\b)(\w+|>) &(?=\w)", r"\1 thread &", text, "thread &name")
    text = sub(r"([\w>])&&>", r"\1 thread&&>", text, "thread && in templates")
    text = sub(r"([\w>])&$", r"\1 thread&", text, "thread & at line end")
    text = sub(r"\)& (?=\w)", r") thread& ", text, "thread & after decltype")
    # const T& parameters by value: a thread reference can't bind to device memory (an array element), and Warp's
    # types are small and inlined. Mutable references (outputs, adjoints) stay thread references.
    # Not in functions returning a reference, which may return one to their parameter (tuple_get::value).
    lines = text.split("\n") if by_value else []
    for i, line in enumerate(lines):
        # Nor copy constructors, whose parameter is a reference.
        # Nor overload pairs on T& and const T& (by value, they'd be ambiguous for lvalues).
        # Nor the generic assignments, whose T may be a tile that owns its memory, which can't be copied
        # (MuJoCo Warp's blocked Cholesky assigns shared tiles, above 32 degrees of freedom).
        if (
            not re.search(r"thread& (\w+|operator\S*)\(", line)
            and not re.search(r"\b(\w+)\s*\(\s*const \1\b", line)
            and not re.search(r"\b(to_tile|assign|adj_assign)\(", line)
        ):
            # One parameter's type only: no comma outside template brackets, or `const int z, T& s11` would pass the
            # mutable s11 by value too (it broke wp.eig3: its Jacobi rotations lost their updates of s11).
            lines[i] = sub(rf"([(,]\s*)const ({_ONE_TYPE}) thread& ", r"\1const \2 ", line, "const T& params -> by value")
    text = "\n".join(lines) if by_value else text
    text = re.sub(r"\bthread thread\b", "thread", text)
    # Atomics always target array elements: their pointers are device pointers.
    text = sub(
        r"(atomic_\w+\s*\()([^)]*\bthread\*[^)]*)\)",
        lambda m: m.group(1) + m.group(2).replace("thread*", "device*") + ")",
        text,
        "device atomics",
    )
    return text


def device_elements(text: str, name: str) -> str:
    """Element pointers of arrays (and the references returned to them) are device pointers. A reference parameter
    is a value on the thread (e.g. `const T& adj_output`); a pointer parameter points at elements."""

    def element(m: re.Match) -> str:
        before = text[: m.start()].rstrip()
        before = before[: -len("const")].rstrip() if before.endswith("const") else before
        param = before.endswith(("(", ","))
        space = "thread" if (param and m.group(2) == "&") else "device"
        stats.add(f"{name} {m.group(2)} -> {space}")
        return f"{m.group(1)} {space}{m.group(2)}"

    text = re.sub(r"\b(T|char|void|U|const T|const char) thread([&*])", element, text)
    text = sub(r"\(T\*\)", "(device T*)", text, "device casts")
    text = sub(r"\(char\*\)", "(device char*)", text, "device casts")
    text = sub(r"\(const char\*\)", "(device const char*)", text, "device casts")
    text = sub(r"operator T\*\(\)", "operator device T*()", text, "device casts")
    return text


def rewrite_header(text: str, name: str) -> str:
    text = re.sub(r"^\s*#pragma once.*$", "", text, flags=re.M)
    # Metal's keywords as Warp's identifiers (before any address space is written).
    text = sub(r"\b(thread|device|constant|kernel)\b", r"wp_\1_", text, "metal keywords renamed")
    # print() of long long duplicates print() of long once long long is long.
    text = sub(
        r"^inline CUDA_CALLABLE void (adj_)?print\((unsigned )?long long.*$", "", text, "print(long long) dropped"
    )
    # No inheritance in Metal: recursion through a member type instead.
    text = sub(
        r"struct make_index_sequence_impl : make_index_sequence_impl<N - 1, N - 1, Is...> \{ \};",
        "struct make_index_sequence_impl { using type = typename make_index_sequence_impl<N - 1, N - 1, Is...>::type; };",
        text,
        "inheritance -> member type",
    )
    if name.startswith("tile"):
        # Warp's CUDA tile code, for cooperative builds only (WP_TILE_COOP: a block of 32 threads, one SIMD-group, see
        # metal_crt.h), not __CUDA_ARCH__, which would take CUDA's branches of the other headers too.
        # Which compiler Warp's tile code is for decides its thread index and its unroll pragmas: Metal's in a
        # cooperative build (the CUDA toolkit's float4 stays Warp's own struct, renamed wp_float4).
        cuda_compiler = "#if defined(__CUDACC_RTC__) || (defined(__clang__) && defined(__CUDA__))"
        for follows in ("\n#define WP_TILE_THREAD_IDX", "\n#define WP_PRAGMA_UNROLL"):
            text, n = re.subn(re.escape(cuda_compiler + follows), "#if defined(WP_TILE_COOP)" + follows, text)
            stats.add("tile thread index and pragmas", n)
        text = sub(r"\b__CUDA_ARCH__\b", "WP_TILE_COOP", text, "tile CUDA branches -> WP_TILE_COOP")
        text = sub(r"\batomicAdd\(", "wp::atomic_add(", text, "tile atomicAdd")
    if name.startswith("tile") or name == "tuple.h":
        text = inline_apply(text)
    if name == "tuple.h":
        # print() of tuples (a lambda over the elements): debugging only.
        text = drop_decls(text, "print(const tuple_t", "tuple print dropped")
    if name == "tile.h":
        text = metal_tile_storage(text)
        # Warp's own float4 (vector loads) is a Metal type.
        text = sub(r"\bfloat4\b", "wp_float4", text, "tile.h float4 renamed")
    if name == "svd.h":
        text = sub(r"^(\s+)Type \* (\w+)", r"\1Type thread* \2", text, "svd.h pointers")
    # Hand-written adjoints with gotos (Metal has none): only backward passes need them.
    text = drop_functions_with(text, "goto ", "functions with goto dropped")
    if name == "mesh.h":
        text = drop_functions_with(text, "adj_closest_point_to_triangle", "functions with goto dropped")
        text = drop_functions_with(text, "adj_mesh_query", "mesh adjoints dropped")
    if name == "intersect.h":
        # Double-precision triangle tests.
        text = drop_decls(text, "vec3d", "vec3d decls dropped")
    if name == "array.h":
        # fixedarray_t derives from array_t and holds its elements, on the thread: on Metal (no inheritance, and an
        # array's pointer is a device pointer, which kernels take views through, `.ptr`) it is an array whose
        # elements are in the scratch, as tiles' (see FIXED_ARRAYS).
        text = drop_decls(text, "fixedarray_t", "fixedarray_t decls dropped")
        text = fixed_arrays(text)
    # Namespace-scope constants and static members live in the constant address space.
    text = sub(r"^(static )?(constexpr|const) (?=[\w:<>]+ \w+ = )", r"constant \2 ", text, "constant globals")
    text = sub(
        r"^(\s+)static constexpr (?=[\w:<>]+ \w+(\[[^\]]*\])? = )",
        r"\1static constant constexpr ",
        text,
        "constant static members",
    )
    # Metal has no double: float64's overloads go (codegen must refuse float64 kernels); its typedef stays a wrapper
    # so that templates over it still parse. long is 64-bit.
    text = sub(r"^(using \w+ = .*)\bdouble\b", r"\1wp_double", text, "double aliases -> wp_double")
    text = sub(r"^\w+\(float64\)\s*$", "", text, "float64 decls dropped")
    text = drop_decls(text, "float64", "float64 decls dropped")
    text = drop_decls(text, "double", "float64 decls dropped")
    # Half atomics call half's members on device memory.
    text = drop_decls(text, "float16 atomic_", "float16 atomics dropped")
    if name == "builtin.h":
        text = scalar_atomics(text)
        # A launch's coordinates by 32-bit divisions: the grid's index is a uint, and the GPU's 64-bit integer division
        # is emulated (an empty 2-D launch of 262,144 threads took 151 us on an M5, a 1-D one 47).
        text = sub(
            r"(launch_coord_t launch_coord\(size_t )linear(, const launch_bounds_t<N>& bounds\)\n\{\n)",
            r"\1linear64\2    uint linear = uint(linear64);\n",
            text,
            "32-bit launch_coord",
        )
        text = sub(r"linear /= bounds\.coord_mult;", "linear /= uint(bounds.coord_mult);", text, "32-bit launch_coord")
        # wp.block_dim(): the build's block (32 threads cooperatively, else 1), which CUDA reads as blockDim.x.
        text = sub(
            r"(inline CUDA_CALLABLE int block_dim\(\)\n\{\n)#if defined\(__CUDA_ARCH__\)\n    return blockDim.x;\n#else\n"
            r"    return 1;\n#endif",
            r"\1    return WP_TILE_BLOCK_DIM;",
            text,
            "block_dim of the build",
        )
    text = sub(r"typedef double float64;", "typedef wp_double float64;", text, "double")
    text = sub(r"\bdouble\b", "float", text, "double in bodies -> float")
    text = sub(r"\b(unsigned )?long long\b", lambda m: "ulong" if m.group(1) else "long", text, "long long")
    # Tiles (owning shared tiles can't be copied) keep their const references: tile functions take thread-local tiles.
    text = address_spaces(text, by_value=not name.startswith("tile"))
    if name == "array.h":
        text = device_elements(text, name)
    if name == "tile.h":
        text = device_shared_tiles(text)
    if name == "tile_radix_sort.h":
        text = device_sort_buffers(text)
    if name.startswith("tile"):
        text = shared_declarations(text)
        # The helpers' parameters that take a block's shared buffers: device memory in a cooperative build, the
        # thread's in a build of one thread per block (WP_SHARED, metal_crt.h).
        text = sub(
            r"(\w+) thread([*&]) ?(partials|partials_idx|active_warps|smem|sums|output_buffer|warp_partials|scratch|"
            r"shared_mem|offset)\b(?=\s*[,)])",
            r"\1 WP_SHARED\2 \3",
            text,
            "tile shared parameters",
        )
    if name == "tile.h":
        # Vectorized copies between shared tiles and arrays: both in device memory.
        text = sub(r"\b(wp_float4|char|float) thread\*", r"\1 device*", text, "tile vector copies device")
    if name == "builtin.h":
        # String literals are in Metal's constant address space.
        text = sub(r"typedef const char thread\* str;", "typedef constant char* str;", text, "str in constant")
    if name in ("vec.h", "mat.h", "quat.h", "spatial.h"):
        text = device_subscripts(text)
    if name == "tile.h":
        # Views of shared tiles point into the scratch.
        text = sub(
            r"typename Tile::Type thread\* (data_ptr|grad_ptr)",
            r"device typename Tile::Type* \1",
            text,
            "tile views device",
        )
    return text


def _block_end(text: str, i: int) -> int:
    """The index just after the `}` closing the first `{` at or after `i`."""
    i = text.index("{", i)
    depth = 0
    while True:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1


def inline_apply(text: str) -> str:
    """`X.apply([&](int reg, auto c) { BODY });` (a register tile's loop over its elements) as the loop itself."""
    pat = re.compile(r"(\b[\w.]+\.)?apply\(\[&\]\(int (\w+), auto (\w+)\) \{")
    while True:
        m = pat.search(text)
        if not m:
            return text
        end = _block_end(text, m.end() - 1)
        tail = re.match(r"\s*\);", text[end:])
        assert tail, text[m.start() : end + 20]
        body = text[m.end() : end - 1]
        assert not re.search(r"\breturn\b", body), body
        obj, reg, c = m.group(1), m.group(2), m.group(3)
        layout = f"typename metal::remove_reference_t<decltype({obj[:-1]})>::Layout" if obj else "Layout"
        loop = (
            f"{{ using _wp_L = {layout}; for (int {reg} = 0; {reg} < _wp_L::NumRegs; ++{reg}) {{ "
            f"int _wp_lin = _wp_L::linear_from_register({reg}); if (!_wp_L::valid(_wp_lin)) break; "
            f"auto {c} = _wp_L::coord_from_linear(_wp_lin); {{{body}}} }} }}"
        )
        text = text[: m.start()] + loop + text[end + tail.end() :]
        stats.add("apply lambdas inlined")


METAL_TILE_STORAGE = """class tile_shared_storage_t {
public:
    // Metal: tiles' "shared" memory is device scratch, bumped atomically and reset before each launch (its address
    // is a function constant: Metal has no mutable globals). Frees are no-ops.
    inline CUDA_CALLABLE tile_shared_storage_t() { }
    static inline CUDA_CALLABLE void init() { }
    static inline CUDA_CALLABLE void check() { }
    static inline CUDA_CALLABLE device void* alloc(int num_bytes)
    {
        if (num_bytes <= 0)
            return nullptr;
#if WP_TILE_COOP
        return wp_block_alloc(uint(tile_align(num_bytes)));  // the block's, broadcast by its first lane
#else
        return wp_scratch_alloc(uint(tile_align(num_bytes)));
#endif
    }
};
"""


def device_sort_buffers(text: str) -> str:
    """The tile sort's buffers are all device memory (a tile's elements, block-shared scratch, the CPU path's temporaries
    moved to the scratch: its radix passes swap between them), but its registers."""
    text = sub(
        r"^(\s+)(T|V|K) (keys_tmp|values_tmp)\[(\w+)\];",
        r"\1device \2* \3 = (device \2*)wp_scratch_alloc(sizeof(\2) * (\4));",
        text,
        "tile sort temporaries in the scratch",
    )
    text = sub(r"\b(\w+) thread\* (?!\w*_register\b)", r"\1 device* ", text, "tile sort pointers device")
    text = sub(r"\b(\w+) thread& (a|b)\b", r"\1 device& \2", text, "tile sort swaps device")
    return text


def shared_declarations(text: str) -> str:
    """A block's `__shared__` variables: block-shared scratch in a cooperative build (WP_TILE_COOP), the thread's own in a
    build of one thread per block (as Warp's CPU build)."""

    def array(m: re.Match) -> str:
        indent, t, name, n = m.group(1), m.group(2), m.group(3), m.group(4)
        stats.add("tile __shared__ arrays")
        return (
            f"\n#if WP_TILE_COOP\n{indent}device {t}* {name} = (device {t}*)wp_block_alloc(sizeof({t}) * ({n}));"
            f"\n#else\n{indent}{t} {name}[{n}];\n#endif\n"
        )

    def scalar(m: re.Match) -> str:
        indent, t, name = m.group(1), m.group(2), m.group(3)
        stats.add("tile __shared__ scalars")
        return (
            f"\n#if WP_TILE_COOP\n{indent}device {t}& {name} = *(device {t}*)wp_block_alloc(sizeof({t}));"
            f"\n#else\n{indent}{t} {name};\n#endif\n"
        )

    def array2(m: re.Match) -> str:
        indent, t, name, n, k = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        stats.add("tile __shared__ arrays")
        return (
            f"\n#if WP_TILE_COOP\n{indent}device {t} (*{name})[{k}] = (device {t} (*)[{k}])wp_block_alloc("
            f"sizeof({t}) * ({n}) * ({k}));\n#else\n{indent}{t} {name}[{n}][{k}];\n#endif\n"
        )

    text = re.sub(r"^([ \t]*)__shared__ ([\w:<>, ]+?) (\w+)\[([^\]]+)\]\[([^\]]+)\];[^\n]*$", array2, text, flags=re.M)
    text = re.sub(r"^([ \t]*)__shared__ ([\w:<>, ]+?) (\w+)\[([^\]]+)\];[^\n]*$", array, text, flags=re.M)
    return re.sub(r"^([ \t]*)__shared__ ([\w:<>, ]+?) (\w+);[^\n]*$", scalar, text, flags=re.M)


def metal_tile_storage(text: str) -> str:
    if "class tile_shared_storage_t {" not in text:
        return text
    start = text.index("class tile_shared_storage_t {")
    end = _block_end(text, start) + 1  # the ;
    stats.add("tile storage -> device scratch")
    return text[:start] + METAL_TILE_STORAGE + text[end:]


def device_shared_tiles(text: str) -> str:
    """A shared tile's elements are in device scratch: its pointers, and the references to its elements."""
    if "struct tile_shared_t {" in text:
        start = text.index("struct tile_shared_t {")
        end = _block_end(text, start)
        body = device_elements(text[start:end], "tile_shared_t")
        text = text[:start] + body + text[end:]
    text = sub(
        r"T thread\* (data|grad) = \(T thread\*\)tile_shared_storage_t::alloc",
        r"device T* \1 = (device T*)tile_shared_storage_t::alloc",
        text,
        "tile_alloc device",
    )
    text = sub(r"T thread\* grad = nullptr;", "device T* grad = nullptr;", text, "tile_alloc device")
    text = sub(
        r"\((\w+) thread\*\)tile_shared_storage_t::alloc",
        r"(device \1*)tile_shared_storage_t::alloc",
        text,
        "tile_alloc device",
    )
    if "struct tile_stack_t {" in text:
        start = text.index("struct tile_stack_t {")
        end = _block_end(text, start)
        text = text[:start] + text[start:end].replace(" thread*", " device*") + text[end:]
    return text


def device_subscripts(text: str) -> str:
    """Adds device-qualified twins of a struct's operator[]: elements of vectors in arrays are indexed in place."""
    pat = re.compile(
        r"^(\s+)(inline CUDA_CALLABLE |CUDA_CALLABLE inline )(\w+(?:<[^>]*>)?)( thread&)? operator\[\]\((int|unsigned) (\w+)\)( const)?\n?\s*\{",
        re.M,
    )
    out, last = [], 0
    for m in pat.finditer(text):
        end = _block_end(text, m.end() - 1)
        indent, ret, ref, const = m.group(1), m.group(3), m.group(4), m.group(7) or ""
        head = (
            f"{indent}{m.group(2)}{ret}{' device&' if ref else ''} operator[]({m.group(5)} {m.group(6)}){const} device"
        )
        body = text[m.end() - 1 : end]
        out.append(text[last:end])
        out.append("\n" + head + "\n" + indent + body)
        last = end
        stats.add("device operator[] twins")
    out.append(text[last:])
    return "".join(out)


def structured_loops(text: str) -> str:
    """Warp's loops are labels and gotos (`start_X:;`, `goto end_X;` to exit or break, `goto start_X;` to loop or
    continue; breaks and continues target the innermost loop): as `for (;;)` loops (Metal has no goto)."""
    # Bounded as every loop of the source (loops.py).
    text = sub(
        r"^(\s*)start_(\w+):;",
        r"\1for (;;) { // \2",
        text,
        "loops structured",
    )
    text = sub(r"\bgoto end_\w+;", "break;", text, "loop breaks")
    text = sub(r"\bgoto start_\w+;", "continue;", text, "loop continues")
    text = sub(r"^(\s*)end_\w+:;", r"\1}", text, "loop ends")
    return text


# Warp's objects whose memory its CPU device's native library allocates (meshes, BVHs, hash grids, volumes): out of
# the arena, the GPU would follow their pointers into garbage (and loop on it).
_HOST_OBJECTS = re.compile(r"\bwp::(mesh_\w+|bvh_\w+|hash_grid_\w+|volume_\w+|tile_bvh\w*|tile_mesh\w*)\(")
_FUNCTION = re.compile(r"^static CUDA_CALLABLE [^\n(]*?\b(\w+)\(\n", re.M)
_KERNEL = re.compile(r'^extern "C" [^\n]*__global__ void (\w+)\(', re.M)


# Warp's tile operations in generated code.
TILE_OPS = re.compile(r"\bwp::(tile_\w+)")
# What takes the scratch (wp_scratch_alloc): a tile operation (every kernel declares a wp::tile_shared_storage_t, which
# takes none), a fixed-size local array.
SCRATCH_OPS = re.compile(r"((?<=\bwp::)tile_(?!shared_storage_t\b)\w+|\bfixedarray_t)\b")


def host_object_kernels(cuda: str) -> dict[str, str]:
    """The kernels of a module's generated (CUDA) source that use one of Warp's host objects, directly or through the
    module's functions, by name, with the first one used."""
    return kernels_using(cuda, _HOST_OBJECTS)


# Metal's atomics are 32-bit (int, uint, float; see metal_crt.h): an atomic on another type compiles to Warp's host
# code, a plain read-modify-write, which races on a GPU. Newton's contact hash table's uint64 compare-and-swap, racing,
# probed its whole table in many threads, and a launch ran past the GPU's timeout (Metal has no 64-bit compare-and-swap).
_ATOMIC_CALL = re.compile(r"\bwp::(atomic_\w+)\(\s*(var_\w+|adj_\w+)")
_NO_METAL_ATOMICS = re.compile(r"\b(?:wp::)?(u?int8|u?int16|u?int64|float16|float64|bfloat16|half|bool)\b")


def unsupported_atomic(body: str) -> str | None:
    """The first atomic of a generated function on an array (or a pointer) of a type Metal has no atomics for, as
    `wp::atomic_cas on wp::array_t<wp::uint64>`, or None."""
    for m in _ATOMIC_CALL.finditer(body):
        decl = re.search(rf"^\s*(?:const )?([\w:<>, ]+?)\s*(\*?)\s*{m.group(2)}\s*[,;)=]", body, re.M)
        if decl is None:
            continue
        declared = decl.group(1) + decl.group(2)
        if ("array_t" in declared or "*" in declared) and _NO_METAL_ATOMICS.search(declared):
            return f"wp::{m.group(1)} on {declared.strip()}"
    return None


def float64_kernels(cuda: str) -> set[str]:
    """The kernels of a module's generated source that take float64 values or arrays (a parameter of float64, a vector
    or array of it, or a struct with a field of one), by name: the port's doubles are floats (wp_double, metal_crt.h),
    whose 4 bytes match neither a packed double argument nor a float64 array's elements."""
    structs = {m.group(1) for m in re.finditer(r"^struct (\w+)\n\{\n(.*?)\n\};", cuda, re.S | re.M) if "float64" in m.group(2)}
    found = set()
    for m in _KERNEL.finditer(cuda):
        params = cuda[m.end() : cuda.index(")", m.end())]
        if "float64" in params or any(re.search(rf"\b{s}\b", params) for s in structs):
            found.add(m.group(1))
    return found


def unsupported_atomic_kernels(cuda: str) -> dict[str, str]:
    """The kernels of a module's generated source with an atomic Metal can't do (see `unsupported_atomic`), directly or
    through the module's functions, by name, with that atomic."""
    return kernels_using(cuda, unsupported_atomic)


def kernels_using(cuda: str, pattern: "re.Pattern | Callable[[str], str | None]") -> dict[str, str]:
    """The kernels of a module's generated (CUDA) source that use what `pattern` finds (a regular expression, whose
    first group names it, or a function of a function's body), directly or through the module's functions, by name,
    with the first find."""
    starts = sorted(
        [(m.start(), m.group(1), False) for m in _FUNCTION.finditer(cuda)]
        + [(m.start(), m.group(1), True) for m in _KERNEL.finditer(cuda)]
    )
    bodies: dict[str, str] = {}
    kernels: list[str] = []
    for i, (start, name, is_kernel) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(cuda)
        bodies[name] = bodies.get(name, "") + cuda[start:end]
        if is_kernel:
            kernels.append(name)
    uses: dict[str, str | None] = {}

    def use(name: str, seen: frozenset = frozenset()) -> str | None:
        if name in uses:
            return uses[name]
        if isinstance(pattern, re.Pattern):
            found = pattern.search(bodies[name])
            result = f"wp::{found.group(1)}" if found else None
        else:
            result = pattern(bodies[name])
        if result is None:
            for callee in re.findall(r"\b(\w+)\(", bodies[name]):
                if callee in bodies and callee != name and callee not in seen:
                    result = use(callee, seen | {name})
                    if result:
                        break
        uses[name] = result
        return result

    return {k: why for k in kernels if (why := use(k))}


def pointer_spaces(text: str) -> str:
    """A generated pointer's address space follows from what it's assigned: an array element (wp::address and the
    like) is device memory, a local's member (`var_20 = &((var_0).rot);`) thread memory, and a member through
    another pointer (`&(var_1->shape)`) that pointer's memory."""
    out = []
    for chunk in re.split(
        r"(?=^(?:static CUDA_CALLABLE|struct \w+_args|kernel void|inline \w+ wp_translate))", text, flags=re.M
    ):
        pointers = set(re.findall(r"^\s*device [\w:<>, ]+\* (\w+);", chunk, re.M))
        roots: dict[str, str | None] = {}
        for m in re.finditer(r"\b(\w+) = (?:\([^()]*\))?(?:&\((.*)\)|wp::indexref\((\w+),.*\));", chunk):
            if m.group(1) in pointers:
                expression = m.group(2) or m.group(3)
                if re.search(r"\bwp::(address|index)\(", expression):
                    continue  # a member of an array's element: device memory
                root = re.search(r"\b(var_\w+|adj_\w+)\b", expression)
                roots[m.group(1)] = root.group(1) if root else None
        space: dict[str, str] = {}
        for v in list(roots):
            if _resolve_space(v, roots, pointers, space) == "thread":
                chunk, n = re.subn(rf"device ([\w:<>, ]+)\* {v};", rf"\1 thread* {v};", chunk)
                stats.add("thread pointers", n)
        out.append(chunk)
    return "".join(out)


def _resolve_space(
    v: str, roots: dict[str, str | None], pointers: set[str], space: dict[str, str], depth: int = 0
) -> str:
    """The address space of pointer `v` (see `pointer_spaces`), memoized in `space`."""
    if v in space:
        return space[v]
    if v not in roots:
        result = "device"  # wp::address, wp::view, ...
    elif roots[v] is None or roots[v] not in pointers:
        result = "thread"  # a member of a value
    else:
        root = roots[v]
        assert root is not None
        result = _resolve_space(root, roots, pointers, space, depth + 1) if depth < 50 else "device"
    space[v] = result
    return result


THREAD_POINTERS = """
namespace wp {
// Loads and stores through pointers to locals' members (see pointer_spaces).
template <typename T> inline T load(T thread* address) { return *address; }
template <typename T> inline void store(T thread* address, T value) { *address = value; }
}
"""


FIXED_ARRAY_CONSTRUCTORS = """
    // Metal: a fixed array (fixedarray_t) of this shape, its elements zeroed in the scratch.
    CUDA_CALLABLE explicit array_t(int dim0) : array_t((T*)wp_scratch_alloc(sizeof(T) * dim0), dim0) { zero_all(); }
    CUDA_CALLABLE array_t(int dim0, int dim1) : array_t((T*)wp_scratch_alloc(sizeof(T) * dim0 * dim1), dim0, dim1) { zero_all(); }
    CUDA_CALLABLE array_t(int dim0, int dim1, int dim2)
        : array_t((T*)wp_scratch_alloc(sizeof(T) * dim0 * dim1 * dim2), dim0, dim1, dim2) { zero_all(); }
    CUDA_CALLABLE void zero_all()
    {
        int n = shape.dims[0] * (ndim > 1 ? shape.dims[1] : 1) * (ndim > 2 ? shape.dims[2] : 1);
        for (int i = 0; i < n; ++i)
            data[i] = T();
    }
"""


def fixed_arrays(text: str) -> str:
    if "template <typename T> struct array_t {" not in text:
        return text
    start = text.index("template <typename T> struct array_t {")
    body = text.index("{", start) + 1
    end = _block_end(text, start) + 1  # the ;
    stats.add("fixed arrays in the scratch")
    alias = "\ntemplate <int Size, typename T> using fixedarray_t = array_t<T>;\n"
    return text[:body] + FIXED_ARRAY_CONSTRUCTORS + text[body:end] + alias + text[end:]


def drop_functions_with(text: str, word: str, key: str) -> str:
    """Removes each top-level function (or struct) whose text holds `word`, e.g. generated adjoints' gotos."""
    out, chunk, depth = [], [], 0
    for line in text.split("\n"):
        if re.match(r"\s*namespace\b.*\{\s*$", line) or re.match(r"}\s*//\s*namespace", line):
            out.extend(chunk)
            chunk, depth = [], 0
            out.append(line)
            continue
        chunk.append(line)
        depth += line.count("{") - line.count("}")
        if depth < 0:  # a namespace's plain closing brace
            out.extend(chunk)
            chunk, depth = [], 0
        elif depth == 0 and line.strip().endswith(("}", "};", ";")):
            if any(word in c for c in chunk):
                stats.add(key)
            else:
                out.extend(chunk)
            chunk = []
    out.extend(chunk)
    return "\n".join(out)


# Headers stubbed in cooperative builds too: the tile queries of BVHs and meshes, Warp's host objects (their kernels
# run on the CPU, see host_object_kernels), whose CUDA code Metal can't compile.
COOP_STUBBED = {"tile_bvh.h": "", "tile_mesh.h": ""}


def port_headers(native: Path, root: str = "builtin.h", coop: bool = False) -> str:
    """Warp's headers from `root`, each inlined once where it is first included (as `#pragma once`), rewritten."""
    stubbed = STUBBED | COOP_STUBBED if coop else STUBBED
    seen: set[str] = set()
    out: list[str] = []

    def include(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        if name in stubbed:
            out.append(f'#pragma wp_section "{name}: stubbed"\n{stubbed[name]}')
            return
        path = native / name
        lines = path.read_text().split("\n")
        chunk: list[str] = []
        for line in lines:
            m = re.match(r'\s*#include\s+"([^"]+)"', line)
            if m:
                target = m.group(1)
                if not (native / target).exists() and target not in stubbed:
                    target = str((path.parent / target).relative_to(native))
                out.append(f'#pragma wp_section "{name}"\n' + rewrite_header("\n".join(chunk), name))
                chunk = []
                include(target)
            elif re.match(r"\s*#include\s+<", line):
                continue
            else:
                chunk.append(line)
        out.append(f'#pragma wp_section "{name}"\n' + rewrite_header("\n".join(chunk), name))

    include(root)
    return "\n".join(out)


# ---- Generated modules ----

_PROLOGUE = re.compile(
    r'extern "C"\s+(?:__launch_bounds__\([^)]*\)\s*)?(?:WP_CLUSTER_DIMS\([^)]*\)\s*)?__global__ void (\w+)\(\s*(.*?)\)\s*\{'
    r"\s*wp::tile_shared_storage_t tile_mem;\s*"
    r"(?:const size_t _idx = [^;]*;\s*if \(_idx >= dim.size\) return;"
    r"|for \(size_t _idx = [^;]*;\s*_idx < dim.size;\s*_idx \+= [^;{]*?\)\)\s*\{)",
    re.S,
)


def _split_params(params: str) -> list[str]:
    """Splits a parameter list at its top-level commas (template arguments have commas too)."""
    out, depth, cur = [], 0, ""
    for ch in params:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


TRANSLATE = """
// Kernel arguments hold host pointers into the arena: the GPU's are wp_arena_delta further.
template <typename T> inline T wp_translate(T x) { return x; }
template <typename T> inline wp::array_t<T> wp_translate(wp::array_t<T> a)
{
    if (a.data)
        a.data = (device T*)((device char*)a.data + wp_arena_delta);
    if (a.grad)
        a.grad = (device T*)((device char*)a.grad + wp_arena_delta);
    return a;
}
"""


def translate_structs(source: str) -> str:
    """wp_translate overloads for the module's structs: their arrays' host pointers to GPU addresses."""
    out = []
    for m in re.finditer(r"^struct (\w+)\n\{\n(.*?)\n\n", source, re.S | re.M):
        name, members = m.group(1), m.group(2)
        fields = re.findall(r"^\s+[\w:<>, ]+? (\w+);$", members, re.M)
        if not fields:
            continue
        body = "".join(f"    x.{f} = wp_translate(x.{f});\n" for f in fields)
        out.append(f"inline {name} wp_translate({name} x)\n{{\n{body}    return x;\n}}\n")
    return "\n".join(out)


def kernel_returns(source: str) -> str:
    """A kernel's `continue;` as `return;`: a grid-stride kernel's returns are `continue;` to its grid-stride loop, the
    only C loop of Warp's code in a kernel (its own loops are gotos), and one thread runs one index here (once those
    are loops, structured_loops, a continue would loop them). Only in the kernels: a function's (a native snippet's
    C loop) is that loop's."""
    out, pos = [], 0
    for m in re.finditer(r"^kernel void \w+\(", source, re.M):
        if m.start() < pos:
            continue
        end = _block_end(source, m.end())
        out.append(source[pos : m.start()])
        body, n = re.subn(r"\bcontinue;", "return;", source[m.start() : end])
        stats.add("kernel returns", n)
        out.append(body)
        pos = end
    out.append(source[pos:])
    return "".join(out)


def port_module(source: str, coop: bool = False) -> tuple[str, list[str]]:
    """A module's generated CUDA source as Metal kernels (without the headers), and the kernels' names."""
    source = re.sub(r"^#line .*$", "", source, flags=re.M)
    source = re.sub(r"\b(thread|device|constant|kernel)\b", r"wp_\1_", source)
    source = re.sub(r'^\s*#include\s+["<].*$', "", source, flags=re.M)
    # The module header's defines are the prelude's (block_dim 1: CPU semantics).
    source = re.sub(r"^#define WP_TILE_BLOCK_DIM .*$", "", source, flags=re.M)
    source = re.sub(r"^#define WP_NO_BFLOAT16\s*$", "", source, flags=re.M)
    names: list[str] = []

    def kernel(m: re.Match) -> str:
        name, params = m.group(1), m.group(2)
        names.append(name)
        fields = _split_params(params)
        args = [f.split()[-1] for f in fields]
        struct = f"struct {name}_args {{\n" + "".join(f"    {f};\n" for f in fields) + "};\n"
        unpack = "".join(f"    auto {a} = wp_translate(_args.{a});\n" for a in args)
        grid_stride = m.group(0).rstrip().endswith("{") and "for (size_t _idx" in m.group(0)
        head = (
            f"{struct}kernel void {name}(device const {name}_args& _args [[buffer(0)]], uint _tid [[thread_position_in_grid]])\n"
            f"{{\n{unpack}    wp::tile_shared_storage_t tile_mem;\n"
        )
        if grid_stride:
            return head + "    for (size_t _idx = _tid; _idx < dim.size; _idx += dim.size)\n    {"
        return head + "    const size_t _idx = _tid;\n    if (_idx >= dim.size) return;"

    # The structs' translations go right before the first kernel (after the structs and functions).
    first = _PROLOGUE.search(source)
    if first:
        source = source[: first.start()] + translate_structs(source) + "\n" + source[first.start() :]
    source, n = _PROLOGUE.subn(kernel, source)
    stats.add("kernels", n)
    # Generated adjoints' reference parameters: `wp::float32 & adj_x`.
    source = sub(r"^(\s+[\w:<>, ]+?) & (\w+)(?=,|\)|$)", r"\1 thread& \2", source, "kernel & params")
    source = sub(r"(\w) & (adj_\w+|var_\w+|ret\w*)(?=[,)])", r"\1 thread& \2", source, "kernel & params")
    # A grid-stride kernel's returns are `continue;` to its grid-stride loop, the only C loop of Warp's code (its
    # own loops are gotos): once those are loops (structured_loops), a continue would loop them. One thread runs
    # one index here: return.
    source = kernel_returns(source)
    source = structured_loops(source)
    source = TRANSLATE + address_spaces(source)
    # Pointers the generated code takes to array elements (wp::address, wp.array indexing) are device pointers.
    source = sub(
        r"^(\s*)([\w:<>, ]+) thread\* (var_\w+|adj_\w+);", r"\1device \2* \3;", source, "kernel device pointers"
    )
    source = THREAD_POINTERS + pointer_spaces(source)
    source = re.sub(r"\bthread thread\b", "thread", source)
    source = re.sub(r"_args thread& _args \[\[buffer\(0\)\]\]", "_args& _args [[buffer(0)]]", source)
    source = initialized_locals(source)
    source = struct_params_by_reference(source)
    if not coop:  # a cooperative kernel's thread is a lane of its tile block
        source = kernels_over_indices(source)
    return source, names


def initialized_locals(text: str) -> str:
    """The generated code's variables, value-initialized: Warp declares them all first and sets some in a branch only
    (`if (c) { v = wp::atomic_add(...); }`), then reads them on both paths (`wp::where(c, v, w)`). Reading one unset is
    undefined, which Metal's compiler takes as the branch always being taken (the atomic ran unconditionally)."""
    return sub(
        r"^(\s+(?=\S)(?!return\b|case\b|goto\b|delete\b|throw\b)(?:const |device |thread )?[\w:<>, ]+?(?: thread| device)?\*?) "
        r"(var_\w+|adj_\w+);$",
        r"\1 \2{};",
        text,
        "locals initialized",
    )


def struct_params_by_reference(text: str) -> str:
    """A function's struct parameters (Warp passes them by value) taken by const reference and copied into a local of
    the same name, at the function's top: the same semantics (a function may change its copy, as MuJoCo Warp's gjk its
    geoms' `index`). Metal's compiler, given a large struct by value (MuJoCo Warp's Geom, a dozen arrays), lost fields
    of the callee's copy now and then: an array's stride read 0 (every element the first), on which MuJoCo Warp's mesh
    hill climb never ended. Copied from memory, it doesn't."""
    structs = {name for name in re.findall(r"^struct (\w+)\n\{", text, re.M) if not name.endswith("_args")}
    if not structs:
        return text

    def function(m: re.Match) -> str:
        head, params = m.group(1), m.group(2)
        fields, copies = _split_params(params), []
        for k, field in enumerate(fields):
            parts = field.split()
            if len(parts) == 2 and parts[0] in structs and parts[1].startswith("var_"):
                fields[k] = f"thread const {parts[0]}& _in_{parts[1]}"
                copies.append(f"    {parts[0]} {parts[1]} = _in_{parts[1]};\n")
        if not copies:
            return m.group(0)
        stats.add("struct parameters by reference", len(copies))
        return f"{head}(\n    " + ",\n    ".join(fields) + ")\n{\n" + "".join(copies)

    return re.sub(r"^(static [^\n;{}()]*?\w+)\(([^;{}()]*(?:\([^;{}()]*\)[^;{}()]*)*)\)\s*\n\{\n", function, text, flags=re.M)


def kernels_over_indices(text: str) -> str:
    """Each kernel's body as a function of one index (`NAME_wp_body`, its returns ending that index), which the kernel
    calls for its thread's indices: `_tid`, then a grid's threads further. A launch may then have fewer threads than
    indices (`backend.MAX_THREADS`): MuJoCo Warp's constraint kernels launch a thread per world and constraint row
    (with 1024 G1s, 524,288), most past their world's rows, and a thread that only returns costs about 0.1 ns."""
    head = re.compile(
        r"^kernel void (\w+)\(device const (\w+)& _args \[\[buffer\(0\)\]\], uint _tid \[\[thread_position_in_grid\]\]\)\n\{\n",
        re.M,
    )
    out, pos = [], 0
    for m in head.finditer(text):
        if m.start() < pos:
            continue
        name, args = m.group(1), m.group(2)
        start = m.end() - 2  # the body's brace
        end = _block_end(text, start)
        body = text[start:end]
        body, n = re.subn(
            r"for \(size_t _idx = _tid; _idx < dim\.size; _idx \+= dim\.size\)\n(\s*)\{", r"if (_idx < dim.size)\n\1{", body, count=1
        )
        if n == 0:
            body, n = re.subn(r"const size_t _idx = _tid;\s*if \(_idx >= dim\.size\) return;", "if (_idx >= dim.size) return;", body, count=1)
        if n == 0:
            continue
        # The arguments, translated once by the kernel (the body would read them again for each index: the compiler
        # can't keep loads of the argument buffer across the body's stores to device memory).
        unpack = re.compile(r"^    auto (\w+) = wp_translate\(_args\.\1\);\n", re.M)
        names = unpack.findall(body)
        body = unpack.sub("", body)
        types = ", ".join(f"typename T{k}" for k in range(len(names)))
        params = "".join(f"T{k} {a}, " for k, a in enumerate(names))
        stats.add("kernels over indices")
        out.append(text[pos : m.start()])
        out.append(f"template <{types}>\nstatic inline void {name}_wp_body({params}size_t _idx)\n{body}\n")
        out.append(
            f"kernel void {name}(device const {args}& _args [[buffer(0)]], uint _tid [[thread_position_in_grid]], "
            f"uint _threads [[threads_per_grid]])\n{{\n"
            + "".join(f"    auto {a} = wp_translate(_args.{a});\n" for a in names)
            + f"    for (size_t _idx = _tid; _idx < dim.size; _idx += _threads)\n"
            f"        {name}_wp_body({''.join(a + ', ' for a in names)}_idx);\n}}"
        )
        pos = end
    out.append(text[pos:])
    return "".join(out)


def preprocess(text: str) -> str:
    """Expands the macros as Metal's compiler would (no predefined macros but Metal's), keeping metal_stdlib out."""
    import subprocess

    metal_includes = "".join(line + "\n" for line in text.split("\n") if line.startswith("#include <metal"))
    body = "\n".join(line for line in text.split("\n") if not line.startswith("#include <metal"))
    out = subprocess.run(
        [
            "xcrun",
            "clang",
            "-E",
            "-P",
            "-undef",
            "-x",
            "c++",
            "-std=c++17",
            "-D__METAL_VERSION__=310",
            "-D__METAL__=1",
            "-D__cplusplus=201703L",
            "-",
        ],
        input=body,
        capture_output=True,
        text=True,
    )
    if out.returncode:
        raise RuntimeError(out.stderr[-4000:])
    return metal_includes + out.stdout


def metal_source(
    native: Path, module_source: str, coop: bool = False, tag: int = 0
) -> tuple[str, list[str], list[loops.Loop]]:
    """The Metal source of a generated module: the prelude, Warp's headers and the module, preprocessed, without
    lambdas, every loop bounded (its ids `tag << loops.ID_BITS` on, see loops.py); its kernels' names and its loops."""
    from warp_on_metal import lambdas

    module, names = port_module(module_source, coop=coop)
    # A cooperative build (for wp.launch_tiled) runs a tile block on one SIMD-group: 32 threads.
    block = "#define WP_TILE_COOP 1\n#define WP_TILE_BLOCK_DIM 32\n" if coop else "#define WP_TILE_BLOCK_DIM 1\n"
    text = block + PRELUDE + "\n" + port_headers(native, coop=coop) + '\n#pragma wp_section "module"\n' + module
    text, lstats = lambdas.transform(preprocess(text))
    for k, v in lstats.items():
        stats.add(f"lambdas {k}", v)
    text, bounded, unguarded = loops.guard(text, tag)
    stats.add("loops bounded", len(bounded))
    stats.add("loops unguarded", len(unguarded))
    return text, names, bounded
