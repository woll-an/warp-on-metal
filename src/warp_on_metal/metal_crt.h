// Metal stand-in for Warp's crt.h: the C runtime subset Warp's headers expect, on metal_stdlib.
#include <metal_atomic>
#include <metal_stdlib>

#define WP_NO_CRT
// Warp's release mode (no bounds checks), as its CPU and CUDA builds by default.
#define NDEBUG 1
#define WP_NO_BFLOAT16
#define WP_METAL 1
#define CUDA_CALLABLE
#define CUDA_CALLABLE_DEVICE
#define WP_API

// Warp's own half struct: "half" is a Metal keyword (the native type).
#define half wp_half_t
// Metal's compiler is clang: keep Warp off its __clang__ (host) branches, e.g. _Float16.
#undef __clang__

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define DBL_MAX FLT_MAX
#define DBL_EPSILON FLT_EPSILON
#define DBL_MIN FLT_MIN
#define INT_MAX 2147483647
#define INT_MIN (-INT_MAX - 1)
#define UINT_MAX 4294967295U
#define LLONG_MAX 9223372036854775807L
#define LLONG_MIN (-LLONG_MAX - 1L)
#define HUGE_VALF INFINITY
#define HUGE_VAL INFINITY

// No printf or assert in Metal kernels (os_log exists on Metal 3.2+; out of scope for the spike).
#define printf(...) ((void)0)
#define assert(x) ((void)0)

// Metal has no double: float64 compiles as a distinct type held in a float (a kernel's float64 locals compute in
// float32), and a kernel that takes float64 values or arrays runs on the CPU (backend._takes_float64). It exists so
// that Warp's float64 overloads stay separate overloads.
struct wp_double {
  float v;
  wp_double() thread : v(0) {}
  wp_double(float x) thread : v(x) {}
  wp_double(int x) thread : v(x) {}
  wp_double(uint x) thread : v(x) {}
  wp_double(long x) thread : v(x) {}
  wp_double(ulong x) thread : v(x) {}
  wp_double(bool x) thread : v(x) {}
  operator float() const thread { return v; }
  thread wp_double& operator+=(wp_double o) thread {
    v += o.v;
    return *this;
  }
  thread wp_double& operator-=(wp_double o) thread {
    v -= o.v;
    return *this;
  }
  thread wp_double& operator*=(wp_double o) thread {
    v *= o.v;
    return *this;
  }
  thread wp_double& operator/=(wp_double o) thread {
    v /= o.v;
    return *this;
  }
};
inline wp_double operator-(wp_double a) { return -a.v; }
#define WP_DOUBLE_OP(op)                                                        \
  inline wp_double operator op(wp_double a, wp_double b) { return a.v op b.v; } \
  template <typename T>                                                         \
  inline wp_double operator op(T a, wp_double b) {                              \
    return float(a) op b.v;                                                     \
  }                                                                             \
  template <typename T>                                                         \
  inline wp_double operator op(wp_double a, T b) {                              \
    return a.v op float(b);                                                     \
  }
#define WP_DOUBLE_CMP(op)                                                  \
  inline bool operator op(wp_double a, wp_double b) { return a.v op b.v; } \
  template <typename T>                                                    \
  inline bool operator op(T a, wp_double b) {                              \
    return float(a) op b.v;                                                \
  }                                                                        \
  template <typename T>                                                    \
  inline bool operator op(wp_double a, T b) {                              \
    return a.v op float(b);                                                \
  }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_DOUBLE_OP(+)
WP_DOUBLE_OP(-)
WP_DOUBLE_OP(*)
WP_DOUBLE_OP(/)
WP_DOUBLE_CMP(<)
WP_DOUBLE_CMP(>)
WP_DOUBLE_CMP(<=)
WP_DOUBLE_CMP(>=)
WP_DOUBLE_CMP(==)
WP_DOUBLE_CMP(!=)
// clang-format on
// C math names over metal:: (precise with MTLMathModeSafe).
#define WP_MATH1(c, m) \
  inline float c(float x) { return metal::m(x); }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_MATH1(sinf, sin)
WP_MATH1(cosf, cos)
WP_MATH1(tanf, tan)
WP_MATH1(asinf, asin)
WP_MATH1(acosf, acos)
WP_MATH1(atanf, atan)
WP_MATH1(sinhf, sinh)
WP_MATH1(coshf, cosh)
WP_MATH1(tanhf, tanh)
WP_MATH1(expf, exp)
WP_MATH1(logf, log)
WP_MATH1(log2f, log2)
WP_MATH1(log10f, log10)
WP_MATH1(sqrtf, sqrt)
WP_MATH1(fabsf, abs)
WP_MATH1(floorf, floor)
WP_MATH1(ceilf, ceil)
WP_MATH1(roundf, round)
WP_MATH1(truncf, trunc)
WP_MATH1(rintf, rint)
// clang-format on
inline float cbrtf(float x) { return metal::copysign(metal::pow(metal::abs(x), 1.0f / 3.0f), x); }
inline float atan2f(float y, float x) { return metal::atan2(y, x); }
inline float powf(float x, float y) { return metal::pow(x, y); }
inline float fminf(float x, float y) { return metal::fmin(x, y); }
inline float fmaxf(float x, float y) { return metal::fmax(x, y); }
inline float copysignf(float x, float y) { return metal::copysign(x, y); }
inline bool isnan(float x) { return metal::isnan(x); }
inline bool isinf(float x) { return metal::isinf(x); }
inline bool isfinite(float x) { return metal::isfinite(x); }
inline int abs(int x) { return metal::abs(x); }
inline long llabs(long x) { return x < 0 ? -x : x; }
template <typename P>
inline void memset(P p, int value, ulong n) {
  for (ulong i = 0; i < n; ++i) ((device char*)p)[i] = (char)value;
}
inline float fmodf(float x, float y) { return metal::fmod(x, y); }
inline float fmaf(float x, float y, float z) { return metal::fma(x, y, z); }
// Metal has no erf family: Abramowitz-Stegun 7.1.26 and Giles' erfinv (single precision, ~1e-6 / ~1e-4).
inline float erff(float x) {
  float t = 1.0f / (1.0f + 0.3275911f * metal::abs(x));
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) *
                       t * metal::exp(-x * x);
  return metal::copysign(y, x);
}
inline float erfcf(float x) { return 1.0f - erff(x); }
inline float erfinvf(float x) {
  float w = -metal::log((1.0f - x) * (1.0f + x)), p;
  if (w < 5.0f) {
    w -= 2.5f;
    p = 2.81022636e-08f;
    p = 3.43273939e-07f + p * w;
    p = -3.5233877e-06f + p * w;
    p = -4.39150654e-06f + p * w;
    p = 0.00021858087f + p * w;
    p = -0.00125372503f + p * w;
    p = -0.00417768164f + p * w;
    p = 0.246640727f + p * w;
    p = 1.50140941f + p * w;
  } else {
    w = metal::sqrt(w) - 3.0f;
    p = -0.000200214257f;
    p = 0.000100950558f + p * w;
    p = 0.00134934322f + p * w;
    p = -0.00367342844f + p * w;
    p = 0.00573950773f + p * w;
    p = -0.0076224613f + p * w;
    p = 0.00943887047f + p * w;
    p = 1.00167406f + p * w;
    p = 2.83297682f + p * w;
  }
  return p * x;
}
inline float erfcinvf(float x) { return erfinvf(1.0f - x); }

// The C names Warp calls with ::, for float and (see wp_double) float64.
#define WP_CMATH1(c, f)                    \
  inline float c(float x) { return f(x); } \
  inline wp_double c(wp_double x) { return f(x.v); }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_CMATH1(sin, sinf)
WP_CMATH1(cos, cosf)
WP_CMATH1(tan, tanf)
WP_CMATH1(asin, asinf)
WP_CMATH1(acos, acosf)
WP_CMATH1(atan, atanf)
WP_CMATH1(sinh, sinhf)
WP_CMATH1(cosh, coshf)
WP_CMATH1(tanh, tanhf)
WP_CMATH1(exp, expf)
WP_CMATH1(log, logf)
WP_CMATH1(log2, log2f)
WP_CMATH1(log10, log10f)
WP_CMATH1(sqrt, sqrtf)
WP_CMATH1(fabs, fabsf)
WP_CMATH1(floor, floorf)
WP_CMATH1(ceil, ceilf)
WP_CMATH1(round, roundf)
WP_CMATH1(trunc, truncf)
WP_CMATH1(rint, rintf)
WP_CMATH1(cbrt, cbrtf)
WP_CMATH1(erf, erff)
WP_CMATH1(erfc, erfcf)
WP_CMATH1(erfinv, erfinvf)
WP_CMATH1(erfcinv, erfcinvf)
// clang-format on
#define WP_CMATH2(c, f)                                \
  inline float c(float x, float y) { return f(x, y); } \
  inline wp_double c(wp_double x, wp_double y) { return f(x.v, y.v); }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_CMATH2(atan2, atan2f)
WP_CMATH2(pow, powf)
WP_CMATH2(fmin, fminf)
WP_CMATH2(fmax, fmaxf)
WP_CMATH2(copysign, copysignf)
WP_CMATH2(fmod, fmodf)
// clang-format on
inline wp_double fma(wp_double x, wp_double y, wp_double z) { return metal::fma(x.v, y.v, z.v); }
inline bool isnan(wp_double x) { return metal::isnan(x.v); }
inline bool isinf(wp_double x) { return metal::isinf(x.v); }
inline bool isfinite(wp_double x) { return metal::isfinite(x.v); }
inline long abs(long x) { return x < 0 ? -x : x; }

// Process-wide state, as function constants set when a pipeline is made (Metal has no mutable globals).
// The tiles' scratch: a uint counter at its start, then the bytes (see tile_shared_storage_t).
constant ulong wp_scratch_base [[function_constant(0)]];
constant uint wp_scratch_capacity [[function_constant(1)]];
// GPU address minus host address of the arena, the CPU device's memory.
constant long wp_arena_delta [[function_constant(2)]];
// The iterations of a loop, per entry, past which it stops and traps (wp_loop; LOOP_LIMIT of backend.py).
constant uint wp_loop_limit [[function_constant(3)]];

inline device void* wp_scratch_alloc(uint num_bytes) {
  device metal::atomic_uint* counter = reinterpret_cast<device metal::atomic_uint*>(wp_scratch_base);
  uint offset = metal::atomic_fetch_add_explicit(counter, num_bytes, metal::memory_order_relaxed);
  // Past the capacity, the host sees the counter over it after the launch and raises; the tile gets the scratch's
  // start meanwhile, so that its writes stay in the buffer. Kept to one compare and a select: a write here (to mark
  // the overflow) made MuJoCo Warp's line search 15% slower. The counter is 32 bits: a launch asking more than 4 GB
  // of scratch in all (16 times the default capacity) would wrap it unseen.
  if (offset + num_bytes > wp_scratch_capacity) offset = 0;
  return reinterpret_cast<device char*>(wp_scratch_base) + 256 + offset;
}
// Declared here, defined below with the other traps.
inline void wp_trap(uint bits);

// Metal's atomics for Warp's 32-bit scalars. Warp's own (builtin.h) are CUDA's or, off CUDA, plain read-modify-writes
// that race on a GPU; these non-template overloads win over its templates wherever both are seen. float's min, max
// and compare-and-swap loop on a compare-exchange of its bits. Each returns the old value, as Warp's.
namespace wp {
#define WP_ATOMIC_FETCH(name, op, T, A)                                                                 \
  inline T name(device T* address, T value) {                                                           \
    return metal::atomic_fetch_##op##_explicit((device A*)address, value, metal::memory_order_relaxed); \
  }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_ATOMIC_FETCH(atomic_add, add, int, metal::atomic_int)
WP_ATOMIC_FETCH(atomic_add, add, uint, metal::atomic_uint)
WP_ATOMIC_FETCH(atomic_add, add, float, metal::atomic_float)
WP_ATOMIC_FETCH(atomic_min, min, int, metal::atomic_int)
WP_ATOMIC_FETCH(atomic_min, min, uint, metal::atomic_uint)
WP_ATOMIC_FETCH(atomic_max, max, int, metal::atomic_int)
WP_ATOMIC_FETCH(atomic_max, max, uint, metal::atomic_uint)
WP_ATOMIC_FETCH(atomic_and, and, int, metal::atomic_int)
WP_ATOMIC_FETCH(atomic_and, and, uint, metal::atomic_uint)
WP_ATOMIC_FETCH(atomic_or, or, int, metal::atomic_int)
WP_ATOMIC_FETCH(atomic_or, or, uint, metal::atomic_uint)
WP_ATOMIC_FETCH(atomic_xor, xor, int, metal::atomic_int)
WP_ATOMIC_FETCH(atomic_xor, xor, uint, metal::atomic_uint)
// clang-format on
#undef WP_ATOMIC_FETCH

#define WP_ATOMIC_EXCH(T, A)                                                                                          \
  inline T atomic_exch(device T* address, T value) {                                                                  \
    return metal::atomic_exchange_explicit((device A*)address, value, metal::memory_order_relaxed);                   \
  }                                                                                                                   \
  inline T atomic_cas(device T* address, T compare, T value) {                                                        \
    T expected = compare;                                                                                             \
    while (!metal::atomic_compare_exchange_weak_explicit((device A*)address, &expected, value,                        \
                                                         metal::memory_order_relaxed, metal::memory_order_relaxed)) { \
      if (expected != compare) return expected; /* another value: no swap */                                          \
      expected = compare;                       /* a spurious failure: again */                                       \
    }                                                                                                                 \
    return compare;                                                                                                   \
  }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_ATOMIC_EXCH(int, metal::atomic_int)
WP_ATOMIC_EXCH(uint, metal::atomic_uint)
// clang-format on
#undef WP_ATOMIC_EXCH

inline float atomic_exch(device float* address, float value) {
  return metal::atomic_exchange_explicit((device metal::atomic_float*)address, value, metal::memory_order_relaxed);
}

// float's min, max and compare-and-swap on its bits (Metal has no atomic float min, max or compare-exchange).
#define WP_ATOMIC_FLOAT_BITS(name, keep)                                                                              \
  inline float name(device float* address, float value) {                                                             \
    device metal::atomic_uint* bits = (device metal::atomic_uint*)address;                                            \
    uint old = metal::atomic_load_explicit(bits, metal::memory_order_relaxed);                                        \
    while (!(keep)) {                                                                                                 \
      if (metal::atomic_compare_exchange_weak_explicit(bits, &old, as_type<uint>(value), metal::memory_order_relaxed, \
                                                       metal::memory_order_relaxed))                                  \
        break;                                                                                                        \
    }                                                                                                                 \
    return as_type<float>(old);                                                                                       \
  }
// clang-format off: one line per macro invocation (clang-format joins them).
WP_ATOMIC_FLOAT_BITS(atomic_min, as_type<float>(old) <= value)
WP_ATOMIC_FLOAT_BITS(atomic_max, as_type<float>(old) >= value)
// clang-format on
#undef WP_ATOMIC_FLOAT_BITS

inline float atomic_cas(device float* address, float compare, float value) {
  device metal::atomic_uint* bits = (device metal::atomic_uint*)address;
  uint expected = as_type<uint>(compare);
  while (!metal::atomic_compare_exchange_weak_explicit(bits, &expected, as_type<uint>(value),
                                                       metal::memory_order_relaxed, metal::memory_order_relaxed)) {
    if (expected != as_type<uint>(compare)) return as_type<float>(expected);
    expected = as_type<uint>(compare);
  }
  return compare;
}
}  // namespace wp

// Traps: a kernel that went wrong sets a bit of the scratch's header (after its counter), which the host reads after
// each batch and raises on (see wm_traps).
#define WP_TRAP_LOOP 1u
inline void wp_trap(uint bits) {
  device metal::atomic_uint* traps = reinterpret_cast<device metal::atomic_uint*>(wp_scratch_base + 4);
  metal::atomic_fetch_or_explicit(traps, bits, metal::memory_order_relaxed);
}
// Every loop's condition (the port's loops.py): counts the loop's iterations (`n`, its counter), and past the limit
// ends it and traps, recording its id (the first loop to trap wins, in the scratch's header after the peak).
template <typename T>
inline bool wp_loop(thread T& n, uint id) {
  if ((ulong)(++n) <= (ulong)wp_loop_limit) return true;
  wp_trap(WP_TRAP_LOOP);
  device metal::atomic_uint* first = reinterpret_cast<device metal::atomic_uint*>(wp_scratch_base + 12);
  uint none = 0;
  metal::atomic_compare_exchange_weak_explicit(first, &none, id + 1, metal::memory_order_relaxed,
                                               metal::memory_order_relaxed);
  return false;
}
#define WP_TRAP_DEVICE 2u  // a kernel's __trap()

// Cooperative tiles (WP_TILE_COOP, a module built for wp.launch_tiled): a tile block is one SIMD-group of 32 threads,
// running Warp's CUDA tile code (its branches of __CUDA_ARCH__, renamed WP_TILE_COOP in the tile headers). Metal gives
// a helper function no thread index and no threadgroup memory, so:
// - a thread's index in its block is its lane (the active lanes before it: all 32 run tile code together);
// - a block's shared memory is scratch that its first lane takes and broadcasts (frees are no-ops, see the tiles');
// - its "barriers" are fences scoped to the SIMD-group, not execution barriers: its lanes run in lockstep, and no
// thread
//   can wait for one that never comes (a GPU that hangs takes the machine with it).
// A thread's lane in its SIMD-group, also where some lanes diverged (left a loop or a branch): its rank among the
// active lanes picks its bit of their mask (the rank alone would renumber the lanes still active).
inline uint wp_lane() {
  uint active = (uint)(ulong)metal::simd_active_threads_mask();
  uint rank = metal::simd_prefix_exclusive_sum(1u);
  // The position of the rank-th set bit of the mask: a binary search on popcounts (no loop, which every tile loop
  // would unroll).
  uint lane = 0;
  uint low = metal::popcount(active & 0xFFFFu);
  if (rank >= low) {
    rank -= low;
    active >>= 16;
    lane += 16;
  }
  low = metal::popcount(active & 0xFFu);
  if (rank >= low) {
    rank -= low;
    active >>= 8;
    lane += 8;
  }
  low = metal::popcount(active & 0xFu);
  if (rank >= low) {
    rank -= low;
    active >>= 4;
    lane += 4;
  }
  low = metal::popcount(active & 0x3u);
  if (rank >= low) {
    rank -= low;
    active >>= 2;
    lane += 2;
  }
  low = active & 0x1u;
  if (rank >= low) {
    lane += 1;
  }
  return lane;
}

// The address space of a block's shared buffers: block-shared scratch (cooperative), or the thread's own.
#if WP_TILE_COOP
#define WP_SHARED device
#else
#define WP_SHARED thread
#endif

inline void wp_tile_sync() {
  metal::atomic_thread_fence(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup,
                             metal::memory_order_seq_cst, metal::thread_scope_simdgroup);
}

inline device void* wp_block_alloc(uint num_bytes) {
  uint offset = 0;
  if (metal::simd_is_first())
    offset =
        (uint)((device char*)wp_scratch_alloc(num_bytes) - (reinterpret_cast<device char*>(wp_scratch_base) + 256));
  offset = metal::simd_broadcast_first(offset);
  return reinterpret_cast<device char*>(wp_scratch_base) + 256 + offset;
}

#if WP_TILE_COOP
struct wp_dim3 {
  uint x, y, z;
};
#define threadIdx (wp_dim3{wp_lane(), 0, 0})
#define blockDim (wp_dim3{WP_TILE_BLOCK_DIM, 1, 1})
#define __syncthreads() wp_tile_sync()
#define __syncwarp(...) wp_tile_sync()
#define __restrict__
#define __trap() wp_trap(WP_TRAP_DEVICE)
template <typename T>
inline T __shfl_down_sync(uint, T value, int delta, int = 32) {
  return metal::simd_shuffle_down(value, (ushort)delta);
}
template <typename T>
inline T __shfl_up_sync(uint, T value, int delta, int = 32) {
  return metal::simd_shuffle_up(value, (ushort)delta);
}
template <typename T>
inline T __shfl_xor_sync(uint, T value, int mask, int = 32) {
  return metal::simd_shuffle_xor(value, (ushort)mask);
}
template <typename T>
inline T __shfl_sync(uint, T value, int lane, int = 32) {
  return metal::simd_shuffle(value, (ushort)lane);
}
inline uint __ballot_sync(uint, bool predicate) { return (uint)(ulong)metal::simd_ballot(predicate); }
inline uint __activemask() { return (uint)(ulong)metal::simd_active_threads_mask(); }
inline int __ffs(uint x) { return x == 0 ? 0 : (int)metal::ctz(x) + 1; }
inline uint __float_as_uint(float x) { return as_type<uint>(x); }
inline float __uint_as_float(uint x) { return as_type<float>(x); }
inline int __float_as_int(float x) { return as_type<int>(x); }
inline float __int_as_float(int x) { return as_type<float>(x); }
inline int __popc(uint x) { return (int)metal::popcount(x); }
#endif

// A's element (r, c) from its upper triangle, rows[min(r, c) * ld + max(r, c)] (wp_simd_cholesky2's `A`).
struct wp_upper_rows {
  device const float* rows;
  int ld;
  float operator()(uint r, uint c) const { return rows[metal::min(r, c) * ld + metal::max(r, c)]; }
};

// A dense block's element (r, c) gathered from a CSR row (`m`, `len` entries) by the index of each slot of the block
// (`index`, row-major, n by n; an index past the row reads 0): MuJoCo Warp's densified block of M.
struct wp_gathered_block {
  device const float* m;
  int len;
  device const int* index;
  int n;
  float operator()(uint r, uint c) const {
    int e = index[metal::min(r, c) * n + metal::max(r, c)];
    return e >= 0 && e < len ? m[e] : 0.0f;
  }
};

// Solves A x = g, A symmetric positive definite of N <= 32 rows (row r's element c read from its upper triangle,
// rows[min(r, c) * ld + max(r, c)]), by a Cholesky factorization in a SIMD group's registers: lane i holds row i of L
// (and g_i), the other rows come by shuffles. Every lane of the SIMD group must call it (lanes past N give 0). For
// MuJoCo Warp's per-world solve (mujoco_warp_kernels): its tiles' Cholesky ran a column at a time in device memory.
template <int N, typename A>
inline float wp_simd_cholesky_solve_at(A at, device float* u_out, float g, uint lane) {
  static_assert(N <= 32, "a row per lane of a SIMD group");
  float l[N];
  // The lane's row of A first (its lower triangle, which the factor reads), all its loads in flight at once.
#pragma unroll
  for (int k = 0; k < N; ++k) l[k] = lane < uint(N) && uint(k) <= lane ? at(lane, uint(k)) : 0.0f;
  // L, column by column (left-looking): L[i][j] = (A[i][j] - sum_k<j L[i][k] L[j][k]) / L[j][j], by the reciprocal
  // square root of the pivot (no divides).
  float inv = 1.0f;  // 1 / L[lane][lane]
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float s = l[j];
#pragma unroll
    for (int k = 0; k < j; ++k) s -= l[k] * metal::simd_shuffle(l[k], ushort(j));
    float d = metal::simd_shuffle(s, ushort(j)), dinv = metal::rsqrt(d);
    l[j] = lane == uint(j) ? d * dinv : lane > uint(j) && lane < uint(N) ? s * dinv : 0.0f;
    if (lane == uint(j)) inv = dinv;
  }
  // The factor, as MuJoCo Warp's tiles store it: U = L^T row-major, zeros below (L[r][c] at u_out[c * N + r]).
  if (u_out && lane < uint(N)) {
#pragma unroll
    for (int c = 0; c < N; ++c) u_out[c * N + lane] = uint(c) <= lane ? l[c] : 0.0f;
  }
  // L y = g, then L^T x = y.
  float r = lane < uint(N) ? g : 0.0f;
  float y = 0.0f;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float yj = metal::simd_shuffle(r, ushort(j)) * metal::simd_shuffle(inv, ushort(j));
    if (lane == uint(j))
      y = yj;
    else if (lane > uint(j))
      r -= l[j] * yj;
  }
  float x = 0.0f;
#pragma unroll
  for (int j = N - 1; j >= 0; --j) {
    float t = metal::simd_sum(lane > uint(j) && lane < uint(N) ? l[j] * x : 0.0f);
    float xj = (metal::simd_shuffle(y, ushort(j)) - t) * metal::simd_shuffle(inv, ushort(j));
    if (lane == uint(j)) x = xj;
  }
  return lane < uint(N) ? x : 0.0f;
}

// wp_simd_cholesky_solve_at of A's rows of its upper triangle (rows[min(r, c) * ld + max(r, c)]), not storing L.
template <int N>
inline float wp_simd_cholesky_solve(device const float* rows, int ld, float g, uint lane) {
  return wp_simd_cholesky_solve_at<N>(wp_upper_rows{rows, ld}, (device float*)nullptr, g, lane);
}

// MuJoCo Warp's _tile_cholesky_factorize_solve_block for a world's block of N <= 32 dofs, a row per lane (see
// wp_simd_mfactor2_world): M's block gathered, factored into `l_data` at `l_adr` as its tiles store it, x's row.
template <int N, typename PM, typename PI, typename PL>
inline float wp_simd_mfactor_world(PM m_data, int m_stride0, int m_len, PI index, PL l_data, int l_stride0, int l_adr,
                                   float y, int world, uint lane) {
  wp_gathered_block at{(device const float*)((device const char*)m_data + world * m_stride0), m_len,
                       (device const int*)index, N};
  return wp_simd_cholesky_solve_at<N>(at, (device float*)((device char*)l_data + world * l_stride0) + l_adr, y, lane);
}

inline float wp_simd_sum(float value) { return metal::simd_sum(value); }
// Orders a SIMD group's lanes' device memory accesses: the writes before it are seen by the reads after it.
inline void wp_simd_barrier_device() { metal::simdgroup_barrier(metal::mem_flags::mem_device); }

// A row's element held by the lane that owns the row: rows below 32 by lane `row` in `lo`, the others by lane
// `row - 32` in `hi` (the rows of wp_simd_cholesky2).
#define WP_ROW_VALUE(lo, hi, row) ((row) < 32 ? metal::simd_shuffle((lo), ushort(row)) : metal::simd_shuffle((hi), ushort((row) - 32)))

// Solves A x = g, A symmetric positive definite of 32 < N <= 64 rows, by a Cholesky factorization in a SIMD group's
// registers, two rows per lane: lane i holds rows i and i + 32 of L (and of g, x). With `factor`, L comes from A (its
// elements `at(r, c)`, read from the upper triangle) and is stored to `l_out`: L's rows (row r's L[r][c], c <= r, at
// l_out[r * l_ld + c]), or with U_LAYOUT, as MuJoCo Warp's tiles store a factor, U = L^T row-major and zeros below
// (U[c][r] at l_out[c * l_ld + r]). Without `factor`, L is read from L's rows stored before. Every lane of the SIMD
// group calls it. For MuJoCo Warp's per-world solves above 32 degrees of freedom (mujoco_warp_kernels).
template <int N, bool U_LAYOUT, typename A>
inline void wp_simd_cholesky2(A at, bool factor, device float* l_out, int l_ld, float g0, float g1, uint lane,
                              thread float& x0, thread float& x1) {
  static_assert(N > 32 && N <= 64, "two rows per lane of a SIMD group");
  const uint r0 = lane, r1 = lane + 32;
  const bool has1 = r1 < uint(N);
  float a[N], b[N];  // rows r0 and r1 of L
  float inv0 = 1.0f, inv1 = 1.0f;  // 1 / L's diagonal in rows r0 and r1
  if (factor) {
    // The lane's rows of A first, all their loads in flight at once (A[i][j] is read where L[i][j] goes).
#pragma unroll
    for (int k = 0; k < N; ++k) {
      a[k] = at(r0, uint(k));
      b[k] = has1 ? at(r1, uint(k)) : 0.0f;
    }
    // L, column by column (left-looking): L[i][j] = (A[i][j] - sum_k<j L[i][k] L[j][k]) / L[j][j].
#pragma unroll
    for (int j = 0; j < N; ++j) {
      float s0 = a[j];
      float s1 = b[j];
#pragma unroll
      for (int k = 0; k < j; ++k) {
        float ljk = WP_ROW_VALUE(a[k], b[k], j);
        s0 -= a[k] * ljk;
        s1 -= b[k] * ljk;
      }
      float d = WP_ROW_VALUE(s0, s1, j), inv = metal::rsqrt(d);
      a[j] = r0 == uint(j) ? d * inv : r0 > uint(j) ? s0 * inv : 0.0f;
      b[j] = r1 == uint(j) ? d * inv : r1 > uint(j) && has1 ? s1 * inv : 0.0f;
      if (r0 == uint(j)) inv0 = inv;
      if (r1 == uint(j)) inv1 = inv;
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
      if (U_LAYOUT) {
        l_out[c * l_ld + r0] = uint(c) <= r0 ? a[c] : 0.0f;
        if (has1) l_out[c * l_ld + r1] = uint(c) <= r1 ? b[c] : 0.0f;
      } else {
        if (uint(c) <= r0) l_out[r0 * l_ld + c] = a[c];
        if (has1 && uint(c) <= r1) l_out[r1 * l_ld + c] = b[c];
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < N; ++c) {
      a[c] = uint(c) <= r0 ? l_out[r0 * l_ld + c] : 0.0f;
      b[c] = has1 && uint(c) <= r1 ? l_out[r1 * l_ld + c] : 0.0f;
    }
    inv0 = 1.0f / l_out[r0 * l_ld + r0];
    if (has1) inv1 = 1.0f / l_out[r1 * l_ld + r1];
  }
  // L y = g, then L^T x = y.
  float q0 = g0, q1 = has1 ? g1 : 0.0f, y0 = 0.0f, y1 = 0.0f;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float yj = WP_ROW_VALUE(q0, q1, j) * WP_ROW_VALUE(inv0, inv1, j);
    if (r0 == uint(j))
      y0 = yj;
    else if (r0 > uint(j))
      q0 -= a[j] * yj;
    if (r1 == uint(j))
      y1 = yj;
    else if (r1 > uint(j))
      q1 -= b[j] * yj;
  }
  x0 = 0.0f;
  x1 = 0.0f;
#pragma unroll
  for (int j = N - 1; j >= 0; --j) {
    float t = metal::simd_sum((r0 > uint(j) ? a[j] * x0 : 0.0f) + (has1 && r1 > uint(j) ? b[j] * x1 : 0.0f));
    float xj = (WP_ROW_VALUE(y0, y1, j) - t) * WP_ROW_VALUE(inv0, inv1, j);
    if (r0 == uint(j)) x0 = xj;
    if (r1 == uint(j)) x1 = xj;
  }
}

// wp_simd_cholesky2 of a world's rows of 3-D arrays (A and the stored factor), for a native function's snippet.
template <int N, typename PA, typename PL>
inline float2 wp_simd_cholesky2_world(PA a_data, int a_stride0, int a_stride1, PL l_data, int l_stride0, int l_stride1,
                                      int world, bool factor, float g0, float g1, uint lane) {
  float x0, x1;
  wp_upper_rows at{(device const float*)((device const char*)a_data + world * a_stride0), a_stride1 / 4};
  wp_simd_cholesky2<N, false>(at, factor, (device float*)((device char*)l_data + world * l_stride0), l_stride1 / 4, g0,
                              g1, lane, x0, x1);
  return float2(x0, x1);
}

// MuJoCo Warp's _tile_cholesky_factorize_solve_block for a world's block of N dofs (32 < N <= 64): M's block gathered
// from its CSR row (`index`: the block's slots), factored into `l_data` at `l_adr` as MuJoCo Warp's tiles store it,
// and y's rows of the block solved (x's, returned by the lane's two rows).
template <int N, typename PM, typename PI, typename PL>
inline float2 wp_simd_mfactor2_world(PM m_data, int m_stride0, int m_len, PI index, PL l_data, int l_stride0, int l_adr,
                                     float y0, float y1, int world, uint lane) {
  float x0, x1;
  wp_gathered_block at{(device const float*)((device const char*)m_data + world * m_stride0), m_len,
                       (device const int*)index, N};
  wp_simd_cholesky2<N, true>(at, true, (device float*)((device char*)l_data + world * l_stride0) + l_adr, N, y0, y1,
                             lane, x0, x1);
  return float2(x0, x1);
}

// wp_simd_cholesky_solve of a world's rows of a 3-D array (its data and byte strides), for a native function's snippet
// (generated code can't name the device address space).
template <int N, typename P>
inline float wp_simd_cholesky_solve_world(P data, int stride0, int stride1, int world, float g, uint lane) {
  return wp_simd_cholesky_solve<N>((device const float*)((device const char*)data + world * stride0), stride1 / 4, g,
                                   lane);
}

// MuJoCo Warp's h = M (its upper triangle, by `m_index`: the entry of M's CSR at each element, or -1) + J^T D J over
// the constraint rows in the quadratic state, for a world, by a SIMD group: lane i holds row i of h (NV_PAD <= 32 of
// them) in registers, each row of J comes by one load per lane and shuffles. Writes the world's h.
template <int NV_PAD, typename PI, typename PF, typename PS, typename PH>
inline void wp_simd_jtdaj_world(PI m_index, PF m_data, int m_stride, PF j_data, int j_stride0, int j_stride1, PF d_data,
                                int d_stride, PS state_data, int state_stride, int nefc, int quadratic, PH h_data,
                                int h_stride0, int h_stride1, int world, uint lane) {
  static_assert(NV_PAD <= 32, "a row per lane of a SIMD group");
  device const float* m = (device const float*)((device const char*)m_data + world * m_stride);
  device const char* j = (device const char*)j_data + world * j_stride0;
  device const float* d = (device const float*)((device const char*)d_data + world * d_stride);
  device const int* state = (device const int*)((device const char*)state_data + world * state_stride);
  float h[NV_PAD];
#pragma unroll
  for (int c = 0; c < NV_PAD; ++c) {
    int entry = lane < uint(NV_PAD) ? m_index[lane * NV_PAD + c] : -1;
    h[c] = entry >= 0 ? m[entry] : 0.0f;
  }
  for (int k = 0; k < nefc; ++k) {
    if (state[k] != quadratic) continue;
    float jk = lane < uint(NV_PAD) ? ((device const float*)(j + k * j_stride1))[lane] : 0.0f;
    float a = d[k] * jk;
#pragma unroll
    for (int c = 0; c < NV_PAD; ++c) h[c] += a * metal::simd_shuffle(jk, ushort(c));
  }
  if (lane < uint(NV_PAD)) {
    device float* row = (device float*)((device char*)h_data + world * h_stride0 + lane * h_stride1);
#pragma unroll
    for (int c = 0; c < NV_PAD; ++c) row[c] = h[c];
  }
}

// MuJoCo Warp's math.safe_div.
inline float wp_safe_div(float x, float y) { return x / (y != 0.0f ? y : 1e-15f); }

// MuJoCo Warp's _update_gradient_JTCJ_dense for a world's contacts in their friction cone (`cones`, `ncones` of them),
// by a SIMD group: lane i sums row i of their elliptic cones' Hessians (NV <= 32 rows) in registers, the other rows'
// projections by shuffles, then adds it to h's triangle that MuJoCo Warp fills (UPPER: columns from i, else up to i).
template <int NV, bool UPPER, typename PI, typename PF, typename PV, typename PH>
inline void wp_simd_jtcj_world(int world, uint lane, int ncones, PI cones_data, int cones_stride, PF impratio,
                               int nimpratio, PV friction, int friction_stride, PI dim, PI efc_address,
                               int efc_address_stride, PF j_data, int j_stride0, int j_stride1, PF d_data, int d_stride,
                               PF jaref_data, int jaref_stride, PH h_data, int h_stride0, int h_stride1) {
  static_assert(NV <= 32, "a row per lane of a SIMD group");
  device const int* cones = (device const int*)((device const char*)cones_data + world * cones_stride);
  device const char* j = (device const char*)j_data + world * j_stride0;
  device const float* d = (device const float*)((device const char*)d_data + world * d_stride);
  device const float* jaref = (device const float*)((device const char*)jaref_data + world * jaref_stride);
  bool row = lane < uint(NV);
  float acc[NV];
#pragma unroll
  for (int c = 0; c < NV; ++c) acc[c] = 0.0f;
  for (int s = 0; s < ncones; ++s) {
    int conid = cones[s];
    int condim = dim[conid];
    device const int* efc = (device const int*)((device const char*)efc_address + conid * efc_address_stride);
    device const float* fri = (device const float*)((device const char*)friction + conid * friction_stride);
    int efcid0 = efc[0];
    float mu = fri[0] * impratio[world % nimpratio];
    float mu2 = mu * mu;
    float dm = wp_safe_div(d[efcid0], mu2 * (1.0f + mu2));
    float n = jaref[efcid0] * mu;
    float z0 = row ? mu * ((device const float*)(j + efcid0 * j_stride1))[lane] : 0.0f;
    float z[5];
    float p = 0.0f, tt = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      z[k] = 0.0f;
      int efcid = k + 1 < condim ? efc[k + 1] : -1;
      if (efcid >= 0) {
        float u = jaref[efcid] * fri[k];
        z[k] = row ? fri[k] * ((device const float*)(j + efcid * j_stride1))[lane] : 0.0f;
        p += u * z[k];
        tt += u * u;
      }
    }
    float t = metal::max(metal::sqrt(tt), 1e-15f);
    float ttt = metal::max(t * t * t, 1e-15f);
    float mu_tinv = wp_safe_div(mu, t);
    float mu_n_ttt = mu * wp_safe_div(n, ttt);
    float tangent_diag = mu2 - n * mu_tinv;
#pragma unroll
    for (int c = 0; c < NV; ++c) {
      float z0c = metal::simd_shuffle(z0, ushort(c));
      float pc = metal::simd_shuffle(p, ushort(c));
      float tangent_dot = 0.0f;
#pragma unroll
      for (int k = 0; k < 5; ++k)
        if (k + 1 < condim) tangent_dot += z[k] * metal::simd_shuffle(z[k], ushort(c));
      acc[c] += dm * (z0 * z0c - mu_tinv * (z0 * pc + z0c * p) + mu_n_ttt * p * pc + tangent_diag * tangent_dot);
    }
  }
  if (row && ncones > 0) {
    device float* h = (device float*)((device char*)h_data + world * h_stride0 + lane * h_stride1);
#pragma unroll
    for (int c = 0; c < NV; ++c)
      if (UPPER ? uint(c) >= lane : uint(c) <= lane) h[c] += acc[c];
  }
}
